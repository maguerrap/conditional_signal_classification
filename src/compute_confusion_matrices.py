import os
import sys
import itertools
import numpy as np
import h5py
import matplotlib.pyplot as plt

# Ensure src is in sys.path
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "100x100")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "confusion_matrices")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Select GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
from torch.utils.data import DataLoader
import jax
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array, Float, Int, PRNGKeyArray

# Import model architectures and dataset
from models.cnn import CNN
from models.film_cnn import FiLM_CNN, FiLM_ShuffleNet
from models.shufflenet import ShuffleNetV2
from data.datasets import UnifiedInMemoryLaguerreDataset, numpy_collate


# ==========================================
# Label & Beam Definitions
# ==========================================
def get_beam_labels():
    """
    Returns the binary string labels [a4 a3 a2 a1] for each of the 15 classes.
    Order matches data generation:
      Mode 1: (p=0, l=1)   -> a1
      Mode 2: (p=1, l=4)   -> a2
      Mode 3: (p=0, l=-6)  -> a3
      Mode 4: (p=1, l=9)   -> a4
    Skipping all zeros: (0, 0, 0, 0)
    """
    labels = []
    for a4, a3, a2, a1 in itertools.product(range(2), repeat=4):
        if a1 == 0 and a2 == 0 and a3 == 0 and a4 == 0:
            continue
        labels.append(f"{a4}{a3}{a2}{a1}")
    return labels


# ==========================================
# Fast Batched Prediction Functions
# ==========================================
@eqx.filter_jit
def predict_batch_std(model: eqx.Module, x: Array, keys: PRNGKeyArray) -> Array:
    logits = jax.vmap(model, in_axes=(0, None, 0))(x, False, keys)
    return jnp.argmax(logits, axis=1)


@eqx.filter_jit
def predict_batch_film(model: eqx.Module, x: Array, x_cond: Array, keys: PRNGKeyArray) -> Array:
    logits = jax.vmap(model, in_axes=(0, 0, None, 0))(x, x_cond, False, keys)
    return jnp.argmax(logits, axis=1)


def evaluate_predictions_std(model, loader, key):
    all_preds = []
    all_targets = []
    for batch_X, batch_y in loader:
        X_jax = jnp.array(batch_X)
        key, subkey = jax.random.split(key)
        keys = jax.random.split(subkey, X_jax.shape[0])
        preds = predict_batch_std(model, X_jax, keys)
        all_preds.append(np.array(preds))
        all_targets.append(np.array(batch_y))
    return np.concatenate(all_preds), np.concatenate(all_targets)


def evaluate_predictions_film(model, loader, key):
    all_preds = []
    all_targets = []
    for batch_X, batch_X_cond, batch_y in loader:
        X_jax = jnp.array(batch_X)
        X_cond_jax = jnp.array(batch_X_cond)
        key, subkey = jax.random.split(key)
        keys = jax.random.split(subkey, X_jax.shape[0])
        preds = predict_batch_film(model, X_jax, X_cond_jax, keys)
        all_preds.append(np.array(preds))
        all_targets.append(np.array(batch_y))
    return np.concatenate(all_preds), np.concatenate(all_targets)


# ==========================================
# Confusion Matrix Utilities
# ==========================================
def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 15):
    """
    Computes a 15x15 raw count confusion matrix C where:
    C[i, j] = number of samples with true class i predicted as class j.
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def normalize_confusion_matrix(cm: np.ndarray):
    """
    Normalizes each row to sum to 1.0 (True Class Recall / Accuracy per beam type).
    Handles zero rows safely.
    """
    row_sums = cm.sum(axis=1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        cm_norm = np.where(row_sums > 0, cm.astype(np.float64) / row_sums, 0.0)
    return cm_norm


# ==========================================
# Plotting Utilities
# ==========================================
def plot_single_confusion_matrix(cm_norm, labels, title, output_path, cmap="Blues"):
    """
    Plots an individual annotated confusion matrix heatmap.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=1.0)
    
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Fraction of Predictions (Recall)", rotation=270, labelpad=15)
    
    num_classes = len(labels)
    ax.set_xticks(np.arange(num_classes))
    ax.set_yticks(np.arange(num_classes))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    
    ax.set_xlabel("Predicted Beam Type ($a_4 a_3 a_2 a_1$)", fontsize=11, labelpad=8)
    ax.set_ylabel("True Beam Type ($a_4 a_3 a_2 a_1$)", fontsize=11, labelpad=8)
    ax.set_title(title, fontsize=12, pad=12)
    
    # Annotate values inside cells
    thresh = 0.5
    for i in range(num_classes):
        for j in range(num_classes):
            val = cm_norm[i, j]
            if val >= 0.01:
                color = "white" if val > thresh else "black"
                text = f"{val:.2f}" if val < 1.0 else "1.0"
                ax.text(j, i, text, ha="center", va="center", color=color, fontsize=7.5)
                
    fig.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved confusion matrix plot: {output_path}")


def plot_confusion_matrix_grid(cms_dict, labels, model_name, output_path, cmap="Blues"):
    """
    Plots a 2x2 grid comparing confusion matrices across 4 turbulence regimes.
    cms_dict: dict of {regime_name: cm_norm}
    """
    regimes = list(cms_dict.keys())
    if len(regimes) > 4:
        regimes = regimes[:4]
        
    fig, axes = plt.subplots(2, 2, figsize=(18, 16))
    axes = axes.flatten()
    num_classes = len(labels)
    
    im = None
    for idx, regime in enumerate(regimes):
        ax = axes[idx]
        cm_norm = cms_dict[regime]
        im = ax.imshow(cm_norm, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=1.0)
        
        ax.set_xticks(np.arange(num_classes))
        ax.set_yticks(np.arange(num_classes))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        
        overall_acc = np.mean(np.diag(cm_norm)) * 100.0
        ax.set_title(f"{regime} (Mean Acc: {overall_acc:.1f}%)", fontsize=11, pad=8)
        ax.set_xlabel("Predicted Beam Type", fontsize=9)
        ax.set_ylabel("True Beam Type", fontsize=9)
        
        # Annotate non-zero cells
        for i in range(num_classes):
            for j in range(num_classes):
                val = cm_norm[i, j]
                if val >= 0.05:
                    color = "white" if val > 0.5 else "black"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=6.5)
                    
    # Colorbar
    fig.subplots_adjust(right=0.88, hspace=0.25, wspace=0.2)
    cbar_ax = fig.add_axes([0.90, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Accuracy / Recall", rotation=270, labelpad=15, fontsize=11)
    
    fig.suptitle(f"Confusion Matrices Across Turbulence Regimes — {model_name}", fontsize=15, y=0.96)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved grid confusion matrix: {output_path}")


def plot_per_beam_accuracies(per_beam_accs, cn2_values, labels, model_name, output_path):
    """
    Plots accuracy curves vs Cn2 for each of the 15 individual beam types.
    per_beam_accs: shape (num_cn2, 15)
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    cmap = plt.cm.tab20(np.linspace(0, 1, len(labels)))
    
    for i, label in enumerate(labels):
        accs = per_beam_accs[:, i] * 100.0
        ax.plot(cn2_values, accs, marker="o", label=f"Beam {i}: [{label}]", color=cmap[i], alpha=0.85, linewidth=1.5)
        
    ax.set_xscale("log")
    ax.set_xlabel("$C_n^2$ (m$^{-2/3}$)", fontsize=12)
    ax.set_ylabel("Beam Type Accuracy (%)", fontsize=12)
    ax.set_title(f"Per-Beam-Type Classification Accuracy vs Turbulence ($C_n^2$) — {model_name}", fontsize=13)
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(bbox_to_anchor=(1.04, 1), loc="upper left", fontsize=8.5, ncol=1)
    
    fig.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved per-beam accuracy curves: {output_path}")


# ==========================================
# Main Evaluation Pipeline
# ==========================================
def main():
    BATCH_SIZE = 50
    labels = get_beam_labels()
    
    test_datasets_info = [
        ('Easy', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_easy.h5'), 4.4e-10),
        ('E-M 1', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_e-m_1.h5'), 6e-10),
        ('E-M 2', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_e-m_2.h5'), 8e-10),
        ('E-M 3', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_e-m_3.h5'), 1e-9),
        ('E-M 4', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_e-m_4.h5'), 3e-9),
        ('Medium', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_medium.h5'), 4.4e-9),
        ('M-H 1', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_m-h_1.h5'), 6e-9),
        ('M-H 2', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_m-h_2.h5'), 8e-9),
        ('M-H 3', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_m-h_3.h5'), 1e-8),
        ('M-H 4', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_m-h_4.h5'), 3e-8),
        ('Hard', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_hard.h5'), 4.4e-8),
        ('V-Hard 1', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_v-hard.h5'), 6e-8),
        ('V-Hard 2', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_v-hard_1.h5'), 8e-8)
    ]
    
    # Models to analyze
    models_to_test = [
        {
            "name": "CNN",
            "class": CNN,
            "path": os.path.join(MODELS_DIR, "trained_small_cnn_model_all_levels_100x100.eqx"),
            "is_film": False
        },
        {
            "name": "FiLM_CNN_1_sample",
            "display_name": "FiLM CNN (1 sample)",
            "class": FiLM_CNN,
            "path": os.path.join(MODELS_DIR, "trained_small_film_cnn_model_all_levels_100x100.eqx"),
            "is_film": True,
            "num_cond_samples": 1
        },
        {
            "name": "FiLM_CNN_2_samples",
            "display_name": "FiLM CNN (2 samples)",
            "class": FiLM_CNN,
            "path": os.path.join(MODELS_DIR, "trained_small_film_cnn_model_2_all_levels_100x100.eqx"),
            "is_film": True,
            "num_cond_samples": 2
        }
    ]

    # Pre-load datasets into loaders
    test_indices = list(range(95))
    cond_indices = list(range(95, 100))
    torch.manual_seed(42)

    print("Loading test datasets...")
    loaders_std = []
    loaders_film = {}  # keyed by num_cond_samples

    for name, path, cn2 in test_datasets_info:
        # Standard loader
        ds_std = UnifiedInMemoryLaguerreDataset(path, test_indices, is_film=False)
        loader_std = DataLoader(ds_std, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=numpy_collate)
        loaders_std.append((name, loader_std, cn2))

    for m in models_to_test:
        if m["is_film"] and m["num_cond_samples"] not in loaders_film:
            k = m["num_cond_samples"]
            k_loaders = []
            for name, path, cn2 in test_datasets_info:
                ds_film = UnifiedInMemoryLaguerreDataset(path, test_indices, is_film=True, cond_indices=cond_indices, num_cond_samples=k)
                loader_film = DataLoader(ds_film, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=numpy_collate)
                k_loaders.append((name, loader_film, cn2))
            loaders_film[k] = k_loaders

    all_models_results = {}

    for m in models_to_test:
        model_name = m.get("display_name", m["name"])
        slug_name = m["name"]
        print(f"\n==========================================")
        print(f"Evaluating Confusion Matrices for: {model_name}")
        print(f"==========================================")

        key = jax.random.PRNGKey(0)
        skeleton = m["class"](key)
        model = eqx.tree_deserialise_leaves(m["path"], skeleton)
        print(f"Loaded checkpoint: {m['path']}")

        if m["is_film"]:
            loaders = loaders_film[m["num_cond_samples"]]
        else:
            loaders = loaders_std

        cms_raw = []
        cms_norm = []
        per_beam_accs = []
        cn2s = []
        regimes_dict = {}

        for name, loader, cn2 in loaders:
            if m["is_film"]:
                preds, targets = evaluate_predictions_film(model, loader, key)
            else:
                preds, targets = evaluate_predictions_std(model, loader, key)

            cm = compute_confusion_matrix(targets, preds, num_classes=15)
            cm_norm = normalize_confusion_matrix(cm)
            diag_acc = np.diag(cm_norm)

            cms_raw.append(cm)
            cms_norm.append(cm_norm)
            per_beam_accs.append(diag_acc)
            cn2s.append(cn2)

            # Keep representative regimes for grid plot
            if name in ['Easy', 'Medium', 'Hard', 'V-Hard 2']:
                regimes_dict[name] = cm_norm

            print(f"  [{name} | Cn2={cn2:.1e}] Mean Beam Acc: {np.mean(diag_acc)*100.0:.2f}% | Min Beam Acc: {np.min(diag_acc)*100.0:.2f}% | Max: {np.max(diag_acc)*100.0:.2f}%")

        cms_raw = np.array(cms_raw)       # (num_datasets, 15, 15)
        cms_norm = np.array(cms_norm)     # (num_datasets, 15, 15)
        per_beam_accs = np.array(per_beam_accs)  # (num_datasets, 15)
        cn2s = np.array(cn2s)

        # Aggregate confusion matrix across all turbulence levels
        cm_total_raw = cms_raw.sum(axis=0)
        cm_total_norm = normalize_confusion_matrix(cm_total_raw)

        # Save Plots
        # 1. Total Aggregate Confusion Matrix
        plot_single_confusion_matrix(
            cm_total_norm,
            labels,
            f"Overall Confusion Matrix (All Turbulence Levels) — {model_name}",
            os.path.join(RESULTS_DIR, f"{slug_name}_confusion_matrix_total.png")
        )

        # 2. Key Regimes: Easy & Hard individual plots
        if 'Easy' in regimes_dict:
            plot_single_confusion_matrix(
                regimes_dict['Easy'],
                labels,
                f"Confusion Matrix (Weak Turbulence: Easy) — {model_name}",
                os.path.join(RESULTS_DIR, f"{slug_name}_confusion_matrix_easy.png")
            )
        if 'Hard' in regimes_dict:
            plot_single_confusion_matrix(
                regimes_dict['Hard'],
                labels,
                f"Confusion Matrix (Strong Turbulence: Hard) — {model_name}",
                os.path.join(RESULTS_DIR, f"{slug_name}_confusion_matrix_hard.png")
            )

        # 3. 4-Regime Comparison Grid
        plot_confusion_matrix_grid(
            regimes_dict,
            labels,
            model_name,
            os.path.join(RESULTS_DIR, f"{slug_name}_confusion_matrix_grid.png")
        )

        # 4. Per-Beam-Type Accuracy curves vs Cn2
        plot_per_beam_accuracies(
            per_beam_accs,
            cn2s,
            labels,
            model_name,
            os.path.join(RESULTS_DIR, f"{slug_name}_per_beam_accuracy.png")
        )

        all_models_results[slug_name] = {
            "cms_raw": cms_raw,
            "cms_norm": cms_norm,
            "per_beam_accs": per_beam_accs,
            "cn2s": cn2s,
            "dataset_names": [d[0] for d in test_datasets_info]
        }

    # Save raw data arrays for further analysis or paper tables
    npz_path = os.path.join(RESULTS_DIR, "confusion_matrices_all_models.npz")
    np.savez(
        npz_path,
        labels=np.array(labels),
        **{f"{k}_{metric}": v[metric] for k, v in all_models_results.items() for metric in ["cms_raw", "cms_norm", "per_beam_accs", "cn2s"]}
    )
    print(f"\nAll confusion matrix data saved to: {npz_path}")
    print("Confusion matrix evaluation complete!")


if __name__ == "__main__":
    main()
