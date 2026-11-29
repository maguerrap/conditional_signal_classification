#!/usr/bin/env python3
"""Build and execute `notebooks/03_shufflenet_inference_colab.ipynb`.

This script creates a self-contained Colab/Jupyter notebook that:
1. Loads the trained ShuffleNet-V2 checkpoints for:
   - No pilots (`plain`)
   - Pilots with FiLM modulation (`same_real_global`)
   - Pilots with channel concatenation (`same_real_spatial`)
2. Reconstructs the ground-truth initial Laguerre-Gaussian beam at z=0 alongside
   the turbulent received beam at z=Z (and the K=4 pilot beams) for a single
   turbulence level (default C_n^2 = 8.0e-8 m^-2/3, strong turbulence).
3. Runs live forward-pass inference through all three models, displaying the
   ground-truth beam, the beam(s) fed to the model, and the 4-bit mode character
   predicted by each model (with confidence).
4. Computes and plots the 15x15 row-normalized confusion matrices and bit error
   rates (BER) across the test shard at that turbulence level.
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[2]
NB_PATH = ROOT / "notebooks" / "03_shufflenet_inference_colab.ipynb"


def build_notebook() -> nbformat.NotebookNode:
  nb = new_notebook()
  nb.metadata["kernelspec"] = {
    "display_name": "Python 3 (JAX)",
    "language": "python",
    "name": "python3",
  }

  cells = []

  cells.append(
    new_markdown_cell(
      """# Conditional Signal Classification: ShuffleNet-V2 Inference & Confusion Matrix Demo

This notebook demonstrates how to run **live inference** with the pre-trained **ShuffleNet-V2** networks from the corrected strong-turbulence study (`study50_pilots_hrmix`) at a single turbulence level (default: the strongest level, $C_n^2 = 8.0 \\times 10^{-8}\\,\\mathrm{m}^{-2/3}$, plane-wave Rytov variance $\\sigma_R^2 \\approx 111$).

We compare three lightweight **ShuffleNet-V2** receivers:
1. **No Pilots (`plain`, 121,487 parameters):** Classifies the $50 \\times 50$ received intensity image $A_Z$ alone.
2. **Pilots + FiLM (`same_real_global`, 398,559 parameters):** Encodes $K=4$ basis pilot beams $\\{\\mathrm{LG}_{0,1}, \\mathrm{LG}_{1,4}, \\mathrm{LG}_{0,-6}, \\mathrm{LG}_{1,9}\\}$ propagated through the **same** turbulence realization via a permutation-invariant DeepSets encoder and modulates the ShuffleNet-V2 stages with Feature-wise Linear Modulation (FiLM).
3. **Pilots + Channel Concatenation (`same_real_spatial`, 122,351 parameters):** Stacks the $K=4$ pilot intensity frames directly with the target symbol frame as a $(1+K)=5$-channel $50 \\times 50$ input, preserving pixel-by-pixel spatial alignment across the shared refractive-index volume $\\delta n(\\mathbf{x})$.

### What this notebook shows:
1. **All 15 Ground-Truth Laguerre–Gaussian Symbols ($z=0$) vs. Turbulent Received Beams ($z=Z$).**
2. **Sample-by-Sample Inference Gallery:** For representative test samples, we display:
   - The **ground-truth initial beam** $|A_0(x,y)|^2$ at $z=0$ (both nominal and with transmitter jitter),
   - The **turbulent beam fed to the model** $A_Z(x,y)$ at $z=Z$ (and the $K=4$ pilot beams from the same turbulence realization),
   - The **ground-truth 4-bit character** $\\ell \\in \\{\\texttt{1000}, \\dots, \\texttt{1111}\\}$ vs. the **character predicted by each of the three models** (and their top-3 class probabilities).
3. **Full Test-Shard Inference & Confusion Matrices:** We run live forward passes over the entire test shard at $C_n^2 = 8.0 \\times 10^{-8}\\,\\mathrm{m}^{-2/3}$ ($750$ test samples per seed; $3{,}750$ across all 5 seeds) to compute the $15 \\times 15$ **row-normalized confusion matrices** and **per-mode Bit Error Rates (BER)**."""
    )
  )

  cells.append(
    new_code_cell(
      """import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

# Resolve repository root whether launched from repo root or `notebooks/`
ROOT = Path.cwd().resolve()
if not (ROOT / "csc").exists() and (ROOT.parent / "csc").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import h5py
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from flax import nnx

from csc.alphabet import class_labels
from csc.configs.loader import replay_for_side_effects
from csc.configs.serialize import read_json
from csc.data.manifest import DatasetManifest
from csc.data.registry import resolve_dataset
from csc.models.protocol import Batch
from csc.generate.config import PRESETS
from csc.generate.lg import MODES, BeamConfig, mode_basis, superpose
from csc.models.build import build_model, parameter_count
from csc.train.checkpoint import CheckpointManager
from csc.train.steps import predict_step

# Register sweep configs
replay_for_side_effects([ROOT / "configs" / "sweeps" / "pilot_hypothesis.py"])
print("JAX devices:", jax.devices())
print("Repository root:", ROOT)"""
    )
  )

  cells.append(
    new_markdown_cell(
      """## 1. Select Turbulence Level & Load Pre-Trained ShuffleNet-V2 Models

Each of the 15 transmitted symbols is represented by a 4-bit binary character $b_1 b_2 b_3 b_4 \\in \\{0,1\\}^4 \\setminus \\{\\texttt{0000}\\}$ indicating which of the four Laguerre–Gaussian basis modes are active:
- Bit 1 (`1000`): $\\mathrm{LG}_{0,1}$
- Bit 2 (`0100`): $\\mathrm{LG}_{1,4}$
- Bit 3 (`0010`): $\\mathrm{LG}_{0,-6}$
- Bit 4 (`0001`): $\\mathrm{LG}_{1,9}$"""
    )
  )

  cells.append(
    new_code_cell(
      """# Choose any of the 13 turbulence levels in study50_pilots_hrmix:
# {4.4e-10, 8.0e-10, 1.4e-09, 2.5e-09, 4.4e-09, 8.0e-09, 1.4e-08,
#  2.5e-08, 4.4e-08, 6.0e-08, 7.0e-08, 7.5e-08, 8.0e-08}
CN2_TAG = "8.0e-08"
BACKBONE = "shufflenet"
SEED = 0  # Primary seed for single-model visualization (0..4 available)

MANIFEST_PATH = ROOT / "data" / "v2" / "study50_pilots_hrmix" / "manifest.json"
RUNS_ROOT = ROOT / "runs" / "pilot_study" / "all_per_image_zscore_10k_hrmix" / BACKBONE

ARM_SPECS = [
    ("plain", "No Pilots (plain)"),
    ("same_real_global", "Pilots + FiLM (global)"),
    ("same_real_spatial", "Pilots + Concat (spatial)"),
]

LABELS = class_labels(4)  # ['1000', '0100', ..., '1111']
MODE_NAMES = [f"LG_{{{p},{l}}}" for p, l in MODES]

def find_run_dir(arm: str, seed: int = 0) -> Path:
    seed_dir = RUNS_ROOT / arm / f"seed{seed}"
    cands = [
        p for p in seed_dir.iterdir()
        if (p / "DONE").exists() and (p / "checkpoints" / "best").exists()
    ]
    if not cands:
        raise FileNotFoundError(f"No finished checkpoint found in {seed_dir}")
    return max(cands, key=lambda p: p.stat().st_mtime)

def load_trained_model(arm: str, seed: int = 0):
    run_dir = find_run_dir(arm, seed)
    cfg = read_json(run_dir / "config.json")
    model = build_model(cfg.model, rngs=nnx.Rngs(0))
    ckpt_mgr = CheckpointManager(run_dir / "checkpoints")
    record = ckpt_mgr.restore_named(model, "best")
    model.eval()
    return model, cfg, run_dir, int(record.get("step", -1))

models = {}
configs = {}
for arm, label in ARM_SPECS:
    model, cfg, run_dir, best_step = load_trained_model(arm, seed=SEED)
    models[arm] = model
    configs[arm] = cfg
    print(f"{label:28s} | params: {parameter_count(model):>8,d} | best val step: {best_step:>5d} | dir: {run_dir.name}")"""
    )
  )

  cells.append(
    new_markdown_cell(
      """## 2. Load the Single-Turbulence Test Shard & Reconstruct Ground-Truth Initial Beams ($z=0$)

We load the test shard for $C_n^2 = 8.0 \\times 10^{-8}\\,\\mathrm{m}^{-2/3}$ ($50$ realizations $\\times 15$ classes $= 750$ test samples) and build the analytic $50 \\times 50$ Laguerre–Gaussian basis at the transmitter plane $z=0$ so we can inspect:
1. The **ground-truth transmitted beam** $|A_0(x,y)|^2$ at $z=0$ (before turbulence),
2. The **received turbulent symbol beam** $|A_Z(x,y)|^2$ at $z=Z=2.5\\,\\mathrm{m}$ fed into the neural network (after per-image $z$-score normalization),
3. The **$K=4$ pilot beams** $|A_Z^{\\text{ref},(k)}(x,y)|^2$ at $z=Z=2.5\\,\\mathrm{m}$ that propagated through the **same** 3D refractive-index realization $\\delta n(\\mathbf{x})$."""
    )
  )

  cells.append(
    new_code_cell(
      """manifest = DatasetManifest.load(MANIFEST_PATH)
dataset_key = f"lg15/res50_bin10/test/cn2_{CN2_TAG}"
shard_info = resolve_dataset(dataset_key, manifest)[0]
shard_path = manifest.resolve(shard_info)
print(f"Loaded test shard: {shard_path.relative_to(ROOT)} (C_n^2 = {shard_info.cn2:.1e} m^-2/3)")

with h5py.File(shard_path, "r") as f:
    psi_symbol = f["psi_symbol"][:]   # (50, 15, 50, 50) complex64 field at z=Z
    psi_pilot = f["psi_pilot"][:]     # (50, 15, 4, 50, 50) complex64 pilot fields at z=Z
    coeffs = f["coeffs"][:]           # (50, 15, 4) complex64 transmitted mode weights at z=0

nominal_codebook = np.array([[float(ch) for ch in s] for s in LABELS], dtype=np.complex64)  # (15, 4) nominal 0/1 mode weights

n_realizations, n_classes, H, W = psi_symbol.shape
n_pilots = psi_pilot.shape[2]
print(f"Shard shapes: psi_symbol={psi_symbol.shape}, psi_pilot={psi_pilot.shape}, coeffs={coeffs.shape}")

# Construct the 50x50 transmitter-plane (z=0) LG basis on the 5cm x 5cm window
class SensorGridConfig:
    nx = W
    ny = H
    dx = 1.0e-3  # 1 mm detector pixel pitch (50 px = 5 cm)
    dy = 1.0e-3
    lx = W * dx
    ly = H * dy
    n0 = PRESETS["study"].n0
    k0 = 2.0 * np.pi / PRESETS["study"].wavelength

basis_z0 = np.asarray(mode_basis(SensorGridConfig(), BeamConfig(), modes=MODES, z=0.0))  # (4, 50, 50)

def ground_truth_beam_intensity(coeff_vec: np.ndarray) -> np.ndarray:
    \"\"\"Compute the ground-truth initial intensity |A_0(x, y)|^2 at z=0 from mode weights.\"\"\"
    field0 = np.tensordot(coeff_vec.astype(np.complex64), basis_z0, axes=(0, 0))
    return (np.abs(field0) ** 2).astype(np.float32)

def zscore_per_image(img: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    \"\"\"Per-image z-score normalization applied by the data pipeline before feeding the model.\"\"\"
    mean = img.mean(axis=(-2, -1), keepdims=True)
    std = img.std(axis=(-2, -1), keepdims=True)
    return ((img - mean) / (std + eps)).astype(np.float32)

# Precompute all 15 nominal initial beams (z=0) and one realization at z=Z for overview
fig, axes = plt.subplots(2, 15, figsize=(16, 2.5))
realization_idx = 0
for c_idx in range(n_classes):
    gt_nom = ground_truth_beam_intensity(nominal_codebook[c_idx])
    rx_int = np.abs(psi_symbol[realization_idx, c_idx]) ** 2
    axes[0, c_idx].imshow(gt_nom, cmap="inferno")
    axes[0, c_idx].set_title(LABELS[c_idx], fontsize=8, family="monospace")
    axes[0, c_idx].axis("off")
    axes[1, c_idx].imshow(zscore_per_image(rx_int), cmap="inferno")
    axes[1, c_idx].axis("off")
axes[0, 0].set_ylabel("z = 0\\n(Ground truth)", fontsize=8)
axes[1, 0].set_ylabel(f"z = Z\\n(Cn2={CN2_TAG})", fontsize=8)
for r in range(2):
    axes[r, 0].yaxis.set_visible(True)
    axes[r, 0].set_xticks([])
    axes[r, 0].set_yticks([])
fig.suptitle(f"All 15 LG Superposition Characters: Ground-Truth Initial Beam (z=0) vs. Turbulent Input Fed to Model (z=Z, Realization {realization_idx})", fontsize=10, y=1.03)
plt.tight_layout()
plt.show()"""
    )
  )

  cells.append(
    new_markdown_cell(
      """## 3. Run Live Inference on All 750 Test Samples & Inspect Individual Predictions

Next, we build the normalized test batches exactly as the evaluation pipeline does (`per_image_zscore` on both the received symbol intensity $|\\psi_{\\text{symbol}}|^2$ and the $K=4$ pilot intensities $|\\psi_{\\text{pilot}}|^2$) and run a forward pass through all three ShuffleNet-V2 models:
- `No Pilots (plain)`
- `Pilots + FiLM (global)`
- `Pilots + Concat (spatial)`

We then visualize individual test samples side by side:
1. **Ground-Truth Initial Beam ($z=0$)** with the transmitted 4-bit character,
2. **Turbulent Symbol Beam Fed to the Model ($z=Z$, $z$-scored)**,
3. **The $K=4$ Pilot Beams Fed to the Conditioned Models ($z=Z$, $z$-scored)**,
4. **Predicted Character & Confidence** from each of the three models."""
    )
  )

  cells.append(
    new_code_cell(
      """def prepare_shard_arrays(psi_sym: np.ndarray, psi_pil: np.ndarray, cn2_val: float):
    \"\"\"Convert raw complex fields from a shard into normalized model inputs.\"\"\"
    n_real, n_cls, H, W = psi_sym.shape
    k_pil = psi_pil.shape[2]
    N = n_real * n_cls

    sym_int = (np.abs(psi_sym) ** 2).astype(np.float32).reshape(N, H, W)
    pil_int = (np.abs(psi_pil) ** 2).astype(np.float32).reshape(N, k_pil, H, W)

    x_norm = zscore_per_image(sym_int)[..., None]          # (N, 50, 50, 1)
    cond_norm = zscore_per_image(pil_int)[..., None]       # (N, 4, 50, 50, 1)

    y = np.tile(np.arange(n_cls, dtype=np.int32), n_real)  # (N,)
    y_modes = np.array([[int(ch) for ch in LABELS[c]] for c in y], dtype=np.int8)
    log_cn2 = np.full(N, np.log10(cn2_val), dtype=np.float32)
    cond_chars = np.broadcast_to(np.arange(k_pil, dtype=np.int32)[None, :], (N, k_pil)).copy()
    cond_mask = np.ones((N, k_pil), dtype=bool)
    realization_id = np.repeat(np.arange(n_real, dtype=np.int32), n_cls)
    cond_rids = np.broadcast_to(realization_id[:, None], (N, k_pil)).copy()

    return {
        "x": x_norm,
        "cond": cond_norm,
        "y": y,
        "y_modes": y_modes,
        "log_cn2": log_cn2,
        "cond_chars": cond_chars,
        "cond_mask": cond_mask,
        "realization_id": realization_id,
        "cond_realization_ids": cond_rids,
    }

def run_model_inference(model, cfg, arrays: dict, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    \"\"\"Run batched forward pass and return (probs, preds) over all N samples.\"\"\"
    N = arrays["x"].shape[0]
    is_cond = cfg.model.requires_conditioning
    logits_list = []
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        batch = Batch(
            x=arrays["x"][start:end],
            y=arrays["y"][start:end],
            y_modes=arrays["y_modes"][start:end],
            log_cn2=arrays["log_cn2"][start:end],
            cond=arrays["cond"][start:end] if is_cond else None,
            cond_chars=arrays["cond_chars"][start:end] if is_cond else None,
            cond_mask=arrays["cond_mask"][start:end] if is_cond else None,
            cond_realization_ids=arrays["cond_realization_ids"][start:end] if is_cond else None,
            shard_id=np.zeros(end - start, dtype=np.int32),
            realization_id=arrays["realization_id"][start:end],
        )
        out = predict_step(model, batch)
        logits_list.append(np.asarray(jax.device_get(out.logits), dtype=np.float32))
    logits = np.concatenate(logits_list, axis=0)
    # Softmax probabilities
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / exp_l.sum(axis=-1, keepdims=True)
    preds = np.argmax(probs, axis=-1)
    return probs, preds

arrays = prepare_shard_arrays(psi_symbol, psi_pilot, shard_info.cn2)
results_seed0 = {}
for arm, title in ARM_SPECS:
    probs, preds = run_model_inference(models[arm], configs[arm], arrays)
    acc = float((preds == arrays["y"]).mean() * 100.0)
    results_seed0[arm] = {"probs": probs, "preds": preds, "acc": acc}
    print(f"[Seed {SEED}] {title:28s} | Test accuracy at C_n^2 = {CN2_TAG}: {acc:6.2f}% ({int((preds == arrays['y']).sum())}/{len(preds)})")"""
    )
  )

  cells.append(
    new_code_cell(
      """def plot_inference_gallery(sample_indices: list[int]):
    \"\"\"Visualize Ground-Truth Beam (z=0), Turbulent Beam + Pilots Fed to Model (z=Z), and Predicted Characters.\"\"\"
    n_rows = len(sample_indices)
    fig, axes = plt.subplots(
        n_rows, 7, figsize=(15.5, 2.35 * n_rows),
        gridspec_kw={"width_ratios": [1.0, 1.0, 0.85, 0.85, 0.85, 0.85, 2.15]}
    )
    if n_rows == 1:
        axes = axes[None, :]

    pilot_chars = ("1000", "0100", "0010", "0001")
    pilot_titles = [
        "Pilot 1: 1000\\n(LG_{0,1})",
        "Pilot 2: 0100\\n(LG_{1,4})",
        "Pilot 3: 0010\\n(LG_{0,-6})",
        "Pilot 4: 0001\\n(LG_{1,9})",
    ]

    for row_i, idx in enumerate(sample_indices):
        r_idx = idx // n_classes
        c_idx = idx % n_classes
        gt_char = LABELS[c_idx]
        active_modes = [MODE_NAMES[m] for m, b in enumerate(gt_char) if b == "1"]

        # 1. Ground-truth initial beam at z=0 (with actual transmitted coefficients)
        gt_img = ground_truth_beam_intensity(coeffs[r_idx, c_idx])
        ax_gt = axes[row_i, 0]
        ax_gt.imshow(gt_img, cmap="inferno")
        ax_gt.set_title(f"GT Beam (z=0)\\nChar: {gt_char}", fontsize=8.5, fontweight="bold")
        ax_gt.set_ylabel(f"Realization #{r_idx}\\n({' + '.join(active_modes)})", fontsize=7.5)
        ax_gt.set_xticks([])
        ax_gt.set_yticks([])

        # 2. Turbulent symbol beam fed to model at z=Z (z-scored)
        rx_norm = arrays["x"][idx, :, :, 0]
        ax_rx = axes[row_i, 1]
        ax_rx.imshow(rx_norm, cmap="inferno")
        ax_rx.set_title(f"Model Input (z=Z)\\nTarget A_Z (z-score)", fontsize=8.5, fontweight="bold")
        ax_rx.axis("off")

        # 3..6. The K=4 Pilot beams fed to the conditioned models (same realization r_idx)
        for p_i in range(4):
            ax_p = axes[row_i, 2 + p_i]
            ax_p.imshow(arrays["cond"][idx, p_i, :, :, 0], cmap="viridis")
            if row_i == 0:
                ax_p.set_title(pilot_titles[p_i], fontsize=8)
            else:
                ax_p.set_title(f"Pilot {p_i+1} ({pilot_chars[p_i]})", fontsize=7.5)
            ax_p.axis("off")

        # 7. Model predictions panel
        ax_txt = axes[row_i, 6]
        ax_txt.axis("off")
        ax_txt.set_xlim(0, 1)
        ax_txt.set_ylim(0, 1)
        ax_txt.text(
            0.02, 0.92,
            f"Ground-Truth Character:  {gt_char}   (Class #{c_idx})",
            fontsize=9, fontweight="bold", family="monospace", va="top"
        )

        y_pos = 0.70
        for arm, arm_label in ARM_SPECS:
            pred_c = int(results_seed0[arm]["preds"][idx])
            probs = results_seed0[arm]["probs"][idx]
            pred_char = LABELS[pred_c]
            conf = float(probs[pred_c]) * 100.0
            correct = (pred_c == c_idx)
            status = "CORRECT" if correct else "WRONG  "
            color = "#007a33" if correct else "#c0392b"
            top3 = np.argsort(probs)[::-1][:3]
            top3_str = ", ".join(f"{LABELS[k]}:{probs[k]*100:.0f}%" for k in top3)

            ax_txt.text(
                0.02, y_pos,
                f"{arm_label:25s} -> Pred: {pred_char} ({conf:5.1f}%) [{status}]\\n"
                f"   Top-3 probs: {top3_str}",
                fontsize=8, family="monospace", color=color, va="top",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#f4f9f5" if correct else "#fdf2f2", edgecolor=color, alpha=0.85, lw=0.8)
            )
            y_pos -= 0.29

    plt.suptitle(
        f"ShuffleNet-V2 Live Inference at Strong Turbulence (C_n^2 = {CN2_TAG} m^-2/3): Ground-Truth Beam, Model Inputs & Predictions",
        fontsize=10.5, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    plt.show()

# Pick 5 diverse test samples across different realizations and symbol complexities (1-mode, 2-mode, 3-mode, 4-mode)
sample_indices = [0 * 15 + 0, 3 * 15 + 5, 7 * 15 + 9, 12 * 15 + 12, 25 * 15 + 14]
plot_inference_gallery(sample_indices)"""
    )
  )

  cells.append(
    new_markdown_cell(
      """## 4. Compute & Plot Confusion Matrices and Bit Error Rates (BER)

Finally, we compute the $15 \\times 15$ **row-normalized confusion matrices** at $C_n^2 = 8.0 \\times 10^{-8}\\,\\mathrm{m}^{-2/3}$ directly from live ShuffleNet-V2 model inference across all 5 training seeds ($5 \\times 750 = 3{,}750$ test evaluations per arm), matching Figure 5 (`confusion_shufflenet.pdf`) in the manuscript.

Because each symbol is a 4-bit word over $(\\mathrm{LG}_{0,1}, \\mathrm{LG}_{1,4}, \\mathrm{LG}_{0,-6}, \\mathrm{LG}_{1,9})$, we also compute:
- **Overall Symbol Classification Accuracy (%)**
- **Average Bit Error Rate (BER, %)** and **Per-Mode BER (%)**
- **Fraction of Symbol Errors that Flip Only a Single Mode (Hamming distance = 1)**"""
    )
  )

  cells.append(
    new_code_cell(
      """confusion_counts = {arm: np.zeros((n_classes, n_classes), dtype=np.int64) for arm, _ in ARM_SPECS}
seed_accuracies = {arm: [] for arm, _ in ARM_SPECS}

for seed in range(5):
    for arm, title in ARM_SPECS:
        model_s, cfg_s, _, _ = load_trained_model(arm, seed=seed)
        _, preds_s = run_model_inference(model_s, cfg_s, arrays)
        y_true = arrays["y"]
        acc_s = float((preds_s == y_true).mean() * 100.0)
        seed_accuracies[arm].append(acc_s)
        # Accumulate 15x15 confusion matrix counts
        np.add.at(confusion_counts[arm], (y_true, preds_s), 1)

# Bit-level error analysis
bits = np.array([[int(ch) for ch in s] for s in LABELS])  # (15, 4)
hamming_dist = (bits[:, None, :] != bits[None, :, :]).sum(axis=-1)  # (15, 15)

print(f"=== ShuffleNet-V2 Summary at C_n^2 = {CN2_TAG} m^-2/3 (5 seeds x 750 samples = 3,750 evaluations) ===")
for arm, title in ARM_SPECS:
    c = confusion_counts[arm].astype(np.float64)
    accs = np.array(seed_accuracies[arm])
    per_mode_ber = [
        float((c * (bits[:, None, m] != bits[None, :, m])).sum() / c.sum()) * 100.0
        for m in range(4)
    ]
    mean_ber = float(np.mean(per_mode_ber))
    total_errors = float((c * (hamming_dist > 0)).sum())
    one_bit_frac = float((c * (hamming_dist == 1)).sum() / max(total_errors, 1.0)) * 100.0
    modes_str = ", ".join(f"{MODE_NAMES[m]}: {per_mode_ber[m]:.1f}%" for m in range(4))
    print(
        f"{title:28s} | Symbol Acc: {accs.mean():5.1f} ± {accs.std(ddof=1):4.1f}% "
        f"| Mean BER: {mean_ber:4.1f}% ({modes_str}) | 1-bit errors: {one_bit_frac:4.1f}%"
    )

# Plot side-by-side row-normalized confusion matrices
fig = plt.figure(figsize=(14.5, 4.6))
gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.045], wspace=0.15)
ticks = np.arange(n_classes)
im = None

for k, (arm, title) in enumerate(ARM_SPECS):
    ax = fig.add_subplot(gs[k])
    c = confusion_counts[arm].astype(np.float64)
    row_norm = c / c.sum(axis=1, keepdims=True)
    accs = np.array(seed_accuracies[arm])
    im = ax.imshow(row_norm, cmap="Blues", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_xticks(ticks)
    ax.set_xticklabels(LABELS, rotation=90, fontsize=8, family="monospace")
    ax.set_yticks(ticks)
    ax.set_yticklabels(LABELS if k == 0 else [], fontsize=8, family="monospace")
    ax.set_xlabel("Predicted character", fontsize=9.5)
    if k == 0:
        ax.set_ylabel("Transmitted (ground-truth) character", fontsize=9.5)
    ax.set_title(
        f"({'abc'[k]}) {title}\\nAccuracy: {accs.mean():.1f} ± {accs.std(ddof=1):.1f}%",
        fontsize=10, fontweight="bold"
    )

cax = fig.add_subplot(gs[3])
cb = fig.colorbar(im, cax=cax)
cb.set_label("Fraction of transmitted symbol", fontsize=9.5)
fig.suptitle(
    f"Row-Normalized Confusion Matrices of ShuffleNet-V2 at C_n^2 = {CN2_TAG} m^-2/3 (Summed over 5 Seeds, 3,750 Samples)",
    fontsize=11, fontweight="bold", y=1.02
)
plt.show()"""
    )
  )

  nb.cells = cells
  return nb


def main() -> int:
  NB_PATH.parent.mkdir(parents=True, exist_ok=True)
  nb = build_notebook()
  with open(NB_PATH, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)
  print(f"Wrote {NB_PATH}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
