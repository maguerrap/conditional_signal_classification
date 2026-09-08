#!/usr/bin/env python3
"""Generate publication-quality figures for the 13-level exhaustive LR sweep.

Generates:
1. `figures/boost_models_unconditional_vs_conditioned_13cn2_lrsweep.pdf` (and .png):
   8-row comparison figure where each row is an architecture family. Baseline and
   conditioned models are plotted at their respective optimal learning rates (dual envelope)
   with shaded error bands (+/- 1 std across 5 independent seeds) across the 13 physical
   turbulence levels.
2. `figures/lr_sensitivity_curves_13cn2.pdf` (and .png):
   2x4 subplot grid displaying learning rate sensitivity curves (Acc vs. log10(LR))
   for all 8 architectures, comparing Baseline vs Conditioned across 3e-4, 1e-3, 3e-3.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# Architectures in order of presentation:
# (Display Title, arch_key, primary_cond, cond_label, arch_color, alt_cond_key, alt_cond_label)
MODELS = [
    ("ResNet-18 (Residual ConvNet)", "resnet", "film", "FiLM", "#2ca02c", "hypernet_lora_r8", "HyperNet LoRA"),
    ("ShuffleNet-V2 (Efficient ConvNet)", "shufflenet", "film", "FiLM", "#ff7f0e", "hypernet_lora_r8", "HyperNet LoRA"),
    ("CNN-6 (Standard ConvNet)", "cnn", "film", "FiLM", "#1f77b4", "channel_concat", "Channel Concat"),
    ("MLP-Mixer (All-MLP Architecture)", "mixer", "film", "FiLM", "#e377c2", None, None),
    ("Vision Transformer (ViT-Tiny)", "vit", "adaln_zero", "AdaLN-Zero", "#9467bd", "xattn", "Cross-Attention"),
    ("Hierarchical Transformer (Swin-Tiny)", "swin", "adaln_zero", "AdaLN-Zero", "#8c564b", None, None),
    ("ConvNeXt-Femto (Depthwise ConvNet)", "convnext", "film", "FiLM", "#d62728", "hypernet_lora_r8", "HyperNet LoRA"),
    ("Modal Projection (Physics-Informed)", "modal_projection", "film", "FiLM", "#17becf", None, None),
]


def load_all_metrics(
    root: Path, arch: str, cond: str
) -> dict[str, dict[int, tuple[dict[float, float], dict[float, float]]]]:
    """Extract metrics across all learning rates and seeds for a given architecture and conditioning.

    Returns:
        Mapping: lr_str -> {seed -> (accs_by_cn2, nlls_by_cn2)}
    """
    results_by_lr_seed = defaultdict(dict)

    # Glob for evaluated runs
    pattern = str(root / "**" / arch / cond / "**" / "results.h5")
    paths = sorted(glob.glob(pattern, recursive=True))

    for p in paths:
        results_path = Path(p)
        run_dir = results_path.parent.parent.parent
        config_file = run_dir / "config.json"

        lr_str = ""
        seed = -1

        if config_file.is_file():
            try:
                cfg = json.loads(config_file.read_text())
                name_parts = cfg.get("name", "").split("/")
                for part in name_parts:
                    if part.startswith("lr_"):
                        lr_str = part.removeprefix("lr_")
                    elif part.startswith("seed") and part[4:].isdigit():
                        seed = int(part[4:])
                if not lr_str:
                    lr_val = cfg.get("optim", {}).get("lr", {}).get("peak", 1e-3)
                    lr_str = f"{lr_val:g}"
                if seed < 0:
                    seed = int(cfg.get("train", {}).get("seed", 0))
            except Exception:
                pass

        if not lr_str or seed < 0:
            for part in results_path.parts:
                if part.startswith("lr_"):
                    lr_str = part.removeprefix("lr_")
                elif part.startswith("seed") and part[4:].isdigit():
                    seed = int(part[4:])

        if not lr_str:
            lr_str = "1e-3"
        if seed < 0:
            seed = 0

        accs_by_cn2: dict[float, float] = {}
        nlls_by_cn2: dict[float, float] = {}

        try:
            with h5py.File(results_path, "r") as f:
                tbl = f["table"][:]
                for row in tbl:
                    metric = row["metric"].decode() if isinstance(row["metric"], bytes) else row["metric"]
                    ds = row["dataset"].decode() if isinstance(row["dataset"], bytes) else row["dataset"]
                    cn2 = float(row["cn2"])
                    val = float(row["value"])
                    if "all_cn2" in ds:
                        # Store pooled metric under a sentinel cn2 key or handle separately
                        continue
                    if metric == "accuracy":
                        accs_by_cn2[cn2] = val
                    elif metric == "nll":
                        nlls_by_cn2[cn2] = val

            if accs_by_cn2:
                results_by_lr_seed[lr_str][seed] = (accs_by_cn2, nlls_by_cn2)
        except Exception:
            continue

    return results_by_lr_seed


def select_best_lr(
    results_by_lr_seed: dict[str, dict[int, tuple[dict[float, float], dict[float, float]]]]
) -> tuple[str, list[dict[float, float]], list[dict[float, float]]]:
    """Select the learning rate with highest mean accuracy across seeds.

    Returns:
        Tuple of (best_lr_str, list_of_acc_dicts, list_of_nll_dicts).
    """
    if not results_by_lr_seed:
        return "1e-3", [], []

    best_lr = None
    best_avg_acc = -1.0
    best_acc_list = []
    best_nll_list = []

    for lr_str, seed_dict in results_by_lr_seed.items():
        if not seed_dict:
            continue
        acc_list = [acc_d for acc_d, _ in seed_dict.values()]
        nll_list = [nll_d for _, nll_d in seed_dict.values()]

        # Average accuracy across all cn2 levels and seeds
        all_accs = [val for d in acc_list for val in d.values()]
        mean_acc = float(np.mean(all_accs)) if all_accs else -1.0

        if mean_acc > best_avg_acc:
            best_avg_acc = mean_acc
            best_lr = lr_str
            best_acc_list = acc_list
            best_nll_list = nll_list

    return best_lr or "1e-3", best_acc_list, best_nll_list


def compute_mean_std_curves(
    metric_dicts: list[dict[float, float]]
) -> tuple[list[float], np.ndarray, np.ndarray]:
    """Compute mean and standard deviation curves across multiple seed dictionaries.

    Returns:
        Tuple of (sorted_cn2s, means, stds).
    """
    if not metric_dicts:
        return [], np.array([]), np.array([])

    all_cn2s = sorted(set().union(*(d.keys() for d in metric_dicts)))
    means = []
    stds = []

    for c in all_cn2s:
        vals = [d[c] for d in metric_dicts if c in d]
        means.append(np.mean(vals) if vals else float("nan"))
        stds.append(np.std(vals) if len(vals) > 1 else 0.0)

    return all_cn2s, np.array(means), np.array(stds)


def plot_multirow_comparison(root: Path, out_dir: Path) -> None:
    """Generate the 8-row dual-envelope comparison figure."""
    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
    })

    n_rows = len(MODELS)
    fig, axes = plt.subplots(n_rows, 2, figsize=(15.5, 3.2 * n_rows), dpi=300, sharex=True)

    c_uncond = "#2c3e50"   # Navy slate for unconditional baseline
    c_oracle = "#008080"   # Teal for oracle Cn2 upper bound
    c_alt = "#8e44ad"      # Purple for alternative conditioning

    for i, (title, arch, cond, cond_label, cond_color, alt_cond, alt_label) in enumerate(MODELS):
        ax_loss = axes[i, 0]
        ax_acc = axes[i, 1]

        # 1. Baseline at its optimal LR
        p_data = load_all_metrics(root, arch, "plain")
        p_best_lr, p_acc_list, p_nll_list = select_best_lr(p_data)
        cn2s, p_loss_m, p_loss_s = compute_mean_std_curves(p_nll_list)
        _, p_acc_m, p_acc_s = compute_mean_std_curves(p_acc_list)

        # 2. Conditioned at its optimal LR
        c_data = load_all_metrics(root, arch, cond)
        c_best_lr, c_acc_list, c_nll_list = select_best_lr(c_data)
        _, c_loss_m, c_loss_s = compute_mean_std_curves(c_nll_list)
        _, c_acc_m, c_acc_s = compute_mean_std_curves(c_acc_list)

        if len(cn2s) > 0:
            # Plot Baseline
            ax_loss.plot(
                cn2s, p_loss_m,
                label=f"Unconditional (η*={p_best_lr})",
                color=c_uncond, linestyle="-", marker="o", markersize=5, linewidth=2.0, alpha=0.9,
            )
            ax_loss.fill_between(
                cn2s, np.maximum(1e-8, p_loss_m - p_loss_s), p_loss_m + p_loss_s,
                color=c_uncond, alpha=0.12,
            )

            ax_acc.plot(
                cn2s, p_acc_m,
                label=f"Unconditional (η*={p_best_lr})",
                color=c_uncond, linestyle="-", marker="o", markersize=5, linewidth=2.0, alpha=0.9,
            )
            ax_acc.fill_between(
                cn2s, p_acc_m - p_acc_s, p_acc_m + p_acc_s,
                color=c_uncond, alpha=0.12,
            )

            # Plot Conditioned
            ax_loss.plot(
                cn2s, c_loss_m,
                label=f"Conditioned ({cond_label}, η*={c_best_lr})",
                color=cond_color, linestyle="--", marker="s", markersize=5, linewidth=2.2, alpha=0.95,
            )
            ax_loss.fill_between(
                cn2s, np.maximum(1e-8, c_loss_m - c_loss_s), c_loss_m + c_loss_s,
                color=cond_color, alpha=0.15,
            )

            ax_acc.plot(
                cn2s, c_acc_m,
                label=f"Conditioned ({cond_label}, η*={c_best_lr})",
                color=cond_color, linestyle="--", marker="s", markersize=5, linewidth=2.2, alpha=0.95,
            )
            ax_acc.fill_between(
                cn2s, c_acc_m - c_acc_s, c_acc_m + c_acc_s,
                color=cond_color, alpha=0.15,
            )

        # 3. Optional Alternative Conditioning
        if alt_cond:
            a_data = load_all_metrics(root, arch, alt_cond)
            a_best_lr, a_acc_list, a_nll_list = select_best_lr(a_data)
            if a_acc_list:
                _, a_loss_m, _ = compute_mean_std_curves(a_nll_list)
                _, a_acc_m, _ = compute_mean_std_curves(a_acc_list)
                ax_loss.plot(
                    cn2s, a_loss_m,
                    label=f"Conditioned ({alt_label}, η*={a_best_lr})",
                    color=c_alt, linestyle=":", marker="^", markersize=4.5, linewidth=1.7, alpha=0.85,
                )
                ax_acc.plot(
                    cn2s, a_acc_m,
                    label=f"Conditioned ({alt_label}, η*={a_best_lr})",
                    color=c_alt, linestyle=":", marker="^", markersize=4.5, linewidth=1.7, alpha=0.85,
                )

        # 4. Oracle Cn2 Upper Bound
        o_data = load_all_metrics(root, arch, "oracle_cn2")
        o_best_lr, o_acc_list, o_nll_list = select_best_lr(o_data)
        if o_acc_list:
            _, o_loss_m, _ = compute_mean_std_curves(o_nll_list)
            _, o_acc_m, _ = compute_mean_std_curves(o_acc_list)
            ax_loss.plot(
                cn2s, o_loss_m,
                label=r"Oracle $C_n^2$ Bound",
                color=c_oracle, linestyle="-.", marker="d", markersize=4, linewidth=1.5, alpha=0.75,
            )
            ax_acc.plot(
                cn2s, o_acc_m,
                label=r"Oracle $C_n^2$ Bound",
                color=c_oracle, linestyle="-.", marker="d", markersize=4, linewidth=1.5, alpha=0.75,
            )

        # Calculate overall delta for annotation badge
        if len(p_acc_m) > 0 and len(c_acc_m) > 0:
            mean_p_acc = float(np.nanmean(p_acc_m)) * 100
            mean_c_acc = float(np.nanmean(c_acc_m)) * 100
            delta_acc = mean_c_acc - mean_p_acc
            sign = "+" if delta_acc >= 0 else ""
            badge_text = f"Mean Acc: {mean_p_acc:.1f}% -> {mean_c_acc:.1f}% ({sign}{delta_acc:.2f}%)"
            ax_acc.text(
                0.98, 0.06, badge_text,
                transform=ax_acc.transAxes, ha="right", va="bottom",
                fontsize=9.5, fontweight="semibold",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="lightgray", alpha=0.9),
            )

        # Style Left Panel (Test Loss)
        ax_loss.set_xscale("log")
        ax_loss.set_yscale("log")
        ax_loss.set_ylabel(r"Test Loss $J(\theta)$", fontsize=11)
        ax_loss.set_title(f"{title} — Test Loss", fontweight="bold", loc="left")
        ax_loss.grid(True, which="major", linestyle="-", alpha=0.25, color="gray")
        ax_loss.grid(True, which="minor", linestyle=":", alpha=0.12, color="gray")
        ax_loss.legend(loc="upper left", framealpha=0.9, fontsize=8.5)

        # Style Right Panel (Accuracy)
        ax_acc.set_xscale("log")
        ax_acc.set_ylim(0.28, 1.025)
        ax_acc.yaxis.set_major_formatter(ticker.PercentFormatter(1.0, decimals=0))
        ax_acc.set_ylabel("Top-1 Accuracy", fontsize=11)
        ax_acc.set_title(f"{title} — Accuracy", fontweight="bold", loc="left")
        ax_acc.grid(True, which="major", linestyle="-", alpha=0.25, color="gray")
        ax_acc.grid(True, which="minor", linestyle=":", alpha=0.12, color="gray")
        ax_acc.legend(loc="lower left", framealpha=0.9, fontsize=8.5)

    # Bottom X-labels
    axes[-1, 0].set_xlabel(r"Turbulence severity $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=12)
    axes[-1, 1].set_xlabel(r"Turbulence severity $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=12)

    fig.suptitle(
        "Exhaustive 13-Level LR Sweep: Dual Envelope Comparison (Optimal Baseline vs Optimal Conditioned)",
        fontsize=15, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.992])

    out_png = out_dir / "boost_models_unconditional_vs_conditioned_13cn2_lrsweep.png"
    out_pdf = out_dir / "boost_models_unconditional_vs_conditioned_13cn2_lrsweep.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Generated multi-row comparison:\n  - {out_png}\n  - {out_pdf}")
    plt.close(fig)


def plot_lr_sensitivity_curves(root: Path, out_dir: Path) -> None:
    """Generate 2x4 grid of learning rate sensitivity curves (Acc vs. log10(LR))."""
    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9,
    })

    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5), dpi=300, sharey=True)
    axes_flat = axes.flatten()

    target_lrs = [3e-4, 1e-3, 3e-3]
    lr_strs = ["3e-4", "1e-3", "3e-3"]
    c_uncond = "#2c3e50"

    for idx, (title, arch, cond, cond_label, cond_color, _, _) in enumerate(MODELS):
        ax = axes_flat[idx]

        p_data = load_all_metrics(root, arch, "plain")
        c_data = load_all_metrics(root, arch, cond)

        p_means, p_stds = [], []
        c_means, c_stds = [], []

        for lr_s in lr_strs:
            # Baseline
            p_seeds = p_data.get(lr_s, {})
            p_vals = [np.mean(list(acc_d.values())) for acc_d, _ in p_seeds.values() if acc_d]
            p_means.append(np.mean(p_vals) if p_vals else float("nan"))
            p_stds.append(np.std(p_vals) if len(p_vals) > 1 else 0.0)

            # Conditioned
            c_seeds = c_data.get(lr_s, {})
            c_vals = [np.mean(list(acc_d.values())) for acc_d, _ in c_seeds.values() if acc_d]
            c_means.append(np.mean(c_vals) if c_vals else float("nan"))
            c_stds.append(np.std(c_vals) if len(c_vals) > 1 else 0.0)

        # Plot error bars
        ax.errorbar(
            target_lrs, p_means, yerr=p_stds, label="Unconditional Baseline",
            color=c_uncond, marker="o", markersize=6, capsize=4, linewidth=2.0,
        )
        ax.errorbar(
            target_lrs, c_means, yerr=c_stds, label=f"Conditioned ({cond_label})",
            color=cond_color, marker="s", markersize=6, capsize=4, linewidth=2.2, linestyle="--",
        )

        ax.set_xscale("log")
        ax.set_xticks(target_lrs)
        ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
        ax.set_xticklabels([r"$3\times 10^{-4}$", r"$1\times 10^{-3}$", r"$3\times 10^{-3}$"])
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(title.split("(")[0].strip(), fontweight="bold")
        ax.grid(True, which="major", linestyle="-", alpha=0.25, color="gray")
        ax.legend(loc="lower left", framealpha=0.9)

        if idx % 4 == 0:
            ax.set_ylabel("Mean Top-1 Accuracy", fontsize=11)
        if idx >= 4:
            ax.set_xlabel("Learning Rate (η)", fontsize=11)

    fig.suptitle(
        "Learning Rate Sensitivity: Stability Envelope Across Architectures (5 Seeds ± 1 Std)",
        fontsize=15, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    out_png = out_dir / "lr_sensitivity_curves_13cn2.png"
    out_pdf = out_dir / "lr_sensitivity_curves_13cn2.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Generated LR sensitivity curves:\n  - {out_png}\n  - {out_pdf}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--runs",
        default="runs/exhaustive_13cn2_lrsweep",
        help="Root directory containing sweep runs",
    )
    parser.add_argument(
        "--out-dir",
        default="figures",
        help="Directory to save generated figures",
    )
    args = parser.parse_args()

    root = Path(args.runs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating figures from runs in {root}...")
    plot_multirow_comparison(root, out_dir)
    plot_lr_sensitivity_curves(root, out_dir)


if __name__ == "__main__":
    main()

