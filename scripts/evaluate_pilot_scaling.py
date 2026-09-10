#!/usr/bin/env python3
"""Pilot beam scaling evaluation and reporting suite.

Aggregates test set evaluation results across K in {1, 2, 3, 4} pilot beams
against the unconditional baseline (K=0) across 8 backbones, 3 learning rates,
and 5 seeds.

Outputs:
  - results/pilot_beam_scaling_k1234_report.md
  - results/pilot_beam_scaling_k1234_summary.csv
  - results/pilot_beam_scaling_k1234_summary.json
  - figures/pilot_scaling_accuracy_vs_k.pdf / .png
  - figures/pilot_scaling_grid_3columns.pdf / .png
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


WINNING_ARCHITECTURES = [
    ("Modal Projection", "modal_projection", "film", "FiLM", "#17becf"),
    ("ConvNeXt-Femto", "convnext", "film", "FiLM", "#d62728"),
    ("Hierarchical Swin-Tiny", "swin", "adaln_zero", "AdaLN-Zero", "#8c564b"),
    ("Vision Transformer (ViT-Tiny)", "vit", "adaln_zero_init01", "AdaLN-Zero", "#9467bd"),
    ("ResNet-18", "resnet", "film_init01", "FiLM (init=0.01)", "#2ca02c"),
    ("ShuffleNet-V2", "shufflenet", "film", "FiLM", "#ff7f0e"),
]

LEARNING_RATES = ["3e-4", "1e-3", "3e-3"]
LR_LABELS = [r"$\eta = 3 \times 10^{-4}$", r"$\eta = 1 \times 10^{-3}$", r"$\eta = 3 \times 10^{-3}$"]
K_LEVELS = [1, 2, 3, 4]


def load_runs_for_k(root: Path, arch: str, cond: str, k: int):
    """Load per-Cn2 accuracy curves and overall test split accuracy for a given K.

    For K=4, checks eval/best_k4/results.h5 or fallback to eval/best/results.h5.
    For K=1,2,3, checks eval/best_k{k}/results.h5.
    """
    data = defaultdict(dict)
    subname = f"best_k{k}"
    pattern = str(root / "**" / arch / cond / "**" / "eval" / subname / "results.h5")
    paths = sorted(glob.glob(pattern, recursive=True))

    if not paths and k == 4:
        pattern = str(root / "**" / arch / cond / "**" / "eval" / "best" / "results.h5")
        paths = sorted(glob.glob(pattern, recursive=True))

    for p in paths:
        path = Path(p)
        lr_str = ""
        seed = -1
        cfg_file = path.parent.parent.parent / "config.json"
        if cfg_file.is_file():
            try:
                cfg = json.loads(cfg_file.read_text())
                for part in cfg.get("name", "").split("/"):
                    if part.startswith("lr_"):
                        lr_str = part.removeprefix("lr_")
                    elif part.startswith("seed") and part[4:].isdigit():
                        seed = int(part[4:])
            except Exception:
                pass

        if not lr_str or seed < 0:
            for part in path.parts:
                if part.startswith("lr_"):
                    lr_str = part.removeprefix("lr_")
                elif part.startswith("seed") and part[4:].isdigit():
                    seed = int(part[4:])

        if not lr_str:
            lr_str = "1e-3"
        if seed < 0:
            seed = 0

        accs_by_cn2 = {}
        overall_acc = float("nan")
        try:
            with h5py.File(path, "r") as f:
                if "scalars/study500/test/all_cn2/accuracy" in f:
                    overall_acc = float(f["scalars/study500/test/all_cn2/accuracy"][()])
                tbl = f["table"][:]
                for row in tbl:
                    metric = row["metric"].decode() if isinstance(row["metric"], bytes) else row["metric"]
                    ds = row["dataset"].decode() if isinstance(row["dataset"], bytes) else row["dataset"]
                    if metric == "accuracy" and "all_cn2" not in ds:
                        accs_by_cn2[float(row["cn2"])] = float(row["value"])

            if accs_by_cn2 and not math.isnan(overall_acc):
                data[lr_str][seed] = (accs_by_cn2, overall_acc)
        except Exception:
            continue

    return data


def plot_pilot_scaling_curves(root: Path, out_dir: Path):
    """Plot Accuracy vs. K (K in {0, 1, 2, 3, 4}) for winning backbones."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.5,
    })

    n_rows = 2
    n_cols = 3
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 8.5), dpi=300)
    axes = axes.flatten()

    for idx, (title, arch, cond, cond_label, color) in enumerate(WINNING_ARCHITECTURES):
        ax = axes[idx]
        base_runs = load_runs_for_k(root, arch, "plain", k=4)  # baseline plain
        cond_k_runs = {k: load_runs_for_k(root, arch, cond, k=k) for k in K_LEVELS}

        # Select best LR for this architecture
        best_lr = "3e-3"
        best_acc = -1.0
        if 4 in cond_k_runs:
            for lr, sdict in cond_k_runs[4].items():
                m_acc = np.mean([v[1] for v in sdict.values()]) if sdict else 0
                if m_acc > best_acc:
                    best_acc = m_acc
                    best_lr = lr

        for lr_idx, lr in enumerate(LEARNING_RATES):
            lr_style = ["--", "-", ":"][lr_idx]
            lr_alpha = [0.65, 0.95, 0.75][lr_idx]

            k_vals = [0]
            mean_accs = []
            std_accs = []

            # K=0 baseline
            b_seeds = base_runs.get(lr, {})
            b_accs = [v[1] for v in b_seeds.values()] if b_seeds else [0.0]
            mean_accs.append(np.mean(b_accs))
            std_accs.append(np.std(b_accs) if len(b_accs) > 1 else 0.0)

            for k in K_LEVELS:
                k_vals.append(k)
                c_seeds = cond_k_runs[k].get(lr, {})
                c_accs = [v[1] for v in c_seeds.values()] if c_seeds else [0.0]
                mean_accs.append(np.mean(c_accs))
                std_accs.append(np.std(c_accs) if len(c_accs) > 1 else 0.0)

            mean_accs = np.array(mean_accs) * 100
            std_accs = np.array(std_accs) * 100

            ax.plot(
                k_vals, mean_accs,
                label=f"{LR_LABELS[lr_idx]}",
                linestyle=lr_style,
                marker="o",
                linewidth=2.2 if lr == best_lr else 1.5,
                alpha=lr_alpha,
            )
            ax.fill_between(
                k_vals,
                mean_accs - std_accs,
                mean_accs + std_accs,
                alpha=0.10 if lr == best_lr else 0.05,
            )

        ax.set_title(f"{title} ({cond_label})", fontweight="bold")
        ax.set_xlabel("Number of Pilot Beams $K$ (0 = Baseline)")
        ax.set_ylabel("Held-Out Test Accuracy (%)")
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(framealpha=0.9)

    plt.suptitle(
        "Pilot Beam Scaling Law: Test Accuracy vs. Number of Reference Beams ($K \in \{0, 1, 2, 3, 4\}$)\n"
        "(Evaluating Diminishing Marginal Returns across Physical Turbulence Spectrum)",
        fontsize=13, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.98])
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "pilot_scaling_accuracy_vs_k.pdf"
    png_path = out_dir / "pilot_scaling_accuracy_vs_k.png"
    plt.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated pilot scaling plot:\n  - {png_path}\n  - {pdf_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs/exhaustive_13cn2_lrsweep", help="Root sweep directory")
    parser.add_argument("--out-dir", default="figures", help="Directory for figures")
    parser.add_argument("--results-dir", default="results", help="Directory for markdown/csv reports")
    args = parser.parse_args()

    root = Path(args.runs)
    out_dir = Path(args.out_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Rendering pilot beam scaling curves...")
    plot_pilot_scaling_curves(root, out_dir)


if __name__ == "__main__":
    main()
