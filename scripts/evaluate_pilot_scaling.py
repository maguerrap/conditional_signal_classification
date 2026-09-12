#!/usr/bin/env python3
"""Pilot beam scaling evaluation and reporting suite.

Aggregates test set evaluation results across K in {1, 2, 3, 4} pilot beams
against the unconditional baseline (K=0) across 8 backbones, 3 learning rates,
and 5 seeds.

Outputs:
  - results/pilot_beam_scaling_k1234_report.md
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


def compute_curve(seed_dict: dict[int, tuple[dict[float, float], float]]) -> tuple[list[float], np.ndarray, np.ndarray, float]:
    """Compute mean and standard deviation curves across seeds."""
    if not seed_dict:
        return [], np.array([]), np.array([]), 0.0

    all_cn2s = sorted(set().union(*[d[0].keys() for d in seed_dict.values()]))
    means = []
    stds = []
    overall_accs = [d[1] for d in seed_dict.values() if not math.isnan(d[1])]

    for c in all_cn2s:
        vals = [d[0][c] for d in seed_dict.values() if c in d[0]]
        means.append(np.mean(vals) if vals else float("nan"))
        stds.append(np.std(vals) if len(vals) > 1 else 0.0)

    overall_mean = float(np.mean(overall_accs)) if overall_accs else 0.0
    return all_cn2s, np.array(means), np.array(stds), overall_mean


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
        ax.set_xlabel(r"Number of Pilot Beams $K$ (0 = Baseline)")
        ax.set_ylabel("Held-Out Test Accuracy (%)")
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(framealpha=0.9)

    plt.suptitle(
        r"Pilot Beam Scaling Law: Test Accuracy vs. Number of Reference Beams ($K \in \{0, 1, 2, 3, 4\}$)" "\n"
        r"(Evaluating Diminishing Marginal Returns across Physical Turbulence Spectrum)",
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


def plot_pilot_scaling_grid_3columns(root: Path, out_dir: Path):
    """Generate 3-column Accuracy vs. Cn2 Grid for K in {0, 1, 2, 3, 4}.

    Columns: Learning rates [3e-4, 1e-3, 3e-3]
    Rows: Winning architectures
    Curves per cell: K=0, K=1, K=2, K=3, K=4
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.0,
        "figure.titlesize": 13,
    })

    n_rows = len(WINNING_ARCHITECTURES)
    n_cols = len(LEARNING_RATES)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(16.0, 2.85 * n_rows),
        dpi=300,
        sharex=True,
    )

    k_styles = {
        0: {"color": "#2b2d42", "ls": "--", "marker": "o", "lw": 1.8, "alpha": 0.85, "label": "K=0 (Base)"},
        1: {"color": "#0288d1", "ls": "-",  "marker": "s", "lw": 1.9, "alpha": 0.90, "label": "K=1 Beam"},
        2: {"color": "#f57c00", "ls": "-",  "marker": "^", "lw": 1.9, "alpha": 0.90, "label": "K=2 Beams"},
        3: {"color": "#388e3c", "ls": "-",  "marker": "v", "lw": 1.9, "alpha": 0.90, "label": "K=3 Beams"},
        4: {"color": "#d32f2f", "ls": "-",  "marker": "D", "lw": 2.2, "alpha": 0.95, "label": "K=4 Beams"},
    }

    for r, (title, arch, cond, cond_label, _) in enumerate(WINNING_ARCHITECTURES):
        base_runs = load_runs_for_k(root, arch, "plain", k=4)
        cond_k_runs = {k: load_runs_for_k(root, arch, cond, k=k) for k in K_LEVELS}

        # Row dynamic range search
        row_min = 1.0
        row_max = 0.0
        cell_curves = {}

        for c, lr in enumerate(LEARNING_RATES):
            curves_for_cell = {}
            # K=0
            b_seeds = base_runs.get(lr, {})
            cn2s_b, m_b, s_b, over_b = compute_curve(b_seeds)
            curves_for_cell[0] = (cn2s_b, m_b, s_b, over_b)
            if len(m_b) > 0:
                row_min = min(row_min, float(np.nanmin(m_b - s_b)))
                row_max = max(row_max, float(np.nanmax(m_b + s_b)))

            # K in 1..4
            for k in K_LEVELS:
                c_seeds = cond_k_runs[k].get(lr, {})
                cn2s_k, m_k, s_k, over_k = compute_curve(c_seeds)
                curves_for_cell[k] = (cn2s_k, m_k, s_k, over_k)
                if len(m_k) > 0:
                    row_min = min(row_min, float(np.nanmin(m_k - s_k)))
                    row_max = max(row_max, float(np.nanmax(m_k + s_k)))

            cell_curves[(r, c)] = curves_for_cell

        span = row_max - row_min
        margin = max(0.015, span * 0.08)
        y_low = max(0.0, math.floor((row_min - margin) * 50) / 50)
        y_high = min(1.005, math.ceil((row_max + margin * 0.5) * 50) / 50)
        if y_high - y_low < 0.05:
            y_low = max(0.0, y_low - 0.02)
            y_high = min(1.0, y_high + 0.02)

        for c, lr in enumerate(LEARNING_RATES):
            ax = axes[r, c]
            curves_for_cell = cell_curves[(r, c)]
            cn2s_ref = curves_for_cell[0][0] or (curves_for_cell[4][0] if 4 in curves_for_cell else [])

            # Plot K=0, 1, 2, 3, 4
            for k in [0, 1, 2, 3, 4]:
                cn2s, m, s, overall = curves_for_cell.get(k, ([], np.array([]), np.array([]), 0.0))
                if len(cn2s) > 0:
                    cfg = k_styles[k]
                    ax.plot(
                        cn2s, m,
                        label=f"{cfg['label']} ({overall*100:.1f}%)",
                        color=cfg["color"],
                        linestyle=cfg["ls"],
                        marker=cfg["marker"],
                        markersize=3.8,
                        linewidth=cfg["lw"],
                        alpha=cfg["alpha"],
                    )
                    ax.fill_between(
                        cn2s,
                        np.maximum(0.0, m - s),
                        np.minimum(1.0, m + s),
                        color=cfg["color"],
                        alpha=0.08,
                    )

            # Delta Badge
            b_ov = curves_for_cell[0][3] * 100
            k1_ov = curves_for_cell[1][3] * 100
            k4_ov = curves_for_cell[4][3] * 100
            g1 = k1_ov - b_ov
            g4 = k4_ov - b_ov
            cap1 = (g1 / g4 * 100) if g4 > 0.1 else 100.0

            badge_text = (
                f"Base(K=0): {b_ov:.1f}%\n"
                f"K=1: {k1_ov:.1f}% ({g1:+.2f}%)\n"
                f"K=4: {k4_ov:.1f}% ({g4:+.2f}%)\n"
                f"1-Beam Cap: {cap1:.1f}%"
            )
            badge_bg = "#e8f5e9" if g4 > 0.2 else "#f5f5f5"
            badge_edge = "#4caf50" if g4 > 0.2 else "#bdbdbd"
            badge_fg = "#1b5e20" if g4 > 0.2 else "#424242"

            ax.text(
                0.04, 0.08,
                badge_text,
                transform=ax.transAxes,
                fontsize=8.0,
                verticalalignment="bottom",
                fontweight="medium",
                color=badge_fg,
                bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_bg, edgecolor=badge_edge, alpha=0.92),
            )

            # Style axis
            ax.set_xscale("log")
            ax.set_ylim(y_low, y_high)
            ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0 if span > 0.15 else 1))
            ax.grid(True, which="both", linestyle=":", alpha=0.45)

            if r == 0:
                ax.set_title(f"{LR_LABELS[c]}", fontsize=12, fontweight="bold", pad=10)
            if c == 0:
                ax.set_ylabel(f"{title}\nTest Accuracy", fontsize=10.5, fontweight="semibold")
            if r == n_rows - 1:
                ax.set_xlabel(r"Turbulence Strength $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=10.5)

            ax.legend(loc="lower right" if (r == 0 and c == 0) else "upper right", framealpha=0.90, prop={"size": 7.5})

    plt.suptitle(
        r"Multi-$K$ Pilot Beam Performance Grid: Top-1 Test Accuracy across Physical Turbulence ($C_n^2$)" "\n"
        r"(Comparing $K \in \{0, 1, 2, 3, 4\}$ Pilot Beams across 3 Learning Rates; 5 Random Seeds $\pm 1\sigma$)",
        fontsize=13.0,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.985])

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "pilot_scaling_grid_3columns.pdf"
    png_path = out_dir / "pilot_scaling_grid_3columns.png"
    plt.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated multi-K 3-column grid:\n  - {png_path}\n  - {pdf_path}")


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

    print("1. Rendering pilot beam scaling curves (Accuracy vs. K)...")
    plot_pilot_scaling_curves(root, out_dir)

    print("2. Rendering multi-K 3-column accuracy grid (Accuracy vs. Cn2 for K in {0, 1, 2, 3, 4})...")
    plot_pilot_scaling_grid_3columns(root, out_dir)


if __name__ == "__main__":
    main()
