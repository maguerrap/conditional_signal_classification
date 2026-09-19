#!/usr/bin/env python3
"""Generate 8x3 and 16:9 master grids showing the Best Performing K regime for each (Model, LR)

Matches the exact aspect ratio, canvas dimensions (16x22 in, 4768x6516 px),
badge styling, fonts, and layout of grid_plain_vs_conditioned_8x3.png.
"""

from collections import defaultdict
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

from scripts.plot_all_k_grids import (
    MODELS,
    LEARNING_RATES,
    LR_LABELS,
    load_all_experiments,
    compute_mean_std_per_cn2,
)

OUT_DIR = Path("figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_FIG_DIR = Path("/home/lzepedanunez_google_com/.gemini/antigravity/brain/4a7c94c1-61ff-483e-a9c0-5fdfe4610c0b/figures")
ARTIFACT_FIG_DIR.mkdir(parents=True, exist_ok=True)

REGIMES = ["k1", "k2", "k3", "k4", "uniform_k4"]
REGIME_LABELS = {
    "k1": "K=1 Pilot",
    "k2": "K=2 Pilots",
    "k3": "K=3 Pilots",
    "k4": "K=4 Pilots",
    "uniform_k4": "Adaptive K",
}
REGIME_SHORT_TAGS = {
    "k1": "K=1",
    "k2": "K=2",
    "k3": "K=3",
    "k4": "K=4",
    "uniform_k4": "Adaptive",
}


def find_best_k_per_cell(data: dict) -> dict:
    """Find the best performing K regime for each (arch, lr).
    Returns dict[(arch, lr)] = {
        'best_reg': str,
        'best_label': str,
        'best_tag': str,
        'best_ov': float,
        'p_ov': float,
        'delta': float,
        'all_reg_ov': dict,
    }
    """
    best_map = {}
    for title, arch, arch_color, cond_label, _ in MODELS:
        for lr in LEARNING_RATES:
            p_seeds = data["plain"].get(arch, {}).get(lr, {})
            _, _, _, p_ov = compute_mean_std_per_cn2(p_seeds)

            best_reg = None
            best_ov = -1.0
            all_reg_ov = {}

            for reg in REGIMES:
                t_seeds = data[reg].get(arch, {}).get(lr, {})
                _, _, _, t_ov = compute_mean_std_per_cn2(t_seeds)
                all_reg_ov[reg] = t_ov
                if t_ov > best_ov:
                    best_ov = t_ov
                    best_reg = reg

            delta = (best_ov - p_ov) if (not math.isnan(best_ov) and not math.isnan(p_ov)) else float("nan")
            best_map[(arch, lr)] = {
                "best_reg": best_reg,
                "best_label": REGIME_LABELS[best_reg],
                "best_tag": REGIME_SHORT_TAGS[best_reg],
                "best_ov": best_ov,
                "p_ov": p_ov,
                "delta": delta,
                "all_reg_ov": all_reg_ov,
            }
    return best_map


def plot_best_k_8x3_grid(data: dict, best_map: dict):
    """Generate 8x3 grid matching the exact aspect ratio, dimensions, and styling of grid_plain_vs_conditioned_8x3.png."""
    print("Generating 8x3 Master Grid for Best-Performing K Choices...")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.5,
        "figure.titlesize": 14.5,
    })

    n_rows = len(MODELS)
    n_cols = len(LEARNING_RATES)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(16.0, 2.75 * n_rows),
        dpi=300,
        sharex=True,
    )

    c_base = "#1f3a60"  # Deep navy slate for unconditional baseline

    for r, (title, arch, arch_color, cond_label, _) in enumerate(MODELS):
        base_runs = data["plain"].get(arch, {})

        # Dynamic range for this row across all 3 columns
        row_min_val, row_max_val = 1.0, 0.0
        cached = {}

        for c, lr in enumerate(LEARNING_RATES):
            cell_info = best_map[(arch, lr)]
            best_reg = cell_info["best_reg"]

            p_seeds = base_runs.get(lr, {})
            b_seeds = data[best_reg].get(arch, {}).get(lr, {})

            p_cn2s, p_m, p_s, p_ov = compute_mean_std_per_cn2(p_seeds)
            _, b_m, b_s, b_ov = compute_mean_std_per_cn2(b_seeds)

            cached[(r, c)] = (p_cn2s, p_m, p_s, p_ov, b_m, b_s, b_ov, cell_info)

            for m, s in [(p_m, p_s), (b_m, b_s)]:
                if len(m) > 0:
                    row_min_val = min(row_min_val, float(np.nanmin(m - s)))
                    row_max_val = max(row_max_val, float(np.nanmax(m + s)))

        span = row_max_val - row_min_val
        margin = max(0.015, span * 0.08)
        y_low = max(0.0, math.floor((row_min_val - margin) * 50) / 50)
        y_high = min(1.005, math.ceil((row_max_val + margin * 0.5) * 50) / 50)
        if y_high - y_low < 0.05:
            y_low = max(0.0, y_low - 0.02)
            y_high = min(1.0, y_high + 0.02)

        for c, lr in enumerate(LEARNING_RATES):
            ax = axes[r, c]
            (p_cn2s, p_m, p_s, p_ov, b_m, b_s, b_ov, cell_info) = cached[(r, c)]
            best_tag = cell_info["best_tag"]
            best_label = cell_info["best_label"]

            if len(p_cn2s) > 0:
                # 1. Plain Unconditional Baseline
                if len(p_m) > 0:
                    ax.plot(
                        p_cn2s, p_m,
                        label=f"Plain Baseline ({p_ov*100:.1f}%)" if not math.isnan(p_ov) else "Plain Baseline",
                        color=c_base,
                        linestyle="--",
                        marker="o",
                        markersize=4.2,
                        linewidth=1.9,
                        alpha=0.9,
                    )
                    ax.fill_between(
                        p_cn2s,
                        np.maximum(0, p_m - p_s),
                        np.minimum(1, p_m + p_s),
                        color=c_base,
                        alpha=0.13,
                    )

                # 2. Best-Performing Conditioned Model
                if len(b_m) > 0:
                    ax.plot(
                        p_cn2s, b_m,
                        label=f"Best: {best_tag} ({b_ov*100:.1f}%)" if not math.isnan(b_ov) else f"Best: {best_tag}",
                        color=arch_color,
                        linestyle="-",
                        marker="s",
                        markersize=4.5,
                        linewidth=2.2,
                        alpha=0.95,
                    )
                    ax.fill_between(
                        p_cn2s,
                        np.maximum(0, b_m - b_s),
                        np.minimum(1, b_m + b_s),
                        color=arch_color,
                        alpha=0.20,
                    )

                # Delta Gain Badge exactly styled like grid_plain_vs_conditioned_8x3
                if not math.isnan(b_ov) and not math.isnan(p_ov):
                    delta = b_ov - p_ov
                    delta_str = f"Δ = {delta*100:+.2f}%"
                    badge_color = "#e6ffed" if delta > 0.0005 else ("#fff5f5" if delta < -0.005 else "#f6f8fa")
                    badge_edge = "#2da44e" if delta > 0.0005 else ("#cf222e" if delta < -0.005 else "#d0d7de")
                    text_color = "#1a7f37" if delta > 0.0005 else ("#a40e26" if delta < -0.005 else "#57606a")

                    badge_y = 0.12 if (len(p_m) > 0 and p_m[0] > 0.8) else 0.70
                    ax.text(
                        0.04, badge_y,
                        f"Plain: {p_ov*100:.1f}%\nBest ({best_tag}): {b_ov*100:.1f}%\n{delta_str}",
                        transform=ax.transAxes,
                        fontsize=8.5,
                        verticalalignment="bottom",
                        fontweight="bold",
                        color=text_color,
                        bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_color, edgecolor=badge_edge, alpha=0.92),
                    )

            ax.set_xscale("log")
            ax.set_ylim(y_low, y_high)
            ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0 if span > 0.15 else 1))
            ax.grid(True, which="major", linestyle="-", alpha=0.25, color="gray")
            ax.grid(True, which="minor", linestyle=":", alpha=0.12, color="gray")

            # Column headers on top row
            if r == 0:
                ax.set_title(f"{LR_LABELS[c]}", fontsize=12.5, fontweight="bold", pad=10)

            # Row title and y-axis label on leftmost column
            if c == 0:
                ax.set_ylabel(f"{title.split('(')[0].strip()}\nTest Accuracy", fontsize=10.5, fontweight="semibold")

            # Bottom row x-axis label
            if r == n_rows - 1:
                ax.set_xlabel(r"Turbulence Strength $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=11)

            # Legend in top-right of cell
            ax.legend(loc="upper right", framealpha=0.90, prop={"size": 8.0})

    fig.suptitle(
        r"Test Accuracy vs. Turbulence Severity $C_n^2$: Best-Performing Pilot Regime ($K^\star$) vs. Plain Baseline" "\n"
        r"(Optimal $K \in \{1, 2, 3, 4, \mathrm{Adaptive}\}$ Independently Selected per Backbone & Learning Rate; Shaded Bands = $\pm 1\sigma$ across 5 Seeds)",
        fontsize=14.0, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.985])

    out_file = OUT_DIR / "grid_best_k_vs_plain_8x3.png"
    pdf_file = OUT_DIR / "grid_best_k_vs_plain_8x3.pdf"
    art_file = ARTIFACT_FIG_DIR / "grid_best_k_vs_plain_8x3.png"
    art_pdf = ARTIFACT_FIG_DIR / "grid_best_k_vs_plain_8x3.pdf"

    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_file, dpi=300, bbox_inches="tight")
    plt.savefig(art_file, dpi=300, bbox_inches="tight")
    plt.savefig(art_pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_file} and {pdf_file}")


def plot_best_k_16x9_grid(data: dict, best_map: dict):
    """Generate 16:9 widescreen master grid for Best K."""
    print("Generating 16:9 Widescreen Master Grid for Best-Performing K Choices...")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.0,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.5,
        "figure.titlesize": 13.5,
    })

    fig, axes = plt.subplots(
        4, 6,
        figsize=(24.0, 13.5),
        dpi=300,
        sharex=True,
    )

    c_base = "#1f3a60"

    for idx_arch, (title, arch, arch_color, cond_label, _) in enumerate(MODELS):
        base_runs = data["plain"].get(arch, {})
        row_offset = (idx_arch // 2)
        col_offset = (idx_arch % 2) * 3

        row_min_val, row_max_val = 1.0, 0.0
        cached = {}

        for c_lr, lr in enumerate(LEARNING_RATES):
            cell_info = best_map[(arch, lr)]
            best_reg = cell_info["best_reg"]

            p_seeds = base_runs.get(lr, {})
            b_seeds = data[best_reg].get(arch, {}).get(lr, {})

            p_cn2s, p_m, p_s, p_ov = compute_mean_std_per_cn2(p_seeds)
            _, b_m, b_s, b_ov = compute_mean_std_per_cn2(b_seeds)

            cached[c_lr] = (p_cn2s, p_m, p_s, p_ov, b_m, b_s, b_ov, cell_info)

            for m, s in [(p_m, p_s), (b_m, b_s)]:
                if len(m) > 0:
                    row_min_val = min(row_min_val, float(np.nanmin(m - s)))
                    row_max_val = max(row_max_val, float(np.nanmax(m + s)))

        span = row_max_val - row_min_val
        margin = max(0.015, span * 0.08)
        y_low = max(0.0, math.floor((row_min_val - margin) * 50) / 50)
        y_high = min(1.005, math.ceil((row_max_val + margin * 0.5) * 50) / 50)
        if y_high - y_low < 0.05:
            y_low = max(0.0, y_low - 0.02)
            y_high = min(1.0, y_high + 0.02)

        for c_lr, lr in enumerate(LEARNING_RATES):
            ax = axes[row_offset, col_offset + c_lr]
            (p_cn2s, p_m, p_s, p_ov, b_m, b_s, b_ov, cell_info) = cached[c_lr]
            best_tag = cell_info["best_tag"]

            if len(p_cn2s) > 0:
                if len(p_m) > 0:
                    ax.plot(
                        p_cn2s, p_m,
                        label=f"Plain ({p_ov*100:.1f}%)" if not math.isnan(p_ov) else "Plain",
                        color=c_base,
                        linestyle="--",
                        marker="o",
                        markersize=3.5,
                        linewidth=1.6,
                        alpha=0.85,
                    )
                    ax.fill_between(
                        p_cn2s,
                        np.maximum(0, p_m - p_s),
                        np.minimum(1, p_m + p_s),
                        color=c_base,
                        alpha=0.12,
                    )

                if len(b_m) > 0:
                    ax.plot(
                        p_cn2s, b_m,
                        label=f"Best: {best_tag} ({b_ov*100:.1f}%)" if not math.isnan(b_ov) else f"Best: {best_tag}",
                        color=arch_color,
                        linestyle="-",
                        marker="s",
                        markersize=3.8,
                        linewidth=2.0,
                        alpha=0.95,
                    )
                    ax.fill_between(
                        p_cn2s,
                        np.maximum(0, b_m - b_s),
                        np.minimum(1, b_m + b_s),
                        color=arch_color,
                        alpha=0.18,
                    )

                if not math.isnan(b_ov) and not math.isnan(p_ov):
                    delta = b_ov - p_ov
                    delta_str = f"Δ = {delta*100:+.2f}%"
                    badge_color = "#e6ffed" if delta > 0.0005 else ("#fff5f5" if delta < -0.005 else "#f6f8fa")
                    badge_edge = "#2da44e" if delta > 0.0005 else ("#cf222e" if delta < -0.005 else "#d0d7de")
                    text_color = "#1a7f37" if delta > 0.0005 else ("#a40e26" if delta < -0.005 else "#57606a")

                    badge_y = 0.12 if (len(p_m) > 0 and p_m[0] > 0.8) else 0.70
                    ax.text(
                        0.04, badge_y,
                        f"Plain: {p_ov*100:.1f}%\nBest ({best_tag}): {b_ov*100:.1f}%\n{delta_str}",
                        transform=ax.transAxes,
                        fontsize=7.8,
                        verticalalignment="bottom",
                        fontweight="bold",
                        color=text_color,
                        bbox=dict(boxstyle="round,pad=0.28", facecolor=badge_color, edgecolor=badge_edge, alpha=0.92),
                    )

            ax.set_xscale("log")
            ax.set_ylim(y_low, y_high)
            ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0 if span > 0.15 else 1))
            ax.grid(True, which="major", linestyle="-", alpha=0.22, color="gray")
            ax.grid(True, which="minor", linestyle=":", alpha=0.10, color="gray")

            if row_offset == 0:
                ax.set_title(f"{LR_LABELS[c_lr]}", fontsize=10.5, fontweight="bold", pad=8)

            if col_offset + c_lr in [0, 3]:
                ax.set_ylabel(f"{title.split('(')[0].strip()}\nTest Accuracy", fontsize=9.2, fontweight="semibold")

            if row_offset == 3:
                ax.set_xlabel(r"Turbulence Strength $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=9.5)

            ax.legend(loc="upper right", framealpha=0.90, prop={"size": 7.5})

    fig.suptitle(
        r"Test Accuracy vs. Turbulence Severity $C_n^2$: Best-Performing Pilot Regime ($K^\star$) vs. Plain Baseline (16:9 Widescreen)" "\n"
        r"(Optimal $K \in \{1, 2, 3, 4, \mathrm{Adaptive}\}$ Independently Selected per Backbone & Learning Rate; Shaded Bands = $\pm 1\sigma$ across 5 Seeds)",
        fontsize=13.5, fontweight="bold", y=0.992,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.982])

    out_file = OUT_DIR / "grid_best_k_vs_plain_16x9.png"
    pdf_file = OUT_DIR / "grid_best_k_vs_plain_16x9.pdf"
    art_file = ARTIFACT_FIG_DIR / "grid_best_k_vs_plain_16x9.png"
    art_pdf = ARTIFACT_FIG_DIR / "grid_best_k_vs_plain_16x9.pdf"

    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_file, dpi=300, bbox_inches="tight")
    plt.savefig(art_file, dpi=300, bbox_inches="tight")
    plt.savefig(art_pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_file} and {pdf_file}")


def main():
    print("Loading all experiments...")
    data = load_all_experiments()
    print("Finding best K for each (model, lr) combination...")
    best_map = find_best_k_per_cell(data)

    print("\nOptimal K Regime Selection Table:")
    print(f"{'Architecture':20s} | {'LR':8s} | {'Plain Acc':10s} | {'Best Regime':14s} | {'Best Acc':10s} | {'Gain':8s}")
    print("-" * 80)
    for (arch, lr), info in sorted(best_map.items()):
        print(f"{arch:20s} | {lr:8s} | {info['p_ov']*100:8.2f}%  | {info['best_label']:14s} | {info['best_ov']*100:8.2f}%  | {info['delta']*100:+6.2f}%")

    plot_best_k_8x3_grid(data, best_map)
    plot_best_k_16x9_grid(data, best_map)
    print("\nAll Best-K plots successfully generated!")


if __name__ == "__main__":
    main()


def find_best_k_per_model(data: dict) -> dict:
    """Find the single peak optimal K regime for each backbone across all learning rates."""
    best_model_map = {}
    for title, arch, arch_color, cond_label, _ in MODELS:
        best_reg = None
        best_ov = -1.0
        best_lr = None
        for lr in LEARNING_RATES:
            for reg in REGIMES:
                t_seeds = data[reg].get(arch, {}).get(lr, {})
                _, _, _, t_ov = compute_mean_std_per_cn2(t_seeds)
                if t_ov > best_ov:
                    best_ov = t_ov
                    best_reg = reg
                    best_lr = lr
        best_model_map[arch] = {
            "best_reg": best_reg,
            "best_label": REGIME_LABELS[best_reg],
            "best_tag": REGIME_SHORT_TAGS[best_reg],
            "peak_ov": best_ov,
            "peak_lr": best_lr,
        }
    return best_model_map


def plot_best_k_per_model_8x3_grid(data: dict, model_map: dict):
    """Generate 8x3 grid where each model row uses its single globally optimal K regime."""
    print("Generating 8x3 Grid for Architecture-Level Optimal K Choices...")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.5,
        "figure.titlesize": 14.5,
    })

    n_rows = len(MODELS)
    n_cols = len(LEARNING_RATES)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(16.0, 2.75 * n_rows),
        dpi=300,
        sharex=True,
    )

    c_base = "#1f3a60"

    for r, (title, arch, arch_color, cond_label, _) in enumerate(MODELS):
        base_runs = data["plain"].get(arch, {})
        arch_info = model_map[arch]
        best_reg = arch_info["best_reg"]
        best_tag = arch_info["best_tag"]
        best_label = arch_info["best_label"]
        b_runs = data[best_reg].get(arch, {})

        row_min_val, row_max_val = 1.0, 0.0
        cached = {}

        for c, lr in enumerate(LEARNING_RATES):
            p_seeds = base_runs.get(lr, {})
            b_seeds = b_runs.get(lr, {})

            p_cn2s, p_m, p_s, p_ov = compute_mean_std_per_cn2(p_seeds)
            _, b_m, b_s, b_ov = compute_mean_std_per_cn2(b_seeds)

            cached[c] = (p_cn2s, p_m, p_s, p_ov, b_m, b_s, b_ov)

            for m, s in [(p_m, p_s), (b_m, b_s)]:
                if len(m) > 0:
                    row_min_val = min(row_min_val, float(np.nanmin(m - s)))
                    row_max_val = max(row_max_val, float(np.nanmax(m + s)))

        span = row_max_val - row_min_val
        margin = max(0.015, span * 0.08)
        y_low = max(0.0, math.floor((row_min_val - margin) * 50) / 50)
        y_high = min(1.005, math.ceil((row_max_val + margin * 0.5) * 50) / 50)
        if y_high - y_low < 0.05:
            y_low = max(0.0, y_low - 0.02)
            y_high = min(1.0, y_high + 0.02)

        for c, lr in enumerate(LEARNING_RATES):
            ax = axes[r, c]
            (p_cn2s, p_m, p_s, p_ov, b_m, b_s, b_ov) = cached[c]

            if len(p_cn2s) > 0:
                if len(p_m) > 0:
                    ax.plot(
                        p_cn2s, p_m,
                        label=f"Plain Baseline ({p_ov*100:.1f}%)" if not math.isnan(p_ov) else "Plain Baseline",
                        color=c_base,
                        linestyle="--",
                        marker="o",
                        markersize=4.2,
                        linewidth=1.9,
                        alpha=0.9,
                    )
                    ax.fill_between(
                        p_cn2s,
                        np.maximum(0, p_m - p_s),
                        np.minimum(1, p_m + p_s),
                        color=c_base,
                        alpha=0.13,
                    )

                if len(b_m) > 0:
                    ax.plot(
                        p_cn2s, b_m,
                        label=f"{best_tag} ({b_ov*100:.1f}%)" if not math.isnan(b_ov) else best_tag,
                        color=arch_color,
                        linestyle="-",
                        marker="s",
                        markersize=4.5,
                        linewidth=2.2,
                        alpha=0.95,
                    )
                    ax.fill_between(
                        p_cn2s,
                        np.maximum(0, b_m - b_s),
                        np.minimum(1, b_m + b_s),
                        color=arch_color,
                        alpha=0.20,
                    )

                if not math.isnan(b_ov) and not math.isnan(p_ov):
                    delta = b_ov - p_ov
                    delta_str = f"Δ = {delta*100:+.2f}%"
                    badge_color = "#e6ffed" if delta > 0.0005 else ("#fff5f5" if delta < -0.005 else "#f6f8fa")
                    badge_edge = "#2da44e" if delta > 0.0005 else ("#cf222e" if delta < -0.005 else "#d0d7de")
                    text_color = "#1a7f37" if delta > 0.0005 else ("#a40e26" if delta < -0.005 else "#57606a")

                    badge_y = 0.12 if (len(p_m) > 0 and p_m[0] > 0.8) else 0.70
                    ax.text(
                        0.04, badge_y,
                        f"Plain: {p_ov*100:.1f}%\n{best_tag}: {b_ov*100:.1f}%\n{delta_str}",
                        transform=ax.transAxes,
                        fontsize=8.5,
                        verticalalignment="bottom",
                        fontweight="bold",
                        color=text_color,
                        bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_color, edgecolor=badge_edge, alpha=0.92),
                    )

            ax.set_xscale("log")
            ax.set_ylim(y_low, y_high)
            ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0 if span > 0.15 else 1))
            ax.grid(True, which="major", linestyle="-", alpha=0.25, color="gray")
            ax.grid(True, which="minor", linestyle=":", alpha=0.12, color="gray")

            if r == 0:
                ax.set_title(f"{LR_LABELS[c]}", fontsize=12.5, fontweight="bold", pad=10)

            if c == 0:
                ax.set_ylabel(f"{title.split('(')[0].strip()}\n[{best_tag}]\nTest Accuracy", fontsize=10.0, fontweight="semibold")

            if r == n_rows - 1:
                ax.set_xlabel(r"Turbulence Strength $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=11)

            ax.legend(loc="upper right", framealpha=0.90, prop={"size": 8.0})

    fig.suptitle(
        r"Test Accuracy vs. Turbulence Severity $C_n^2$: Architecture-Optimal Pilot Regime ($K^\star$) vs. Plain Baseline" "\n"
        r"(Each Backbone Configured with its Independently Peak-Performing Pilot Regime; Shaded Bands = $\pm 1\sigma$ across 5 Seeds)",
        fontsize=14.0, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.985])

    out_file = OUT_DIR / "grid_best_k_per_model_vs_plain_8x3.png"
    pdf_file = OUT_DIR / "grid_best_k_per_model_vs_plain_8x3.pdf"
    art_file = ARTIFACT_FIG_DIR / "grid_best_k_per_model_vs_plain_8x3.png"
    art_pdf = ARTIFACT_FIG_DIR / "grid_best_k_per_model_vs_plain_8x3.pdf"

    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_file, dpi=300, bbox_inches="tight")
    plt.savefig(art_file, dpi=300, bbox_inches="tight")
    plt.savefig(art_pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_file} and {pdf_file}")
