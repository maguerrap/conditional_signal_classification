#!/usr/bin/env python3
"""Generate publication figures for architectures showing performance gains.

1. `figures/boost_models_gain_only_13cn2.pdf` (and .png):
   Focused multi-row dual-envelope comparison figure with ONLY the architectures
   that demonstrate performance gains from conditioning over the unconditioned baseline,
   with the Oracle removed.

2. `figures/accuracy_gain_grid_3columns_13cn2.pdf` (and .png):
   A 3-column grid showing Accuracy vs. Cn2 for the 3 learning rates:
   - Column 1: LR = 3e-4
   - Column 2: LR = 1e-3
   - Column 3: LR = 3e-3
   Rows represent the winning architectures with conditioning gains.
   Y-axis accuracy ticks are custom rescaled per row to maximize dynamic resolution.
   Oracle is completely excluded from computation and plots.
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


# Architectures showing clear conditioning performance gains:
# (Display Title, arch_key, primary_cond, cond_label, color)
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


def load_runs_by_lr(root: Path, arch: str, cond: str):
    """Load per-Cn2 accuracy curves and overall test split accuracy for all seeds and learning rates.

    Returns:
        Mapping: lr_str -> {seed -> (accs_by_cn2, overall_test_acc)}
    """
    data = defaultdict(dict)
    pattern = str(root / "**" / arch / cond / "**" / "results.h5")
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

            if accs_by_cn2:
                data[lr_str][seed] = (accs_by_cn2, overall_acc)
        except Exception:
            continue

    return data


def compute_mean_std_per_cn2(seed_dict: dict[int, tuple[dict[float, float], float]]) -> tuple[list[float], np.ndarray, np.ndarray, float]:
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


def plot_accuracy_grid_3columns(root: Path, out_dir: Path) -> None:
    """Generate the 3-column Accuracy grid across learning rates."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.titlesize": 13,
    })

    n_rows = len(WINNING_ARCHITECTURES)
    n_cols = len(LEARNING_RATES)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(15.2, 2.75 * n_rows),
        dpi=300,
        sharex=True,
    )

    c_base = "#1f3a60"    # Deep navy for baseline

    for r, (title, arch, cond, cond_label, cond_color) in enumerate(WINNING_ARCHITECTURES):
        base_runs = load_runs_by_lr(root, arch, "plain")
        cond_runs = load_runs_by_lr(root, arch, cond)

        # First pass to determine the row's dynamic range for rescaling y-ticks
        row_min_val = 1.0
        row_max_val = 0.0

        cached_curves = {}
        for c, lr in enumerate(LEARNING_RATES):
            p_seeds = base_runs.get(lr, {})
            c_seeds = cond_runs.get(lr, {})

            cn2s, p_m, p_s, p_overall = compute_mean_std_per_cn2(p_seeds)
            _, c_m, c_s, c_overall = compute_mean_std_per_cn2(c_seeds)

            cached_curves[(r, c)] = (cn2s, p_m, p_s, p_overall, c_m, c_s, c_overall)

            if len(p_m) > 0:
                row_min_val = min(row_min_val, float(np.nanmin(p_m - p_s)))
                row_max_val = max(row_max_val, float(np.nanmax(p_m + p_s)))
            if len(c_m) > 0:
                row_min_val = min(row_min_val, float(np.nanmin(c_m - c_s)))
                row_max_val = max(row_max_val, float(np.nanmax(c_m + c_s)))

        # Rescale row limits specifically for this architecture row
        span = row_max_val - row_min_val
        margin = max(0.015, span * 0.08)
        y_low = max(0.0, math.floor((row_min_val - margin) * 50) / 50)
        y_high = min(1.005, math.ceil((row_max_val + margin * 0.5) * 50) / 50)
        if y_high - y_low < 0.05:
            y_low = max(0.0, y_low - 0.02)
            y_high = min(1.0, y_high + 0.02)

        for c, lr in enumerate(LEARNING_RATES):
            ax = axes[r, c]
            cn2s, p_m, p_s, p_overall, c_m, c_s, c_overall = cached_curves[(r, c)]

            if len(cn2s) > 0:
                # 1. Baseline curve
                ax.plot(
                    cn2s, p_m,
                    label=f"Baseline Plain ({p_overall*100:.1f}%)",
                    color=c_base,
                    linestyle="--",
                    marker="o",
                    markersize=4.0,
                    linewidth=1.8,
                    alpha=0.9,
                )
                ax.fill_between(
                    cn2s,
                    np.maximum(0.0, p_m - p_s),
                    np.minimum(1.0, p_m + p_s),
                    color=c_base,
                    alpha=0.12,
                )

                # 2. Conditioned curve
                ax.plot(
                    cn2s, c_m,
                    label=f"{cond_label} ({c_overall*100:.1f}%)",
                    color=cond_color,
                    linestyle="-",
                    marker="s",
                    markersize=4.0,
                    linewidth=2.0,
                    alpha=0.95,
                )
                ax.fill_between(
                    cn2s,
                    np.maximum(0.0, c_m - c_s),
                    np.minimum(1.0, c_m + c_s),
                    color=cond_color,
                    alpha=0.18,
                )

                # Annotate Delta Gain badge
                delta = c_overall - p_overall
                delta_str = f"Δ = {delta*100:+.2f}%"
                badge_color = "#e6ffed" if delta > 0.0005 else "#f6f8fa"
                badge_edge = "#2da44e" if delta > 0.0005 else "#d0d7de"
                text_color = "#1a7f37" if delta > 0.0005 else "#57606a"

                ax.text(
                    0.04, 0.12,
                    f"Baseline: {p_overall*100:.1f}%\n{cond_label}: {c_overall*100:.1f}%\n{delta_str}",
                    transform=ax.transAxes,
                    fontsize=8.5,
                    verticalalignment="bottom",
                    fontweight="bold",
                    color=text_color,
                    bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_color, edgecolor=badge_edge, alpha=0.92),
                )

            # Format row-specific rescaled axis
            ax.set_xscale("log")
            ax.set_ylim(y_low, y_high)
            ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0 if span > 0.15 else 1))
            ax.grid(True, which="both", linestyle=":", alpha=0.45)

            # Column header titles on top row
            if r == 0:
                ax.set_title(f"{LR_LABELS[c]}", fontsize=12, fontweight="bold", pad=10)

            # Row title and y-axis label on leftmost column
            if c == 0:
                ax.set_ylabel(f"{title}\nTest Accuracy", fontsize=10.5, fontweight="semibold")

            # X-axis label on bottom row
            if r == n_rows - 1:
                ax.set_xlabel(r"Turbulence Strength $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=10.5)

            # Legend in top-right of cell
            ax.legend(loc="lower right" if (r == 0 and c == 0) else "upper right", framealpha=0.88, prop={"size": 8.0})

    plt.suptitle(
        r"Conditioning Performance Grid: Test Accuracy across Learning Rates" "\n"
        r"(Comparing Unconditional Baseline vs. Channel-Conditioned Models; Oracle Excluded)",
        fontsize=13.0,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.985])

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "accuracy_gain_grid_3columns_13cn2.pdf"
    png_path = out_dir / "accuracy_gain_grid_3columns_13cn2.png"

    plt.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated 3-column accuracy grid:\n  - {png_path}\n  - {pdf_path}")


def plot_gain_only_multirow(root: Path, out_dir: Path) -> None:
    """Generate the focused multi-row comparison figure for winning architectures."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10.5,
        "axes.labelsize": 11.5,
        "axes.titlesize": 11.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9,
    })

    n_rows = len(WINNING_ARCHITECTURES)
    fig, axes = plt.subplots(n_rows, 2, figsize=(14.5, 2.9 * n_rows), dpi=300, sharex=True)

    c_uncond = "#1f3a60"

    for i, (title, arch, cond, cond_label, cond_color) in enumerate(WINNING_ARCHITECTURES):
        ax_acc = axes[i, 0]
        ax_delta = axes[i, 1]

        p_runs = load_runs_by_lr(root, arch, "plain")
        c_runs = load_runs_by_lr(root, arch, cond)

        # Select best LR based on actual overall test split accuracy (dual envelope)
        p_best_lr, p_best_seeds = "", {}
        p_best_acc = -1.0
        for lr, seeds in p_runs.items():
            _, _, _, overall = compute_mean_std_per_cn2(seeds)
            if overall > p_best_acc:
                p_best_acc = overall
                p_best_lr = lr
                p_best_seeds = seeds

        c_best_lr, c_best_seeds = "", {}
        c_best_acc = -1.0
        for lr, seeds in c_runs.items():
            _, _, _, overall = compute_mean_std_per_cn2(seeds)
            if overall > c_best_acc:
                c_best_acc = overall
                c_best_lr = lr
                c_best_seeds = seeds

        cn2s, p_m, p_s, p_overall = compute_mean_std_per_cn2(p_best_seeds)
        _, c_m, c_s, c_overall = compute_mean_std_per_cn2(c_best_seeds)

        if len(cn2s) > 0:
            # 1. Left Plot: Absolute Accuracy
            ax_acc.plot(
                cn2s, p_m,
                label=f"Baseline Plain (η*={p_best_lr}, {p_overall*100:.1f}%)",
                color=c_uncond, linestyle="--", marker="o", markersize=4.5, linewidth=2.0, alpha=0.9,
            )
            ax_acc.fill_between(cn2s, np.maximum(0, p_m - p_s), np.minimum(1.0, p_m + p_s), color=c_uncond, alpha=0.12)

            ax_acc.plot(
                cn2s, c_m,
                label=f"{cond_label} (η*={c_best_lr}, {c_overall*100:.1f}%)",
                color=cond_color, linestyle="-", marker="s", markersize=4.5, linewidth=2.2, alpha=0.95,
            )
            ax_acc.fill_between(cn2s, np.maximum(0, c_m - c_s), np.minimum(1.0, c_m + c_s), color=cond_color, alpha=0.18)

            ax_acc.set_title(f"{title}: Absolute Accuracy (Optimal Dual Envelope)", fontsize=11, fontweight="semibold")
            ax_acc.set_ylabel("Test Accuracy", fontsize=10)
            ax_acc.set_xscale("log")
            ax_acc.grid(True, which="both", linestyle=":", alpha=0.45)
            ax_acc.legend(loc="lower right" if i == 0 else "upper right", framealpha=0.88)

            # Rescale left plot ticks
            y_min = max(0.0, float(np.nanmin([np.nanmin(p_m - p_s), np.nanmin(c_m - c_s)])) - 0.02)
            y_max = min(1.005, float(np.nanmax([np.nanmax(p_m + p_s), np.nanmax(c_m + c_s)])) + 0.015)
            ax_acc.set_ylim(y_min, y_max)
            ax_acc.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0 if (y_max - y_min) > 0.15 else 1))

            # 2. Right Plot: Accuracy Gain (Delta)
            delta_curve = c_m - p_m
            ax_delta.plot(
                cn2s, delta_curve,
                label=f"Gain Δ ({cond_label} - Plain)",
                color=cond_color, linestyle="-", marker="^", markersize=4.5, linewidth=2.0, alpha=0.95,
            )
            ax_delta.axhline(0, color="gray", linestyle=":", linewidth=1.2, alpha=0.8)

            envelope_delta = c_overall - p_overall
            ax_delta.text(
                0.04, 0.85,
                f"Headline Gain: {envelope_delta*100:+.2f}%\n({c_overall*100:.2f}% vs. {p_overall*100:.2f}%)",
                transform=ax_delta.transAxes,
                fontsize=9, fontweight="bold", color="#1a7f37" if envelope_delta > 0 else "#24292f",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#e6ffed" if envelope_delta > 0 else "#f6f8fa", edgecolor="#2da44e" if envelope_delta > 0 else "#d0d7de", alpha=0.9),
            )

            ax_delta.set_title(f"{title}: Conditioning Gain (Δ)", fontsize=11, fontweight="semibold")
            ax_delta.set_ylabel("Gain Δ (Percentage Points)", fontsize=10)
            ax_delta.set_xscale("log")
            ax_delta.grid(True, which="both", linestyle=":", alpha=0.45)
            ax_delta.legend(loc="upper right", framealpha=0.88)

            d_min = min(0.0, float(np.nanmin(delta_curve)) - 0.005)
            d_max = max(0.01, float(np.nanmax(delta_curve)) + 0.008)
            ax_delta.set_ylim(d_min, d_max)
            ax_delta.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=1))

        if i == n_rows - 1:
            ax_acc.set_xlabel(r"Turbulence Strength $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=10.5)
            ax_delta.set_xlabel(r"Turbulence Strength $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=10.5)

    plt.suptitle(
        r"Dual Envelope Performance of Winning Conditioned Architectures across 13 Turbulence Levels" "\n"
        r"(Comparing Optimal Baseline vs. Optimal Conditioned Envelope; Oracle Bound Excluded)",
        fontsize=13.0,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.985])

    pdf_path = out_dir / "boost_models_gain_only_13cn2.pdf"
    png_path = out_dir / "boost_models_gain_only_13cn2.png"

    plt.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated focused gain-only comparison:\n  - {png_path}\n  - {pdf_path}")


def compute_paired_delta_per_cn2(p_seeds: dict, c_seeds: dict):
    """Compute paired seed difference curve across Cn2 and overall test split difference."""
    common_seeds = sorted(set(p_seeds.keys()) & set(c_seeds.keys()))
    if not common_seeds:
        return [], np.array([]), np.array([]), 0.0, 0.0, 0.0, 0.0
    all_cn2s = sorted(set().union(*[p_seeds[s][0].keys() for s in common_seeds]))
    mean_deltas = []
    std_deltas = []
    for c in all_cn2s:
        seed_deltas = [c_seeds[s][0][c] - p_seeds[s][0][c] for s in common_seeds if c in c_seeds[s][0] and c in p_seeds[s][0]]
        mean_deltas.append(np.mean(seed_deltas) if seed_deltas else 0.0)
        std_deltas.append(np.std(seed_deltas) if len(seed_deltas) > 1 else 0.0)

    overall_deltas = [c_seeds[s][1] - p_seeds[s][1] for s in common_seeds]
    p_overalls = [p_seeds[s][1] for s in common_seeds]
    c_overalls = [c_seeds[s][1] for s in common_seeds]
    return (
        all_cn2s,
        np.array(mean_deltas),
        np.array(std_deltas),
        float(np.mean(overall_deltas)),
        float(np.std(overall_deltas)),
        float(np.mean(p_overalls)),
        float(np.mean(c_overalls)),
    )


def plot_difference_grid_3columns(root: Path, out_dir: Path) -> None:
    """Generate the 3-column Difference / Gain (Δ) grid across learning rates."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.titlesize": 13,
    })

    n_rows = len(WINNING_ARCHITECTURES)
    n_cols = len(LEARNING_RATES)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(15.2, 2.75 * n_rows),
        dpi=300,
        sharex=True,
    )

    for r, (title, arch, cond, cond_label, cond_color) in enumerate(WINNING_ARCHITECTURES):
        base_runs = load_runs_by_lr(root, arch, "plain")
        cond_runs = load_runs_by_lr(root, arch, cond)

        # First pass to determine row's dynamic range for rescaling y-ticks
        row_min_val = 0.0
        row_max_val = 0.0

        cached_curves = {}
        for c, lr in enumerate(LEARNING_RATES):
            p_seeds = base_runs.get(lr, {})
            c_seeds = cond_runs.get(lr, {})

            cn2s, m_d, s_d, o_m, o_s, p_m, c_m = compute_paired_delta_per_cn2(p_seeds, c_seeds)
            cached_curves[(r, c)] = (cn2s, m_d, s_d, o_m, o_s, p_m, c_m)

            if len(m_d) > 0:
                row_min_val = min(row_min_val, float(np.nanmin(m_d - s_d)))
                row_max_val = max(row_max_val, float(np.nanmax(m_d + s_d)))

        # Ensure zero is prominently visible and margins are comfortable
        span = max(0.01, row_max_val - row_min_val)
        margin = max(0.005, span * 0.12)
        y_low = min(0.0, row_min_val - margin)
        y_high = max(0.005, row_max_val + margin)

        # Nice rounding for ticks
        if span > 0.10:
            step = 0.05
        elif span > 0.04:
            step = 0.02
        elif span > 0.02:
            step = 0.01
        else:
            step = 0.005

        y_low = math.floor(y_low / step) * step
        y_high = math.ceil(y_high / step) * step

        for c, lr in enumerate(LEARNING_RATES):
            ax = axes[r, c]
            cn2s, m_d, s_d, o_m, o_s, p_m, c_m = cached_curves[(r, c)]

            if len(cn2s) > 0:
                # 1. Zero reference baseline
                ax.axhline(0, color="#57606a", linestyle="--", linewidth=1.3, alpha=0.85, zorder=2)

                # 2. Shaded fill above / below zero
                ax.fill_between(
                    cn2s, 0, np.maximum(0, m_d),
                    color="#2da44e", alpha=0.18, zorder=1, label="Gain (>0)" if (r == 0 and c == 0) else None
                )
                if np.any(m_d < 0):
                    ax.fill_between(
                        cn2s, 0, np.minimum(0, m_d),
                        color="#cf222e", alpha=0.14, zorder=1, label="Loss (<0)" if (r == 0 and c == 0) else None
                    )

                # 3. Seed error band (paired difference ± 1 std)
                ax.fill_between(
                    cn2s,
                    m_d - s_d,
                    m_d + s_d,
                    color=cond_color,
                    alpha=0.22,
                    zorder=3,
                )

                # 4. Difference curve
                ax.plot(
                    cn2s, m_d,
                    label=f"Δ {cond_label}",
                    color=cond_color,
                    linestyle="-",
                    marker="^",
                    markersize=4.2,
                    linewidth=2.0,
                    alpha=0.95,
                    zorder=4,
                )

                # Annotate Delta Gain badge
                delta_str = f"Δ = {o_m*100:+.2f}% ± {o_s*100:.2f}%"
                badge_color = "#e6ffed" if o_m > 0.0005 else ("#ffebe9" if o_m < -0.0005 else "#f6f8fa")
                badge_edge = "#2da44e" if o_m > 0.0005 else ("#cf222e" if o_m < -0.0005 else "#d0d7de")
                text_color = "#1a7f37" if o_m > 0.0005 else ("#cf222e" if o_m < -0.0005 else "#57606a")

                ax.text(
                    0.04, 0.84 if o_m >= 0 else 0.16,
                    f"Overall {delta_str}\n(Base: {p_m*100:.1f}% → Cond: {c_m*100:.1f}%)",
                    transform=ax.transAxes,
                    fontsize=8.5,
                    verticalalignment="center",
                    fontweight="bold",
                    color=text_color,
                    bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_color, edgecolor=badge_edge, alpha=0.92),
                    zorder=5,
                )

            # Format row-specific rescaled axis
            ax.set_xscale("log")
            ax.set_ylim(y_low, y_high)
            ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0 if span > 0.15 else 1))
            ax.grid(True, which="both", linestyle=":", alpha=0.45)

            # Column header titles on top row
            if r == 0:
                ax.set_title(f"{LR_LABELS[c]}", fontsize=12, fontweight="bold", pad=10)

            # Row title and y-axis label on leftmost column
            if c == 0:
                ax.set_ylabel(f"{title}\nGain Δ (% points)", fontsize=10.5, fontweight="semibold")

            # X-axis label on bottom row
            if r == n_rows - 1:
                ax.set_xlabel(r"Turbulence Strength $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=10.5)

            # Legend in corner
            ax.legend(loc="lower left" if (r == 0 and c == 0) else "upper right", framealpha=0.88, prop={"size": 8.0})

    plt.suptitle(
        r"Conditioning Performance Grid: Accuracy Difference ($\Delta = \mathrm{Conditioned} - \mathrm{Baseline}$) across Learning Rates" "\n"
        r"(Paired Seed Differences $\pm 1\sigma$ vs. $C_n^2$; Zero Baseline Indicated; Oracle Excluded)",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.985])

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "difference_gain_grid_3columns_13cn2.pdf"
    png_path = out_dir / "difference_gain_grid_3columns_13cn2.png"

    plt.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Generated 3-column difference grid:\n  - {png_path}\n  - {pdf_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs/exhaustive_13cn2_lrsweep", help="Root directory of sweep runs")
    parser.add_argument("--out-dir", default="figures", help="Directory to save figures")
    args = parser.parse_args()

    root = Path(args.runs)
    out_dir = Path(args.out_dir)

    print("Rendering 3-column learning rate accuracy grid (rescaled y-ticks per row, oracle excluded)...")
    plot_accuracy_grid_3columns(root, out_dir)

    print("Rendering 3-column learning rate DIFFERENCE grid (Δ = Cond - Base, rescaled y-ticks per row, oracle excluded)...")
    plot_difference_grid_3columns(root, out_dir)

    print("Rendering focused gain-only multi-row comparison (oracle excluded)...")
    plot_gain_only_multirow(root, out_dir)

    print("All figures successfully created.")


if __name__ == "__main__":
    main()
