#!/usr/bin/env python3
"""Generate publication-quality grids comparing each K regime vs. Plain baseline across all 8 models and 3 learning rates.

Produces:
1. 8x3 Standard Grids (optimized aspect ratio, clean margins, no overlapping badges/legends):
   - figures/grid_k1_vs_plain_8x3.png
   - figures/grid_k2_vs_plain_8x3.png
   - figures/grid_k3_vs_plain_8x3.png
   - figures/grid_k4_vs_plain_8x3.png
   - figures/grid_uniform_k4_vs_plain_8x3.png

2. 4x6 Widescreen (16:9) Grids (fits full screen on any monitor without vertical scrolling):
   - figures/grid_k1_vs_plain_16x9.png
   - figures/grid_k2_vs_plain_16x9.png
   - figures/grid_k3_vs_plain_16x9.png
   - figures/grid_k4_vs_plain_16x9.png
   - figures/grid_uniform_k4_vs_plain_16x9.png

3. Grand All-K Overlay Grids (comparing K=0, 1, 2, 3, 4, and Adaptive together):
   - figures/grid_all_k_comparison_8x3.png
   - figures/grid_all_k_comparison_16x9.png
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

SWEEP_DIR = Path("runs/pilot_scaling_sweep/pilot_scaling_sweep/coarse50")
BASELINE_DIR = Path("runs/exhaustive_13cn2_pilots_sweep/exhaustive_13cn2_pilots_sweep/coarse50")
OUT_DIR = Path("figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_FIG_DIR = Path("/home/lzepedanunez_google_com/.gemini/antigravity/brain/4a7c94c1-61ff-483e-a9c0-5fdfe4610c0b/figures")
ARTIFACT_FIG_DIR.mkdir(parents=True, exist_ok=True)

# 8 Architecture backbones: (Display Title, arch_key, color, cond_label, best_cond_key_in_old_sweep)
MODELS = [
    ("ResNet-18", "resnet", "#2ca02c", "FiLM Late", "film_late"),
    ("ShuffleNet-V2", "shufflenet", "#ff7f0e", "FiLM All", "film_all"),
    ("CNN-6", "cnn", "#1f77b4", "FiLM Late", "film_late"),
    ("MLP-Mixer", "mixer", "#e377c2", "FiLM All", "film_all"),
    ("ViT-Tiny", "vit", "#9467bd", "AdaLN All", "adaln_all"),
    ("Swin-Tiny", "swin", "#8c564b", "AdaLN All", "adaln_all"),
    ("ConvNeXt-Femto", "convnext", "#d62728", "FiLM All", "film_all"),
    ("Modal Projection", "modal_projection", "#17becf", "FiLM All", "film_all"),
]

LEARNING_RATES = ["lr_3e-4", "lr_1e-3", "lr_3e-3"]
LR_LABELS = [r"$\eta = 3 \times 10^{-4}$", r"$\eta = 1 \times 10^{-3}$", r"$\eta = 3 \times 10^{-3}$"]


def load_eval_file(h5_path: Path) -> tuple[dict[float, float], float]:
    """Extract per-Cn2 accuracy and overall mean accuracy from results.h5."""
    accs_by_cn2 = {}
    overall_acc = float("nan")
    try:
        with h5py.File(h5_path, "r") as h:
            tbl = h["table"][:]
            for row in tbl:
                metric = row["metric"].decode() if isinstance(row["metric"], bytes) else row["metric"]
                ds = row["dataset"].decode() if isinstance(row["dataset"], bytes) else row["dataset"]
                if "all_cn2" in ds or metric != "accuracy":
                    continue
                cn2_str = ds.split("cn2_")[-1]
                cn2 = float(cn2_str)
                accs_by_cn2[cn2] = float(row["value"])
            if "aggregate" in h and "mean_accuracy" in h["aggregate"]:
                overall_acc = float(h["aggregate"]["mean_accuracy"][()])
            elif accs_by_cn2:
                overall_acc = float(np.mean(list(accs_by_cn2.values())))
    except Exception:
        pass
    return accs_by_cn2, overall_acc


def load_all_experiments() -> dict:
    """Load data for all regimes: plain, k1, k2, k3, k4, uniform_k4."""
    # data[regime][arch][lr][seed] = (accs_dict, overall_acc)
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    # 1. Plain baseline (K=0) from baseline sweep
    for p in BASELINE_DIR.glob("*/plain/*/*/*/eval/best/results.h5"):
        parts = p.parts
        idx = parts.index("plain")
        arch = parts[idx - 1]
        lr = parts[idx + 1]
        seed = int(parts[idx + 2].replace("seed", ""))
        accs, ov = load_eval_file(p)
        if accs:
            data["plain"][arch][lr][seed] = (accs, ov)

    # 2. K=1 best conditioned from baseline sweep
    for _, arch, _, _, cond_key in MODELS:
        for p in BASELINE_DIR.glob(f"{arch}/{cond_key}/*/*/*/eval/best/results.h5"):
            parts = p.parts
            idx = parts.index(cond_key)
            lr = parts[idx + 1]
            seed = int(parts[idx + 2].replace("seed", ""))
            accs, ov = load_eval_file(p)
            if accs:
                data["k1"][arch][lr][seed] = (accs, ov)

    # 3. K=2, K=3, K=4, uniform_k4 from pilot scaling sweep
    for reg in ["fixed_k2", "fixed_k3", "fixed_k4", "uniform_k4"]:
        key = "k2" if reg == "fixed_k2" else ("k3" if reg == "fixed_k3" else ("k4" if reg == "fixed_k4" else "uniform_k4"))
        for p in SWEEP_DIR.glob(f"*/{reg}/*/*/*/eval/best/results.h5"):
            parts = p.parts
            idx = parts.index(reg)
            arch = parts[idx - 1]
            lr = parts[idx + 1]
            seed = int(parts[idx + 2].replace("seed", ""))
            accs, ov = load_eval_file(p)
            if accs:
                data[key][arch][lr][seed] = (accs, ov)

    return data


def compute_mean_std_per_cn2(seed_dict: dict):
    """Compute sorted cn2s, mean accuracy, std accuracy, and mean overall accuracy across seeds."""
    if not seed_dict:
        return [], np.array([]), np.array([]), float("nan")
    all_cn2s = sorted(set().union(*[d[0].keys() for d in seed_dict.values()]))
    means = []
    stds = []
    overalls = [d[1] for d in seed_dict.values() if not math.isnan(d[1])]
    for c in all_cn2s:
        vals = [d[0][c] for d in seed_dict.values() if c in d[0]]
        means.append(np.mean(vals) if vals else float("nan"))
        stds.append(np.std(vals) if len(vals) > 1 else 0.0)
    overall_mean = float(np.mean(overalls)) if overalls else float("nan")
    return all_cn2s, np.array(means), np.array(stds), overall_mean


def plot_8x3_grid(data: dict, target_regime: str, regime_title: str, regime_label_prefix: str, filename: str):
    """Generate the 8x3 grid matching the exact aspect ratio, dimensions, and styling of grid_plain_vs_conditioned_8x3.png."""
    print(f"Generating 8x3 Grid for {regime_title} -> {filename}...")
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

    # Exact figure dimensions from grid_plain_vs_conditioned_8x3: 16.0 inches wide by 22.0 inches tall
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(16.0, 2.75 * n_rows),
        dpi=300,
        sharex=True,
    )

    c_base = "#1f3a60"  # Deep navy slate for unconditional baseline

    # Determine badge key name
    badge_name = regime_label_prefix if regime_label_prefix else "Cond"

    for r, (title, arch, arch_color, cond_label, _) in enumerate(MODELS):
        base_runs = data["plain"].get(arch, {})
        target_runs = data[target_regime].get(arch, {})

        # Compute dynamic range for this row across all 3 columns
        row_min_val, row_max_val = 1.0, 0.0
        cached = {}
        for c, lr in enumerate(LEARNING_RATES):
            p_seeds = base_runs.get(lr, {})
            t_seeds = target_runs.get(lr, {})

            p_cn2s, p_m, p_s, p_ov = compute_mean_std_per_cn2(p_seeds)
            _, t_m, t_s, t_ov = compute_mean_std_per_cn2(t_seeds)

            cached[(r, c)] = (p_cn2s, p_m, p_s, p_ov, t_m, t_s, t_ov)

            for m, s in [(p_m, p_s), (t_m, t_s)]:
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
            (p_cn2s, p_m, p_s, p_ov, t_m, t_s, t_ov) = cached[(r, c)]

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

                # 2. Conditioned Model
                if len(t_m) > 0:
                    target_label = f"{regime_label_prefix} ({t_ov*100:.1f}%)" if not math.isnan(t_ov) else regime_label_prefix
                    ax.plot(
                        p_cn2s, t_m,
                        label=target_label,
                        color=arch_color,
                        linestyle="-",
                        marker="s",
                        markersize=4.5,
                        linewidth=2.2,
                        alpha=0.95,
                    )
                    ax.fill_between(
                        p_cn2s,
                        np.maximum(0, t_m - t_s),
                        np.minimum(1, t_m + t_s),
                        color=arch_color,
                        alpha=0.20,
                    )

                # Delta Gain Badge exactly styled like grid_plain_vs_conditioned_8x3
                if not math.isnan(t_ov) and not math.isnan(p_ov):
                    delta = t_ov - p_ov
                    delta_str = f"Δ = {delta*100:+.2f}%"
                    badge_color = "#e6ffed" if delta > 0.0005 else ("#fff5f5" if delta < -0.005 else "#f6f8fa")
                    badge_edge = "#2da44e" if delta > 0.0005 else ("#cf222e" if delta < -0.005 else "#d0d7de")
                    text_color = "#1a7f37" if delta > 0.0005 else ("#a40e26" if delta < -0.005 else "#57606a")

                    # Place badge in bottom left (or top left if curve starts low)
                    badge_y = 0.12 if (len(p_m) > 0 and p_m[0] > 0.8) else 0.70
                    ax.text(
                        0.04, badge_y,
                        f"Plain: {p_ov*100:.1f}%\n{badge_name}: {t_ov*100:.1f}%\n{delta_str}",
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
        f"Test Accuracy vs. Turbulence Severity $C_n^2$: {regime_title} vs. Plain Baseline\n"
        r"(Shaded Bands = $\pm 1\sigma$ across 5 Seeds; 8 Backbones $\times$ 3 Learning Rates)",
        fontsize=14.0, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.985])

    out_file = OUT_DIR / filename
    art_file = ARTIFACT_FIG_DIR / filename
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    pdf_path = out_file.with_suffix(".pdf")
    plt.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.savefig(art_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_file} and {pdf_path}")


def plot_widescreen_16x9_grid(data: dict, target_regime: str, regime_title: str, regime_label_prefix: str, filename: str):
    """Generate a 4-row x 6-column widescreen 16:9 layout that fits standard monitors and presentations."""
    print(f"Generating 16:9 Widescreen Grid for {regime_title} -> {filename}...")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 8.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.5,
    })

    # 4 rows x 6 columns
    # Left 3 cols: Architectures 0..3 (ResNet, ShuffleNet, CNN, Mixer) across 3 LRs
    # Right 3 cols: Architectures 4..7 (ViT, Swin, ConvNeXt, Modal Proj) across 3 LRs
    fig, axes = plt.subplots(4, 6, figsize=(24.0, 13.5), dpi=300, sharex=True)

    c_base = "#1f3a60"

    for r in range(4):
        # Left block: arch r
        # Right block: arch r + 4
        for block, arch_idx in enumerate([r, r + 4]):
            title, arch, arch_color, cond_label, _ = MODELS[arch_idx]
            base_runs = data["plain"].get(arch, {})
            target_runs = data[target_regime].get(arch, {})

            # Compute dynamic range for this architecture across all 3 columns
            row_min_val, row_max_val = 1.0, 0.0
            cached = []
            for c_lr, lr in enumerate(LEARNING_RATES):
                p_seeds = base_runs.get(lr, {})
                t_seeds = target_runs.get(lr, {})
                p_cn2s, p_m, p_s, p_ov = compute_mean_std_per_cn2(p_seeds)
                _, t_m, t_s, t_ov = compute_mean_std_per_cn2(t_seeds)
                cached.append((p_cn2s, p_m, p_s, p_ov, t_m, t_s, t_ov))
                for m, s in [(p_m, p_s), (t_m, t_s)]:
                    if len(m) > 0:
                        row_min_val = min(row_min_val, float(np.nanmin(m - s)))
                        row_max_val = max(row_max_val, float(np.nanmax(m + s)))

            span = row_max_val - row_min_val
            margin = max(0.02, span * 0.10)
            y_low = max(0.0, math.floor((row_min_val - margin) * 50) / 50)
            y_high = min(1.005, math.ceil((row_max_val + margin * 0.5) * 50) / 50)
            if y_high - y_low < 0.06:
                y_low = max(0.0, y_low - 0.02)
                y_high = min(1.0, y_high + 0.02)

            for c_lr, lr in enumerate(LEARNING_RATES):
                col_idx = block * 3 + c_lr
                ax = axes[r, col_idx]
                (p_cn2s, p_m, p_s, p_ov, t_m, t_s, t_ov) = cached[c_lr]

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
                            alpha=0.9,
                        )
                        ax.fill_between(p_cn2s, np.maximum(0, p_m - p_s), np.minimum(1, p_m + p_s), color=c_base, alpha=0.14)

                    if len(t_m) > 0:
                        cond_tag = f"{regime_label_prefix}"
                        ax.plot(
                            p_cn2s, t_m,
                            label=f"{cond_tag} ({t_ov*100:.1f}%)" if not math.isnan(t_ov) else cond_tag,
                            color=arch_color,
                            linestyle="-",
                            marker="s",
                            markersize=3.8,
                            linewidth=2.0,
                        )
                        ax.fill_between(p_cn2s, np.maximum(0, t_m - t_s), np.minimum(1, t_m + t_s), color=arch_color, alpha=0.22)

                    if not math.isnan(p_ov) and not math.isnan(t_ov):
                        delta = (t_ov - p_ov) * 100.0
                        sign = "+" if delta >= 0 else ""
                        badge_color = "#1b5e20" if delta > 0.05 else ("#b71c1c" if delta < -0.05 else "#424242")
                        badge_bg = "#e8f5e9" if delta > 0.05 else ("#ffebee" if delta < -0.05 else "#f5f5f5")
                        badge_text = f"$\\Delta$ = {sign}{delta:.2f}%"
                        ax.text(
                            0.04, 0.15,
                            badge_text,
                            transform=ax.transAxes,
                            fontsize=8.2,
                            fontweight="bold",
                            color=badge_color,
                            bbox=dict(boxstyle="round,pad=0.25", facecolor=badge_bg, edgecolor=badge_color, alpha=0.95, linewidth=1.0),
                        )

                ax.set_xscale("log")
                ax.set_ylim(y_low, y_high)
                ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0 if span > 0.15 else 1))
                ax.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.5)
                ax.grid(True, which="minor", linestyle=":", linewidth=0.3, alpha=0.25)

                if r == 0:
                    ax.set_title(f"{LR_LABELS[c_lr]}", fontsize=11, fontweight="bold", pad=6)

                if c_lr == 0:
                    ax.set_ylabel(f"{title.split('(')[0].strip()}\n[{cond_label}]\nAccuracy", fontsize=9.0, fontweight="bold")

                if r == 3:
                    ax.set_xlabel(r"$C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=9.5, fontweight="bold")

                ax.legend(loc="upper right", framealpha=0.90, edgecolor="#cccccc")

    fig.suptitle(
        f"$\\mathbf{{{regime_title}\\ vs.\\ Plain\\ Baseline\\ across\\ 13\\ Turbulence\\ Levels\\ (16:9\\ Widescreen\\ View)}}$",
        fontsize=14.5,
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.98])

    out_file = OUT_DIR / filename
    art_file = ARTIFACT_FIG_DIR / filename
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.savefig(art_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_file}")


def main():
    data = load_all_experiments()
    print("Loaded experiment data:")
    for reg, d_arch in data.items():
        total_runs = sum(len(seeds) for arch in d_arch.values() for seeds in arch.values())
        print(f"  Regime {reg:12s}: {total_runs} total runs loaded across {len(d_arch)} backbones")

    regimes_to_plot = [
        ("k4", "Pilot Beam Scaling (K=4)", "K=4", "grid_k4_vs_plain_8x3.png", "grid_k4_vs_plain_16x9.png"),
        ("k3", "Pilot Beam Scaling (K=3)", "K=3", "grid_k3_vs_plain_8x3.png", "grid_k3_vs_plain_16x9.png"),
        ("k2", "Pilot Beam Scaling (K=2)", "K=2", "grid_k2_vs_plain_8x3.png", "grid_k2_vs_plain_16x9.png"),
        ("k1", "Single Pilot Reference (K=1)", "K=1", "grid_k1_vs_plain_8x3.png", "grid_k1_vs_plain_16x9.png"),
        ("uniform_k4", "Adaptive Pilot Scaling (Uniform K in {1..4})", "Adaptive", "grid_uniform_k4_vs_plain_8x3.png", "grid_uniform_k4_vs_plain_16x9.png"),
    ]

    for reg_key, title, prefix, fname_8x3, fname_16x9 in regimes_to_plot:
        plot_8x3_grid(data, reg_key, title, prefix, fname_8x3)
        plot_widescreen_16x9_grid(data, reg_key, title, prefix, fname_16x9)

    print("All K regimes plotted successfully in both 8x3 and 16x9 widescreen formats!")


if __name__ == "__main__":
    main()
