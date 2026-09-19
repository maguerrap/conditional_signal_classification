#!/usr/bin/env python3
"""Generate clean 8x3 publication grid comparing ONLY Conditioned vs Plain baseline across 13 Cn2 levels.

Grid layout:
- Rows: 8 model architectures (ResNet-18, ShuffleNet-V2, CNN-6, MLP-Mixer, ViT-Tiny, Swin-Tiny, ConvNeXt-Femto, Modal Projection)
- Columns: 3 learning rates (3e-4, 1e-3, 3e-3)
- Subplots: Exactly TWO curves per panel:
    1. Plain Unconditional Baseline (plain, K=0)
    2. Conditioned Model (with pilot conditioning)
- Error bands: Shaded +/- 1 std deviation across the 5 independent seeds
- Adaptive Y-axis scaling per architecture row to maximize dynamic vertical resolution
- Quantitative delta badges in each panel (Plain %, Conditioned %, Delta %)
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

ROOT_DIR = Path("runs/exhaustive_13cn2_pilots_sweep")
OUT_DIR = Path("figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_FIG_DIR = Path("/home/lzepedanunez_google_com/.gemini/antigravity/brain/4a7c94c1-61ff-483e-a9c0-5fdfe4610c0b/figures")
ARTIFACT_FIG_DIR.mkdir(parents=True, exist_ok=True)

# 8 Architecture backbones: (Display Title, arch_key, primary_cond, cond_label, arch_color, best_cond, best_label)
MODELS = [
    ("ResNet-18 (Residual ConvNet)", "resnet", "film_late", "FiLM Late", "#2ca02c", "film_late", "FiLM Late"),
    ("ShuffleNet-V2 (Efficient ConvNet)", "shufflenet", "film_late", "FiLM Late", "#ff7f0e", "film_all", "FiLM All"),
    ("CNN-6 (Standard ConvNet)", "cnn", "film_late", "FiLM Late", "#1f77b4", "film_late", "FiLM Late"),
    ("MLP-Mixer (All-MLP Architecture)", "mixer", "film_late", "FiLM Late", "#e377c2", "film_late", "FiLM Late"),
    ("Vision Transformer (ViT-Tiny)", "vit", "adaln_late", "AdaLN Late", "#9467bd", "adaln_all", "AdaLN All"),
    ("Hierarchical Transformer (Swin-Tiny)", "swin", "adaln_late", "AdaLN Late", "#8c564b", "adaln_all", "AdaLN All"),
    ("ConvNeXt-Femto (Depthwise ConvNet)", "convnext", "film_late", "FiLM Late", "#d62728", "film_all", "FiLM All"),
    ("Modal Projection (Physics-Informed)", "modal_projection", "film_late", "FiLM Late", "#17becf", "film_all", "FiLM All"),
]

LEARNING_RATES = ["lr_3e-4", "lr_1e-3", "lr_3e-3"]
LR_LABELS = [r"$\eta = 3 \times 10^{-4}$", r"$\eta = 1 \times 10^{-3}$", r"$\eta = 3 \times 10^{-3}$"]


def load_dataset() -> dict:
    """Load all runs from ROOT_DIR into structured dictionary.
    Structure: data[arch][arm][lr][seed] = (accs_dict, overall_acc)
    """
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    
    for p in ROOT_DIR.rglob("eval/best/results.h5"):
        run_dir = p.parents[2]
        cfg_file = run_dir / "config.json"
        if not cfg_file.is_file():
            continue
        try:
            with open(cfg_file) as f:
                cfg = json.load(f)
            parts = cfg["name"].split("/")
            bb, arm, lr, seed = parts[2], parts[3], parts[4], int(parts[5].replace("seed", ""))
        except Exception:
            continue
            
        accs_by_cn2 = {}
        overall_acc = float("nan")
        
        try:
            with h5py.File(p, "r") as h:
                if "scalars/study500/test/all_cn2/accuracy" in h:
                    overall_acc = float(h["scalars/study500/test/all_cn2/accuracy"][()])
                elif "aggregate" in h and "mean_accuracy" in h["aggregate"]:
                    overall_acc = float(h["aggregate"]["mean_accuracy"][()])
                    
                tbl = h["table"][:]
                for row in tbl:
                    metric = row["metric"].decode() if isinstance(row["metric"], bytes) else row["metric"]
                    ds = row["dataset"].decode() if isinstance(row["dataset"], bytes) else row["dataset"]
                    if "all_cn2" in ds:
                        continue
                    cn2 = float(row["cn2"])
                    val = float(row["value"])
                    if metric == "accuracy":
                        accs_by_cn2[cn2] = val
                        
            if accs_by_cn2:
                data[bb][arm][lr][seed] = (accs_by_cn2, overall_acc)
        except Exception:
            continue
            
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


def plot_grid(data: dict, use_best_cond: bool = False, filename_suffix: str = ""):
    """Generate the 8x3 grid comparing only Conditioned vs Plain."""
    mode_desc = "Best Performing Arm" if use_best_cond else "Late Injection (Ours)"
    print(f"Generating 8x3 Grid: Plain vs Conditioned [{mode_desc}]...")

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

    for r, (title, arch, prim_cond, prim_label, arch_color, best_cond, best_label) in enumerate(MODELS):
        cond_key = best_cond if use_best_cond else prim_cond
        cond_label = best_label if use_best_cond else prim_label

        base_runs = data[arch].get("plain", {})
        cond_runs = data[arch].get(cond_key, {})

        # Compute dynamic range for this row across all 3 columns
        row_min_val = 1.0
        row_max_val = 0.0

        cached = {}
        for c, lr in enumerate(LEARNING_RATES):
            p_seeds = base_runs.get(lr, {})
            c_seeds = cond_runs.get(lr, {})

            p_cn2s, p_m, p_s, p_ov = compute_mean_std_per_cn2(p_seeds)
            _, c_m, c_s, c_ov = compute_mean_std_per_cn2(c_seeds)

            cached[(r, c)] = (p_cn2s, p_m, p_s, p_ov, c_m, c_s, c_ov)

            for m, s in [(p_m, p_s), (c_m, c_s)]:
                if len(m) > 0:
                    valid_min = m - s
                    valid_max = m + s
                    row_min_val = min(row_min_val, float(np.nanmin(valid_min)))
                    row_max_val = max(row_max_val, float(np.nanmax(valid_max)))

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
            (p_cn2s, p_m, p_s, p_ov, c_m, c_s, c_ov) = cached[(r, c)]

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
                if len(c_m) > 0:
                    ax.plot(
                        p_cn2s, c_m,
                        label=f"{cond_label} ({c_ov*100:.1f}%)" if not math.isnan(c_ov) else cond_label,
                        color=arch_color,
                        linestyle="-",
                        marker="s",
                        markersize=4.5,
                        linewidth=2.2,
                        alpha=0.95,
                    )
                    ax.fill_between(
                        p_cn2s,
                        np.maximum(0, c_m - c_s),
                        np.minimum(1, c_m + c_s),
                        color=arch_color,
                        alpha=0.20,
                    )

                # Delta Gain Badge
                if not math.isnan(c_ov) and not math.isnan(p_ov):
                    delta = c_ov - p_ov
                    delta_str = f"Δ = {delta*100:+.2f}%"
                    badge_color = "#e6ffed" if delta > 0.0005 else ("#fff5f5" if delta < -0.005 else "#f6f8fa")
                    badge_edge = "#2da44e" if delta > 0.0005 else ("#cf222e" if delta < -0.005 else "#d0d7de")
                    text_color = "#1a7f37" if delta > 0.0005 else ("#a40e26" if delta < -0.005 else "#57606a")

                    # Place badge in bottom left (or top left if curve starts low)
                    badge_y = 0.12 if (len(p_m) > 0 and p_m[0] > 0.8) else 0.70
                    ax.text(
                        0.04, badge_y,
                        f"Plain: {p_ov*100:.1f}%\nCond: {c_ov*100:.1f}%\n{delta_str}",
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

    title_subtitle = (
        r"Comparison of Pilot-Conditioned Models (" f"{cond_label}" r") vs. Plain Baselines Across 13 Physical $C_n^2$ Levels"
        if not use_best_cond else
        r"Comparison of Best-Performing Pilot-Conditioned Models vs. Plain Baselines Across 13 Physical $C_n^2$ Levels"
    )
    fig.suptitle(
        r"Test Accuracy vs. Turbulence Severity $C_n^2$: Conditioned vs. Plain Baseline" "\n"
        f"({title_subtitle}; Shaded Bands = " r"$\pm 1\sigma$ across 5 Seeds)",
        fontsize=14.0, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.985])

    base_name = f"grid_plain_vs_conditioned_{filename_suffix}" if filename_suffix else "grid_plain_vs_conditioned_8x3"
    png_path = OUT_DIR / f"{base_name}.png"
    pdf_path = OUT_DIR / f"{base_name}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(ARTIFACT_FIG_DIR / f"{base_name}.png", dpi=300, bbox_inches="tight")
    print(f"  Saved figure: {png_path}")
    print(f"  Saved figure: {pdf_path}")
    print(f"  Saved artifact: {ARTIFACT_FIG_DIR / f'{base_name}.png'}")
    plt.close(fig)


def plot_per_model_rows(data: dict):
    """Generate high-resolution 1x3 row figures for each individual architecture."""
    print("Generating individual 1x3 row figures for each architecture...")
    c_base = "#1f3a60"

    for title, arch, prim_cond, prim_label, arch_color, _, _ in MODELS:
        fig, axes = plt.subplots(1, 3, figsize=(16.0, 3.8), dpi=300, sharey=True)

        base_runs = data[arch].get("plain", {})
        cond_runs = data[arch].get(prim_cond, {})

        # Compute dynamic range for this architecture
        row_min_val, row_max_val = 1.0, 0.0
        cached = {}
        for c, lr in enumerate(LEARNING_RATES):
            p_seeds = base_runs.get(lr, {})
            c_seeds = cond_runs.get(lr, {})
            p_cn2s, p_m, p_s, p_ov = compute_mean_std_per_cn2(p_seeds)
            _, c_m, c_s, c_ov = compute_mean_std_per_cn2(c_seeds)
            cached[c] = (p_cn2s, p_m, p_s, p_ov, c_m, c_s, c_ov)
            for m, s in [(p_m, p_s), (c_m, c_s)]:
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
            ax = axes[c]
            p_cn2s, p_m, p_s, p_ov, c_m, c_s, c_ov = cached[c]

            if len(p_cn2s) > 0:
                if len(p_m) > 0:
                    ax.plot(
                        p_cn2s, p_m, label=f"Plain Baseline ({p_ov*100:.1f}%)",
                        color=c_base, linestyle="--", marker="o", markersize=5.0, linewidth=2.0, alpha=0.9,
                    )
                    ax.fill_between(p_cn2s, np.maximum(0, p_m - p_s), np.minimum(1, p_m + p_s), color=c_base, alpha=0.13)

                if len(c_m) > 0:
                    ax.plot(
                        p_cn2s, c_m, label=f"{prim_label} ({c_ov*100:.1f}%)",
                        color=arch_color, linestyle="-", marker="s", markersize=5.2, linewidth=2.4, alpha=0.95,
                    )
                    ax.fill_between(p_cn2s, np.maximum(0, c_m - c_s), np.minimum(1, c_m + c_s), color=arch_color, alpha=0.20)

                delta = c_ov - p_ov
                delta_str = f"Δ = {delta*100:+.2f}%"
                badge_color = "#e6ffed" if delta > 0.0005 else ("#fff5f5" if delta < -0.005 else "#f6f8fa")
                badge_edge = "#2da44e" if delta > 0.0005 else ("#cf222e" if delta < -0.005 else "#d0d7de")
                text_color = "#1a7f37" if delta > 0.0005 else ("#a40e26" if delta < -0.005 else "#57606a")

                badge_y = 0.12 if (len(p_m) > 0 and p_m[0] > 0.8) else 0.70
                ax.text(
                    0.04, badge_y, f"Plain: {p_ov*100:.1f}%\nCond: {c_ov*100:.1f}%\n{delta_str}",
                    transform=ax.transAxes, fontsize=9.0, verticalalignment="bottom",
                    fontweight="bold", color=text_color,
                    bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_color, edgecolor=badge_edge, alpha=0.92),
                )

            ax.set_xscale("log")
            ax.set_ylim(y_low, y_high)
            ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0 if span > 0.15 else 1))
            ax.grid(True, which="major", linestyle="-", alpha=0.25, color="gray")
            ax.grid(True, which="minor", linestyle=":", alpha=0.12, color="gray")
            ax.set_title(f"{LR_LABELS[c]}", fontsize=12, fontweight="bold", pad=8)
            ax.set_xlabel(r"Turbulence Strength $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=11)
            if c == 0:
                ax.set_ylabel(f"{title.split('(')[0].strip()}\nTest Accuracy", fontsize=11, fontweight="semibold")
            ax.legend(loc="upper right", framealpha=0.90, prop={"size": 9.0})

        fig.suptitle(f"{title}: Conditioned ({prim_label}) vs. Plain Baseline Across Learning Rates", fontsize=13.5, fontweight="bold", y=1.02)
        plt.tight_layout()
        row_png = OUT_DIR / f"row_plain_vs_cond_{arch}.png"
        fig.savefig(row_png, dpi=300, bbox_inches="tight")
        fig.savefig(ARTIFACT_FIG_DIR / f"row_plain_vs_cond_{arch}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def main():
    print("Loading data from runs/exhaustive_13cn2_pilots_sweep...")
    data = load_dataset()
    print(f"Loaded {len(data)} architectures.")

    # 1. Master Grid: Late Injection (Ours) vs Plain
    plot_grid(data, use_best_cond=False, filename_suffix="8x3")

    # 2. Master Grid: Top-Performing Arm vs Plain
    plot_grid(data, use_best_cond=True, filename_suffix="best_8x3")

    # 3. Individual 1x3 per-model rows
    plot_per_model_rows(data)

    print("\nAll grids successfully generated!")


if __name__ == "__main__":
    main()
