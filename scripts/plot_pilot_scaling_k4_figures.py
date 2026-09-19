#!/usr/bin/env python3
"""Generate publication-quality figures for K=4 across all 8 models and 3 learning rates.

Outputs:
1. figures/grid_k4_vs_plain_8x3.png: 8x3 master grid (8 models x 3 LRs) comparing K=4 vs. Plain baseline.
2. figures/row_k4_vs_plain_<model>.png: 8 individual 1x3 row plots (one per architecture).
3. figures/grid_k4_lrs_compared_8x1.png: Direct comparison of the 3 learning rates for K=4 per architecture.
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

K4_DIR = Path("runs/pilot_scaling_sweep/pilot_scaling_sweep/coarse50")
BASELINE_DIR = Path("runs/exhaustive_13cn2_pilots_sweep/exhaustive_13cn2_pilots_sweep/coarse50")
OUT_DIR = Path("figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_FIG_DIR = Path("/home/lzepedanunez_google_com/.gemini/antigravity/brain/4a7c94c1-61ff-483e-a9c0-5fdfe4610c0b/figures")
ARTIFACT_FIG_DIR.mkdir(parents=True, exist_ok=True)

# 8 Architecture backbones: (Display Title, arch_key, color, cond_label)
MODELS = [
    ("ResNet-18 (Residual ConvNet)", "resnet", "#2ca02c", "FiLM Late"),
    ("ShuffleNet-V2 (Efficient ConvNet)", "shufflenet", "#ff7f0e", "FiLM All"),
    ("CNN-6 (Standard ConvNet)", "cnn", "#1f77b4", "FiLM Late"),
    ("MLP-Mixer (All-MLP)", "mixer", "#e377c2", "FiLM All"),
    ("Vision Transformer (ViT-Tiny)", "vit", "#9467bd", "AdaLN All"),
    ("Hierarchical Transformer (Swin-Tiny)", "swin", "#8c564b", "AdaLN All"),
    ("ConvNeXt-Femto (Depthwise ConvNet)", "convnext", "#d62728", "FiLM All"),
    ("Modal Projection (Physics-Informed)", "modal_projection", "#17becf", "FiLM All"),
]

LEARNING_RATES = ["lr_3e-4", "lr_1e-3", "lr_3e-3"]
LR_LABELS = [r"$\eta = 3 \times 10^{-4}$", r"$\eta = 1 \times 10^{-3}$", r"$\eta = 3 \times 10^{-3}$"]
LR_COLORS = {"lr_3e-4": "#1f77b4", "lr_1e-3": "#2ca02c", "lr_3e-3": "#d62728"}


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
                # Extract cn2 from dataset name: lg15/res500_bin1/test/cn2_4.4e-10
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


def load_all_data():
    """Load both K=4 and Plain baseline runs across all models, LRs, and seeds."""
    # data[arch]['k4'][lr][seed] = (accs_dict, overall_acc)
    # data[arch]['plain'][lr][seed] = (accs_dict, overall_acc)
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    # 1. Load K=4 runs
    for p in K4_DIR.glob("*/fixed_k4/*/*/*/eval/best/results.h5"):
        parts = p.parts
        # parts: ..., coarse50, <arch>, fixed_k4, <lr>, <seed>, <run_id>, eval, best, results.h5
        idx = parts.index("fixed_k4")
        arch = parts[idx - 1]
        lr = parts[idx + 1]
        seed_str = parts[idx + 2]
        seed = int(seed_str.replace("seed", ""))
        accs, ov = load_eval_file(p)
        if accs:
            data[arch]["k4"][lr][seed] = (accs, ov)

    # 2. Load Plain baseline runs
    for p in BASELINE_DIR.glob("*/plain/*/*/*/eval/best/results.h5"):
        parts = p.parts
        idx = parts.index("plain")
        arch = parts[idx - 1]
        lr = parts[idx + 1]
        seed_str = parts[idx + 2]
        seed = int(seed_str.replace("seed", ""))
        accs, ov = load_eval_file(p)
        if accs:
            data[arch]["plain"][lr][seed] = (accs, ov)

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


def plot_master_8x3_grid(data: dict):
    """Generate the 8x3 master publication grid comparing K=4 vs Plain Baseline."""
    print("Generating 8x3 Master Grid: K=4 vs. Plain Baseline...")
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

    for r, (title, arch, arch_color, cond_label) in enumerate(MODELS):
        base_runs = data[arch].get("plain", {})
        k4_runs = data[arch].get("k4", {})

        # Compute dynamic range for this row across all 3 columns
        row_min_val = 1.0
        row_max_val = 0.0

        cached = {}
        for c, lr in enumerate(LEARNING_RATES):
            p_seeds = base_runs.get(lr, {})
            k4_seeds = k4_runs.get(lr, {})

            p_cn2s, p_m, p_s, p_ov = compute_mean_std_per_cn2(p_seeds)
            _, k4_m, k4_s, k4_ov = compute_mean_std_per_cn2(k4_seeds)

            cached[(r, c)] = (p_cn2s, p_m, p_s, p_ov, k4_m, k4_s, k4_ov)

            for m, s in [(p_m, p_s), (k4_m, k4_s)]:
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
            (p_cn2s, p_m, p_s, p_ov, k4_m, k4_s, k4_ov) = cached[(r, c)]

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
                        alpha=0.15,
                    )

                # 2. K=4 Conditioned Model
                if len(k4_m) > 0:
                    ax.plot(
                        p_cn2s, k4_m,
                        label=f"K=4 {cond_label} ({k4_ov*100:.1f}%)" if not math.isnan(k4_ov) else f"K=4 {cond_label}",
                        color=arch_color,
                        linestyle="-",
                        marker="s",
                        markersize=4.5,
                        linewidth=2.4,
                    )
                    ax.fill_between(
                        p_cn2s,
                        np.maximum(0, k4_m - k4_s),
                        np.minimum(1, k4_m + k4_s),
                        color=arch_color,
                        alpha=0.22,
                    )

                # Quantitative Delta Badge
                if not math.isnan(p_ov) and not math.isnan(k4_ov):
                    delta = (k4_ov - p_ov) * 100.0
                    sign = "+" if delta >= 0 else ""
                    badge_color = "#1b5e20" if delta > 0.05 else ("#b71c1c" if delta < -0.05 else "#424242")
                    badge_text = f"$\\Delta$ = {sign}{delta:.2f}%"
                    ax.text(
                        0.04, 0.10,
                        badge_text,
                        transform=ax.transAxes,
                        fontsize=9.2,
                        fontweight="bold",
                        color=badge_color,
                        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor=badge_color, alpha=0.92, linewidth=1.0),
                    )

            ax.set_xscale("log")
            ax.set_ylim(y_low, y_high)
            ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0))
            ax.grid(True, which="major", linestyle="--", linewidth=0.55, alpha=0.6)
            ax.grid(True, which="minor", linestyle=":", linewidth=0.35, alpha=0.35)

            # Titles on top row
            if r == 0:
                ax.set_title(LR_LABELS[c], fontsize=13, fontweight="bold", pad=8)

            # Row title on right side of column 2
            if c == n_cols - 1:
                ax_r = ax.secondary_yaxis("right")
                ax_r.set_ylabel(f"{title}\n[{cond_label}]", fontsize=10.5, fontweight="bold", labelpad=12, rotation=270, va="bottom")
                ax_r.set_yticks([])

            # Y-label on column 0
            if c == 0:
                ax.set_ylabel("Test Accuracy", fontsize=10.5, fontweight="bold")

            # X-label on bottom row
            if r == n_rows - 1:
                ax.set_xlabel(r"Turbulence Level $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=11, fontweight="bold")

            ax.legend(loc="lower left", framealpha=0.92, edgecolor="#cccccc")

    fig.suptitle(
        r"$\mathbf{Pilot\ Beam\ Scaling\ (K=4)\ vs.\ Plain\ Baseline\ across\ 13\ Turbulence\ Levels}$" "\n"
        r"$\mathrm{Shaded\ bands\ denote\ \pm 1\ \sigma\ across\ 5\ independent\ seeds\ (8\ Backbones\ \times\ 3\ Learning\ Rates)}$",
        fontsize=14.5,
        y=0.998,
    )
    plt.tight_layout(rect=[0, 0, 0.965, 0.985])

    out_file = OUT_DIR / "grid_k4_vs_plain_8x3.png"
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    artifact_file = ARTIFACT_FIG_DIR / "grid_k4_vs_plain_8x3.png"
    plt.savefig(artifact_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_file} and {artifact_file}")


def plot_individual_rows(data: dict):
    """Generate individual 1x3 panel plots for each model comparing K=4 vs Plain across 3 LRs."""
    print("Generating individual 1x3 row plots per model...")
    c_base = "#1f3a60"

    for title, arch, arch_color, cond_label in MODELS:
        fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.4), dpi=300, sharey=True)

        base_runs = data[arch].get("plain", {})
        k4_runs = data[arch].get("k4", {})

        # Compute row limits
        min_v, max_v = 1.0, 0.0
        cached = []
        for c, lr in enumerate(LEARNING_RATES):
            p_seeds = base_runs.get(lr, {})
            k4_seeds = k4_runs.get(lr, {})
            p_cn2s, p_m, p_s, p_ov = compute_mean_std_per_cn2(p_seeds)
            _, k4_m, k4_s, k4_ov = compute_mean_std_per_cn2(k4_seeds)
            cached.append((p_cn2s, p_m, p_s, p_ov, k4_m, k4_s, k4_ov))
            for m, s in [(p_m, p_s), (k4_m, k4_s)]:
                if len(m) > 0:
                    min_v = min(min_v, float(np.nanmin(m - s)))
                    max_v = max(max_v, float(np.nanmax(m + s)))

        span = max_v - min_v
        margin = max(0.015, span * 0.08)
        y_low = max(0.0, math.floor((min_v - margin) * 50) / 50)
        y_high = min(1.005, math.ceil((max_v + margin * 0.5) * 50) / 50)

        for c, lr in enumerate(LEARNING_RATES):
            ax = axes[c]
            (p_cn2s, p_m, p_s, p_ov, k4_m, k4_s, k4_ov) = cached[c]

            if len(p_cn2s) > 0:
                if len(p_m) > 0:
                    ax.plot(
                        p_cn2s, p_m,
                        label=f"Plain Baseline ({p_ov*100:.1f}%)" if not math.isnan(p_ov) else "Plain Baseline",
                        color=c_base,
                        linestyle="--",
                        marker="o",
                        markersize=5.0,
                        linewidth=2.0,
                        alpha=0.9,
                    )
                    ax.fill_between(
                        p_cn2s,
                        np.maximum(0, p_m - p_s),
                        np.minimum(1, p_m + p_s),
                        color=c_base,
                        alpha=0.15,
                    )

                if len(k4_m) > 0:
                    ax.plot(
                        p_cn2s, k4_m,
                        label=f"K=4 {cond_label} ({k4_ov*100:.1f}%)" if not math.isnan(k4_ov) else f"K=4 {cond_label}",
                        color=arch_color,
                        linestyle="-",
                        marker="s",
                        markersize=5.5,
                        linewidth=2.5,
                    )
                    ax.fill_between(
                        p_cn2s,
                        np.maximum(0, k4_m - k4_s),
                        np.minimum(1, k4_m + k4_s),
                        color=arch_color,
                        alpha=0.22,
                    )

                if not math.isnan(p_ov) and not math.isnan(k4_ov):
                    delta = (k4_ov - p_ov) * 100.0
                    sign = "+" if delta >= 0 else ""
                    badge_color = "#1b5e20" if delta > 0.05 else ("#b71c1c" if delta < -0.05 else "#424242")
                    badge_text = f"$\\Delta$ = {sign}{delta:.2f}%"
                    ax.text(
                        0.04, 0.10,
                        badge_text,
                        transform=ax.transAxes,
                        fontsize=10.0,
                        fontweight="bold",
                        color=badge_color,
                        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor=badge_color, alpha=0.92, linewidth=1.1),
                    )

            ax.set_xscale("log")
            ax.set_ylim(y_low, y_high)
            ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0))
            ax.grid(True, which="major", linestyle="--", linewidth=0.55, alpha=0.6)
            ax.grid(True, which="minor", linestyle=":", linewidth=0.35, alpha=0.35)
            ax.set_title(LR_LABELS[c], fontsize=12, fontweight="bold", pad=8)
            ax.set_xlabel(r"Turbulence Level $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=11, fontweight="bold")
            if c == 0:
                ax.set_ylabel("Test Accuracy", fontsize=11, fontweight="bold")
            ax.legend(loc="lower left", framealpha=0.92, edgecolor="#cccccc")

        fig.suptitle(f"{title} — Pilot Scaling $K=4$ [{cond_label}] vs. Plain Baseline Across Learning Rates", fontsize=13.5, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.94])

        fname = f"row_k4_vs_plain_{arch}.png"
        out_f = OUT_DIR / fname
        art_f = ARTIFACT_FIG_DIR / fname
        plt.savefig(out_f, dpi=300, bbox_inches="tight")
        plt.savefig(art_f, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_f}")


def plot_k4_lr_comparison_8_panels(data: dict):
    """Plot an 8-panel grid (4x2) showing how the 3 learning rates compare for K=4 on each model."""
    print("Generating 8-panel K=4 learning rate comparison...")
    fig, axes = plt.subplots(4, 2, figsize=(15.0, 18.0), dpi=300, sharex=True)
    axes = axes.flatten()

    for i, (title, arch, arch_color, cond_label) in enumerate(MODELS):
        ax = axes[i]
        k4_runs = data[arch].get("k4", {})

        min_v, max_v = 1.0, 0.0
        for lr, label, style, marker in zip(
            LEARNING_RATES,
            LR_LABELS,
            ["-", "--", "-."],
            ["o", "s", "^"]
        ):
            k4_seeds = k4_runs.get(lr, {})
            cn2s, m, s, ov = compute_mean_std_per_cn2(k4_seeds)
            if len(m) > 0:
                color = LR_COLORS[lr]
                lbl = f"{label} ({ov*100:.1f}%)" if not math.isnan(ov) else label
                ax.plot(cn2s, m, label=lbl, color=color, linestyle=style, marker=marker, markersize=4.5, linewidth=2.0)
                ax.fill_between(cn2s, np.maximum(0, m - s), np.minimum(1, m + s), color=color, alpha=0.15)
                min_v = min(min_v, float(np.nanmin(m - s)))
                max_v = max(max_v, float(np.nanmax(m + s)))

        span = max_v - min_v
        margin = max(0.015, span * 0.08)
        y_low = max(0.0, math.floor((min_v - margin) * 50) / 50)
        y_high = min(1.005, math.ceil((max_v + margin * 0.5) * 50) / 50)

        ax.set_xscale("log")
        ax.set_ylim(y_low, y_high)
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0))
        ax.grid(True, which="major", linestyle="--", linewidth=0.55, alpha=0.6)
        ax.grid(True, which="minor", linestyle=":", linewidth=0.35, alpha=0.35)
        ax.set_title(f"{title} [{cond_label}] (K=4)", fontsize=11.5, fontweight="bold", pad=6)
        ax.set_ylabel("Test Accuracy", fontsize=10.5, fontweight="bold")
        if i >= 6:
            ax.set_xlabel(r"Turbulence Level $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=11, fontweight="bold")
        ax.legend(loc="lower left", framealpha=0.92, edgecolor="#cccccc")

    fig.suptitle(r"$\mathbf{Pilot\ Beam\ Scaling\ (K=4):\ Learning\ Rate\ Sensitivity\ Across\ 13\ Turbulence\ Levels}$" "\n"
                 r"$\mathrm{Curves\ show\ mean\ \pm 1\ \sigma\ across\ 5\ seeds\ for\ each\ architecture\ at\ K=4}$",
                 fontsize=14.0, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])

    out_file = OUT_DIR / "grid_k4_lr_comparison_8panels.png"
    art_file = ARTIFACT_FIG_DIR / "grid_k4_lr_comparison_8panels.png"
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.savefig(art_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_file} and {art_file}")


def main():
    data = load_all_data()
    print(f"Loaded data for {len(data)} architectures.")
    for arch in data:
        k4_cnt = sum(len(s) for s in data[arch]["k4"].values())
        p_cnt = sum(len(s) for s in data[arch]["plain"].values())
        print(f"  {arch:18s}: K=4 runs={k4_cnt}, Plain runs={p_cnt}")

    plot_master_8x3_grid(data)
    plot_individual_rows(data)
    plot_k4_lr_comparison_8_panels(data)
    print("All figures successfully created!")


if __name__ == "__main__":
    main()
