#!/usr/bin/env python3
"""Generate publication-quality figures matching the exhaustive search plots from earlier studies.

Generates:
1. `figures/accuracy_gain_grid_3columns_pilot_sweep.png` (and .pdf):
   A 3-column grid (Columns: LR=3e-4, 1e-3, 3e-3; Rows: 8 architectures)
   with per-row adaptive y-axis rescaling to maximize dynamic resolution,
   comparing Baseline Plain vs. FiLM/AdaLN Late vs. All-layers vs. Oracle,
   with shaded +/- 1 std bands across seeds and quantitative delta badges.

2. `figures/boost_models_unconditional_vs_conditioned_pilot_sweep.png` (and .pdf):
   8-row x 2-column dual-envelope comparison figure (Left: Test Loss on log-log,
   Right: Test Accuracy on semilog-x) at each arm's optimal learning rate (eta*),
   with shaded +/- 1 std bands across seeds and summary delta badges.

3. `figures/lr_sensitivity_curves_pilot_sweep.png` (and .pdf):
   2x4 grid of learning rate sensitivity curves (Acc vs log10(LR)) for all 8 backbones.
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

# 8 Architecture backbones: (Display Title, arch_key, primary_cond, cond_label, arch_color, alt_cond, alt_label)
MODELS = [
    ("ResNet-18 (Residual ConvNet)", "resnet", "film_late", "FiLM Late", "#2ca02c", "film_all", "FiLM All"),
    ("ShuffleNet-V2 (Efficient ConvNet)", "shufflenet", "film_late", "FiLM Late", "#ff7f0e", "film_all", "FiLM All"),
    ("CNN-6 (Standard ConvNet)", "cnn", "film_late", "FiLM Late", "#1f77b4", "film_all", "FiLM All"),
    ("MLP-Mixer (All-MLP Architecture)", "mixer", "film_late", "FiLM Late", "#e377c2", "film_all", "FiLM All"),
    ("Vision Transformer (ViT-Tiny)", "vit", "adaln_late", "AdaLN Late", "#9467bd", "adaln_all", "AdaLN All"),
    ("Hierarchical Transformer (Swin-Tiny)", "swin", "adaln_late", "AdaLN Late", "#8c564b", "adaln_all", "AdaLN All"),
    ("ConvNeXt-Femto (Depthwise ConvNet)", "convnext", "film_late", "FiLM Late", "#d62728", "film_all", "FiLM All"),
    ("Modal Projection (Physics-Informed)", "modal_projection", "film_late", "FiLM Late", "#17becf", "film_all", "FiLM All"),
]

LEARNING_RATES = ["lr_3e-4", "lr_1e-3", "lr_3e-3"]
LR_NUMERIC = [3e-4, 1e-3, 3e-3]
LR_SHORT = ["3e-4", "1e-3", "3e-3"]
LR_LABELS = [r"$\eta = 3 \times 10^{-4}$", r"$\eta = 1 \times 10^{-3}$", r"$\eta = 3 \times 10^{-3}$"]


def load_dataset() -> dict:
    """Load all runs from ROOT_DIR into structured dictionary.
    
    Structure: data[arch][arm][lr][seed] = (accs_dict, nlls_dict, overall_acc, overall_nll)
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
        nlls_by_cn2 = {}
        overall_acc = float("nan")
        overall_nll = float("nan")
        
        try:
            with h5py.File(p, "r") as h:
                if "scalars/study500/test/all_cn2/accuracy" in h:
                    overall_acc = float(h["scalars/study500/test/all_cn2/accuracy"][()])
                if "scalars/study500/test/all_cn2/nll" in h:
                    overall_nll = float(h["scalars/study500/test/all_cn2/nll"][()])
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
                    elif metric == "nll":
                        nlls_by_cn2[cn2] = val
                        
            if accs_by_cn2:
                data[bb][arm][lr][seed] = (accs_by_cn2, nlls_by_cn2, overall_acc, overall_nll)
        except Exception:
            continue
            
    return data


def compute_mean_std_per_cn2(seed_dict: dict):
    """Compute sorted cn2s, mean accuracy, std accuracy, and mean overall accuracy."""
    if not seed_dict:
        return [], np.array([]), np.array([]), float("nan")
    all_cn2s = sorted(set().union(*[d[0].keys() for d in seed_dict.values()]))
    means = []
    stds = []
    overalls = [d[2] for d in seed_dict.values() if not math.isnan(d[2])]
    for c in all_cn2s:
        vals = [d[0][c] for d in seed_dict.values() if c in d[0]]
        means.append(np.mean(vals) if vals else float("nan"))
        stds.append(np.std(vals) if len(vals) > 1 else 0.0)
    overall_mean = float(np.mean(overalls)) if overalls else float("nan")
    return all_cn2s, np.array(means), np.array(stds), overall_mean


def compute_loss_mean_std_per_cn2(seed_dict: dict):
    """Compute sorted cn2s, mean loss, std loss, and mean overall loss."""
    if not seed_dict:
        return [], np.array([]), np.array([]), float("nan")
    all_cn2s = sorted(set().union(*[d[1].keys() for d in seed_dict.values()]))
    means = []
    stds = []
    overalls = [d[3] for d in seed_dict.values() if not math.isnan(d[3])]
    for c in all_cn2s:
        vals = [d[1][c] for d in seed_dict.values() if c in d[1]]
        means.append(np.mean(vals) if vals else float("nan"))
        stds.append(np.std(vals) if len(vals) > 1 else 0.0)
    overall_mean = float(np.mean(overalls)) if overalls else float("nan")
    return all_cn2s, np.array(means), np.array(stds), overall_mean


def select_best_lr(arm_data: dict):
    """Find learning rate that maximizes overall mean accuracy."""
    best_lr = None
    best_acc = -1.0
    best_seeds = {}
    for lr in LEARNING_RATES:
        seeds = arm_data.get(lr, {})
        if not seeds:
            continue
        _, _, _, overall_m = compute_mean_std_per_cn2(seeds)
        if overall_m > best_acc:
            best_acc = overall_m
            best_lr = lr
            best_seeds = seeds
    return best_lr or "lr_1e-3", best_seeds, best_acc


# ==============================================================================
# Plot 1: 3-Column Accuracy Grid with Adaptive Per-Row Scaling
# ==============================================================================
def plot_accuracy_grid_3columns(data: dict):
    print("Plotting 3-Column Accuracy Grid with Adaptive Scaling...")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.0,
        "figure.titlesize": 14,
    })

    n_rows = len(MODELS)
    n_cols = len(LEARNING_RATES)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16.0, 2.75 * n_rows), dpi=300, sharex=True)

    c_base = "#1f3a60"    # Navy for baseline
    c_oracle = "#008080"  # Teal for oracle ceiling
    c_diff = "#8c564b"    # Brown for diff realization control

    for r, (title, arch, prim_cond, prim_label, prim_color, alt_cond, alt_label) in enumerate(MODELS):
        base_runs = data[arch].get("plain", {})
        prim_runs = data[arch].get(prim_cond, {})
        alt_runs = data[arch].get(alt_cond, {})
        oracle_runs = data[arch].get("oracle_cn2", {})

        # Compute dynamic range for this row across all 3 columns
        row_min_val = 1.0
        row_max_val = 0.0

        cached = {}
        for c, lr in enumerate(LEARNING_RATES):
            p_seeds = base_runs.get(lr, {})
            c_seeds = prim_runs.get(lr, {})
            a_seeds = alt_runs.get(lr, {})
            o_seeds = oracle_runs.get(lr, {})

            p_cn2s, p_m, p_s, p_ov = compute_mean_std_per_cn2(p_seeds)
            _, c_m, c_s, c_ov = compute_mean_std_per_cn2(c_seeds)
            _, a_m, a_s, a_ov = compute_mean_std_per_cn2(a_seeds)
            _, o_m, o_s, o_ov = compute_mean_std_per_cn2(o_seeds)

            cached[(r, c)] = (p_cn2s, p_m, p_s, p_ov, c_m, c_s, c_ov, a_m, a_s, a_ov, o_m, o_s, o_ov)

            for m, s in [(p_m, p_s), (c_m, c_s), (a_m, a_s), (o_m, o_s)]:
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
            (p_cn2s, p_m, p_s, p_ov, c_m, c_s, c_ov, a_m, a_s, a_ov, o_m, o_s, o_ov) = cached[(r, c)]

            if len(p_cn2s) > 0:
                # 1. Baseline Plain
                if len(p_m) > 0:
                    ax.plot(
                        p_cn2s, p_m,
                        label=f"Baseline Plain ({p_ov*100:.1f}%)" if not math.isnan(p_ov) else "Baseline Plain",
                        color=c_base, linestyle="--", marker="o", markersize=3.8, linewidth=1.8, alpha=0.9,
                    )
                    ax.fill_between(p_cn2s, np.maximum(0, p_m - p_s), np.minimum(1, p_m + p_s), color=c_base, alpha=0.12)

                # 2. Oracle Ceiling
                if len(o_m) > 0:
                    ax.plot(
                        p_cn2s, o_m,
                        label=r"$C_n^2$ Oracle Ceiling" f" ({o_ov*100:.1f}%)" if not math.isnan(o_ov) else r"$C_n^2$ Oracle",
                        color=c_oracle, linestyle="-.", marker="d", markersize=3.2, linewidth=1.4, alpha=0.7,
                    )

                # 3. Alternative Conditioned (e.g. All layers)
                if len(a_m) > 0:
                    ax.plot(
                        p_cn2s, a_m,
                        label=f"{alt_label} ({a_ov*100:.1f}%)" if not math.isnan(a_ov) else alt_label,
                        color="#7f7f7f", linestyle=":", marker="^", markersize=3.5, linewidth=1.5, alpha=0.75,
                    )

                # 4. Primary Conditioned (Late Injection - Ours)
                if len(c_m) > 0:
                    ax.plot(
                        p_cn2s, c_m,
                        label=f"{prim_label} (Ours, {c_ov*100:.1f}%)" if not math.isnan(c_ov) else prim_label,
                        color=prim_color, linestyle="-", marker="s", markersize=4.2, linewidth=2.2, alpha=0.95,
                    )
                    ax.fill_between(p_cn2s, np.maximum(0, c_m - c_s), np.minimum(1, c_m + c_s), color=prim_color, alpha=0.18)

                # Delta Gain Badge
                if not math.isnan(c_ov) and not math.isnan(p_ov):
                    delta = c_ov - p_ov
                    delta_str = f"Δ = {delta*100:+.2f}%"
                    badge_color = "#e6ffed" if delta > 0.0005 else "#f6f8fa"
                    badge_edge = "#2da44e" if delta > 0.0005 else "#d0d7de"
                    text_color = "#1a7f37" if delta > 0.0005 else "#57606a"

                    ax.text(
                        0.04, 0.10,
                        f"Base: {p_ov*100:.1f}%\nOurs: {c_ov*100:.1f}%\n{delta_str}",
                        transform=ax.transAxes,
                        fontsize=8.0,
                        verticalalignment="bottom",
                        fontweight="bold",
                        color=text_color,
                        bbox=dict(boxstyle="round,pad=0.30", facecolor=badge_color, edgecolor=badge_edge, alpha=0.92),
                    )

            ax.set_xscale("log")
            ax.set_ylim(y_low, y_high)
            ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0 if span > 0.15 else 1))
            ax.grid(True, which="major", linestyle="-", alpha=0.25, color="gray")
            ax.grid(True, which="minor", linestyle=":", alpha=0.12, color="gray")

            if r == 0:
                ax.set_title(f"{LR_LABELS[c]}", fontsize=12, fontweight="bold", pad=10)
            if c == 0:
                ax.set_ylabel(f"{title.split('(')[0].strip()}\nTest Accuracy", fontsize=10.0, fontweight="semibold")
            if r == n_rows - 1:
                ax.set_xlabel(r"Turbulence Strength $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=10.5)

            ax.legend(loc="upper right", framealpha=0.88, prop={"size": 7.5})

    fig.suptitle(
        r"Exhaustive Pilot Conditioning Sweep: Test Accuracy vs. Turbulence Level ($C_n^2$)" "\n"
        r"(Adaptive Dynamic Range per Backbone; Shaded Bands = $\pm 1\sigma$ across 5 Independent Seeds)",
        fontsize=14.0, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.985])

    png_path = OUT_DIR / "accuracy_gain_grid_3columns_pilot_sweep.png"
    pdf_path = OUT_DIR / "accuracy_gain_grid_3columns_pilot_sweep.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(ARTIFACT_FIG_DIR / "accuracy_gain_grid_3columns_pilot_sweep.png", dpi=300, bbox_inches="tight")
    print(f"  Saved: {png_path}")
    plt.close(fig)


# ==============================================================================
# Plot 2: 8-Row x 2-Column Dual-Envelope Comparison (Loss & Accuracy)
# ==============================================================================
def plot_dual_envelope_multirow(data: dict):
    print("Plotting 8-Row x 2-Column Dual-Envelope Comparison...")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10.5,
        "axes.labelsize": 11.5,
        "axes.titlesize": 11.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.5,
    })

    n_rows = len(MODELS)
    fig, axes = plt.subplots(n_rows, 2, figsize=(15.5, 3.1 * n_rows), dpi=300, sharex=True)

    c_base = "#1f3a60"
    c_oracle = "#008080"

    for i, (title, arch, prim_cond, prim_label, prim_color, alt_cond, alt_label) in enumerate(MODELS):
        ax_loss = axes[i, 0]
        ax_acc = axes[i, 1]

        # 1. Baseline at optimal LR
        p_best_lr, p_seeds, p_acc_ov = select_best_lr(data[arch].get("plain", {}))
        p_cn2s, p_acc_m, p_acc_s, _ = compute_mean_std_per_cn2(p_seeds)
        _, p_loss_m, p_loss_s, _ = compute_loss_mean_std_per_cn2(p_seeds)

        # 2. Primary Conditioned (Late) at optimal LR
        c_best_lr, c_seeds, c_acc_ov = select_best_lr(data[arch].get(prim_cond, {}))
        _, c_acc_m, c_acc_s, _ = compute_mean_std_per_cn2(c_seeds)
        _, c_loss_m, c_loss_s, _ = compute_loss_mean_std_per_cn2(c_seeds)

        # 3. Secondary Conditioned (All) at optimal LR
        a_best_lr, a_seeds, a_acc_ov = select_best_lr(data[arch].get(alt_cond, {}))
        _, a_acc_m, a_acc_s, _ = compute_mean_std_per_cn2(a_seeds)
        _, a_loss_m, a_loss_s, _ = compute_loss_mean_std_per_cn2(a_seeds)

        # 4. Oracle at optimal LR
        o_best_lr, o_seeds, o_acc_ov = select_best_lr(data[arch].get("oracle_cn2", {}))
        _, o_acc_m, o_acc_s, _ = compute_mean_std_per_cn2(o_seeds)
        _, o_loss_m, o_loss_s, _ = compute_loss_mean_std_per_cn2(o_seeds)

        if len(p_cn2s) > 0:
            # Baseline
            p_lr_str = p_best_lr.replace("lr_", "")
            c_lr_str = c_best_lr.replace("lr_", "")
            a_lr_str = a_best_lr.replace("lr_", "")
            o_lr_str = o_best_lr.replace("lr_", "")

            if len(p_loss_m) > 0:
                ax_loss.plot(
                    p_cn2s, p_loss_m, label=f"Baseline Plain (η*={p_lr_str})",
                    color=c_base, linestyle="--", marker="o", markersize=4.5, linewidth=1.8, alpha=0.9,
                )
                ax_loss.fill_between(p_cn2s, np.maximum(1e-8, p_loss_m - p_loss_s), p_loss_m + p_loss_s, color=c_base, alpha=0.12)

            if len(p_acc_m) > 0:
                ax_acc.plot(
                    p_cn2s, p_acc_m, label=f"Baseline Plain (η*={p_lr_str})",
                    color=c_base, linestyle="--", marker="o", markersize=4.5, linewidth=1.8, alpha=0.9,
                )
                ax_acc.fill_between(p_cn2s, np.maximum(0, p_acc_m - p_acc_s), np.minimum(1, p_acc_m + p_acc_s), color=c_base, alpha=0.12)

            # Oracle
            if len(o_loss_m) > 0:
                ax_loss.plot(
                    p_cn2s, o_loss_m, label=rf"Oracle $C_n^2$ Bound (η*={o_lr_str})",
                    color=c_oracle, linestyle="-.", marker="d", markersize=3.5, linewidth=1.4, alpha=0.7,
                )
            if len(o_acc_m) > 0:
                ax_acc.plot(
                    p_cn2s, o_acc_m, label=rf"Oracle $C_n^2$ Bound (η*={o_lr_str})",
                    color=c_oracle, linestyle="-.", marker="d", markersize=3.5, linewidth=1.4, alpha=0.7,
                )

            # Alt Conditioned (All stages)
            if len(a_loss_m) > 0:
                ax_loss.plot(
                    p_cn2s, a_loss_m, label=f"{alt_label} (η*={a_lr_str})",
                    color="#7f7f7f", linestyle=":", marker="^", markersize=3.8, linewidth=1.5, alpha=0.75,
                )
            if len(a_acc_m) > 0:
                ax_acc.plot(
                    p_cn2s, a_acc_m, label=f"{alt_label} (η*={a_lr_str})",
                    color="#7f7f7f", linestyle=":", marker="^", markersize=3.8, linewidth=1.5, alpha=0.75,
                )

            # Primary Conditioned (Late)
            if len(c_loss_m) > 0:
                ax_loss.plot(
                    p_cn2s, c_loss_m, label=f"{prim_label} (Ours, η*={c_lr_str})",
                    color=prim_color, linestyle="-", marker="s", markersize=4.8, linewidth=2.2, alpha=0.95,
                )
                ax_loss.fill_between(p_cn2s, np.maximum(1e-8, c_loss_m - c_loss_s), c_loss_m + c_loss_s, color=prim_color, alpha=0.18)

            if len(c_acc_m) > 0:
                ax_acc.plot(
                    p_cn2s, c_acc_m, label=f"{prim_label} (Ours, η*={c_lr_str})",
                    color=prim_color, linestyle="-", marker="s", markersize=4.8, linewidth=2.2, alpha=0.95,
                )
                ax_acc.fill_between(p_cn2s, np.maximum(0, c_acc_m - c_acc_s), np.minimum(1, c_acc_m + c_acc_s), color=prim_color, alpha=0.18)

            # Delta Badge
            delta = c_acc_ov - p_acc_ov
            sign = "+" if delta >= 0 else ""
            badge_text = f"Mean Acc: {p_acc_ov*100:.1f}% -> {c_acc_ov*100:.1f}% ({sign}{delta*100:.2f}%)"
            ax_acc.text(
                0.98, 0.08, badge_text,
                transform=ax_acc.transAxes, ha="right", va="bottom",
                fontsize=9.0, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#e6ffed" if delta > 0 else "white", edgecolor="#2da44e" if delta > 0 else "lightgray", alpha=0.92),
            )

        # Style Left (Loss)
        ax_loss.set_xscale("log")
        ax_loss.set_yscale("log")
        ax_loss.set_ylabel(r"Test Loss $J(\theta)$", fontsize=10.5)
        ax_loss.set_title(f"{title.split('(')[0].strip()} — Test Loss", fontweight="bold", loc="left")
        ax_loss.grid(True, which="major", linestyle="-", alpha=0.25, color="gray")
        ax_loss.grid(True, which="minor", linestyle=":", alpha=0.12, color="gray")
        ax_loss.legend(loc="upper left", framealpha=0.9, fontsize=8.0)

        # Style Right (Accuracy)
        ax_acc.set_xscale("log")
        # Adaptive y-range for right panel
        if len(p_acc_m) > 0 and len(c_acc_m) > 0:
            all_m = np.concatenate([p_acc_m, c_acc_m])
            y_min_loc = max(0.0, float(np.nanmin(all_m)) - 0.04)
            y_max_loc = min(1.02, float(np.nanmax(all_m)) + 0.03)
            ax_acc.set_ylim(y_min_loc, y_max_loc)
        ax_acc.yaxis.set_major_formatter(ticker.PercentFormatter(1.0, decimals=0))
        ax_acc.set_ylabel("Top-1 Accuracy", fontsize=10.5)
        ax_acc.set_title(f"{title.split('(')[0].strip()} — Accuracy", fontweight="bold", loc="left")
        ax_acc.grid(True, which="major", linestyle="-", alpha=0.25, color="gray")
        ax_acc.grid(True, which="minor", linestyle=":", alpha=0.12, color="gray")
        ax_acc.legend(loc="lower left", framealpha=0.9, fontsize=8.0)

    axes[-1, 0].set_xlabel(r"Turbulence severity $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=11.5)
    axes[-1, 1].set_xlabel(r"Turbulence severity $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=11.5)

    fig.suptitle(
        "Exhaustive Pilot Conditioning: Dual-Envelope Comparison Across 8 Backbones\n"
        r"(Baseline vs. Pilot-Conditioned at their Respective Optimal Learning Rates $\eta^*$)",
        fontsize=14.5, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.990])

    png_path = OUT_DIR / "boost_models_unconditional_vs_conditioned_pilot_sweep.png"
    pdf_path = OUT_DIR / "boost_models_unconditional_vs_conditioned_pilot_sweep.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(ARTIFACT_FIG_DIR / "boost_models_unconditional_vs_conditioned_pilot_sweep.png", dpi=300, bbox_inches="tight")
    print(f"  Saved: {png_path}")
    plt.close(fig)


# ==============================================================================
# Plot 3: 2x4 LR Sensitivity Curves
# ==============================================================================
def plot_lr_sensitivity_curves(data: dict):
    print("Plotting 2x4 LR Sensitivity Curves...")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.5,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.5,
    })

    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5), dpi=300, sharey=False)
    axes_flat = axes.flatten()

    c_base = "#1f3a60"

    for idx, (title, arch, prim_cond, prim_label, prim_color, alt_cond, alt_label) in enumerate(MODELS):
        ax = axes_flat[idx]

        p_means, p_stds = [], []
        c_means, c_stds = [], []
        a_means, a_stds = [], []

        for lr in LEARNING_RATES:
            # Baseline
            p_seeds = data[arch].get("plain", {}).get(lr, {})
            p_vals = [d[2] for d in p_seeds.values() if not math.isnan(d[2])]
            p_means.append(np.mean(p_vals) if p_vals else float("nan"))
            p_stds.append(np.std(p_vals) if len(p_vals) > 1 else 0.0)

            # Primary Conditioned (Late)
            c_seeds = data[arch].get(prim_cond, {}).get(lr, {})
            c_vals = [d[2] for d in c_seeds.values() if not math.isnan(d[2])]
            c_means.append(np.mean(c_vals) if c_vals else float("nan"))
            c_stds.append(np.std(c_vals) if len(c_vals) > 1 else 0.0)

            # Alt Conditioned (All)
            a_seeds = data[arch].get(alt_cond, {}).get(lr, {})
            a_vals = [d[2] for d in a_seeds.values() if not math.isnan(d[2])]
            a_means.append(np.mean(a_vals) if a_vals else float("nan"))
            a_stds.append(np.std(a_vals) if len(a_vals) > 1 else 0.0)

        # Plot error bars
        ax.errorbar(
            LR_NUMERIC, p_means, yerr=p_stds, label="Baseline Plain",
            color=c_base, marker="o", markersize=6, capsize=4, linewidth=1.8, linestyle="--",
        )
        if any(not math.isnan(v) for v in a_means):
            ax.errorbar(
                LR_NUMERIC, a_means, yerr=a_stds, label=f"{alt_label}",
                color="#7f7f7f", marker="^", markersize=5.5, capsize=4, linewidth=1.5, linestyle=":",
            )
        ax.errorbar(
            LR_NUMERIC, c_means, yerr=c_stds, label=f"{prim_label} (Ours)",
            color=prim_color, marker="s", markersize=6, capsize=4, linewidth=2.2, linestyle="-",
        )

        ax.set_xscale("log")
        ax.set_xticks(LR_NUMERIC)
        ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
        ax.set_xticklabels([r"$3\times 10^{-4}$", r"$1\times 10^{-3}$", r"$3\times 10^{-3}$"])
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(title.split("(")[0].strip(), fontweight="bold")
        ax.grid(True, which="major", linestyle="-", alpha=0.25, color="gray")
        ax.legend(loc="lower left", framealpha=0.9)
        if idx in (0, 4):
            ax.set_ylabel("Overall Test Accuracy", fontsize=10.5)
        if idx >= 4:
            ax.set_xlabel("Learning Rate", fontsize=10.5)

    fig.suptitle(
        r"Learning Rate Sensitivity Curves: Overall Test Accuracy vs. $\log_{10}(\eta)$ Across 8 Backbones",
        fontsize=14.0, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.985])

    png_path = OUT_DIR / "lr_sensitivity_curves_pilot_sweep.png"
    pdf_path = OUT_DIR / "lr_sensitivity_curves_pilot_sweep.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(ARTIFACT_FIG_DIR / "lr_sensitivity_curves_pilot_sweep.png", dpi=300, bbox_inches="tight")
    print(f"  Saved: {png_path}")
    plt.close(fig)


def main():
    print("Loading data from runs...")
    data = load_dataset()
    print(f"Loaded architectures: {list(data.keys())}")
    
    plot_accuracy_grid_3columns(data)
    plot_dual_envelope_multirow(data)
    plot_lr_sensitivity_curves(data)
    print("All exhaustive figures successfully created!")


if __name__ == "__main__":
    main()
