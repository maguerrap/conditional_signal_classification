#!/usr/bin/env python3
"""
Generate the Hero Image for the 4-page Optics Communications Paper.
Benchmarks the Best Regular Plain Model against the Best Conditioned Model across 8 Backbones.
Generates both 2x4 and 4x2 grids with tailored y-limits and percentage y-ticks.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from collections import defaultdict
import sys
sys.path.insert(0, ".")
from scripts.plot_master_unified_study import (
    load_run_results,
    MODELS,
    MODELS_MAP,
    ARMS,
    COND_DISPLAY_LABELS,
)

PEFT_ARMS = {
    "peft_frozen_lct_k4",
    "peft_frozen_lct_uniform",
    "peft_full_ft_lct_k4",
}
ALL_ARMS = set(ARMS) | PEFT_ARMS

HERO_DISPLAY_LABELS = dict(COND_DISPLAY_LABELS)
HERO_DISPLAY_LABELS.update({
    "peft_frozen_lct_k4": "PEFT-Frozen (K=4)",
    "peft_frozen_lct_uniform": "PEFT-Frozen (Unif)",
    "peft_full_ft_lct_k4": "Fine-Tuned (K=4)",
})

def collect_hero_data(workdirs: list[Path]) -> dict[str, Any]:
    """Scan workdirs and extract runs for both scratch and fine-tuned models."""
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    total_found = 0
    total_loaded = 0
    for wd in workdirs:
        if not wd.exists():
            continue
        runs = list(wd.glob("**/eval/best/results.h5"))
        total_found += len(runs)
        for r in runs:
            parts = r.parts
            bb = None
            for p in parts:
                if p in MODELS_MAP:
                    bb = MODELS_MAP[p]
                    break
            if bb is None:
                continue
            lr = None
            for l in ["3e-4", "1e-3", "3e-3"]:
                if f"lr_{l}" in parts or l in parts:
                    lr = f"lr_{l}"
                    break
            if lr is None:
                continue
            arm = None
            for p in parts:
                if p in ALL_ARMS:
                    arm = p
                    break
            if arm is None:
                continue
            res = load_run_results(r)
            if res is not None:
                data[bb][lr][arm].append(res)
                total_loaded += 1
    print(f"Loaded {total_loaded} / {total_found} evaluation results from {len(workdirs)} workdirs.")
    return data

# Custom tailored y-limits for each backbone to maximize visual contrast of the gap
CUSTOM_YLIMS = {
    "resnet": (89.0, 101.5),
    "shufflenet": (88.0, 101.5),
    "cnn": (86.0, 101.5),
    "mixer": (87.0, 101.5),
    "vit": (70.0, 102.5),
    "swin": (38.0, 103.5),
    "convnext": (60.0, 102.5),
    "modal_projection": (48.0, 94.0),
}

# Explicit sensible y-ticks for each backbone
CUSTOM_YTICKS = {
    "resnet": [90, 92, 94, 96, 98, 100],
    "shufflenet": [88, 91, 94, 97, 100],
    "cnn": [86, 90, 94, 98, 100],
    "mixer": [88, 91, 94, 97, 100],
    "vit": [70, 80, 90, 100],
    "swin": [40, 55, 70, 85, 100],
    "convnext": [60, 70, 80, 90, 100],
    "modal_projection": [50, 60, 70, 80, 90],
}

def extract_best_models(data: dict[str, Any]):
    """Extract best plain, plain large, oracle, and best conditioned model per backbone."""
    best_models = {}
    for label, bb, color in MODELS:
        # Best plain base across LRs
        best_p_lr = None
        best_p_acc = -1.0
        best_p_runs = None
        for lr in ["lr_3e-4", "lr_1e-3", "lr_3e-3"]:
            runs = data[bb][lr].get("plain_base", [])
            if runs:
                m = np.nanmean([r["acc"] for r in runs])
                if m > best_p_acc:
                    best_p_acc = m
                    best_p_lr = lr
                    best_p_runs = runs

        # Matching or best plain large
        best_lrg_runs = None
        if best_p_lr:
            best_lrg_runs = data[bb][best_p_lr].get("plain_large", [])
        if not best_lrg_runs:
            for lr in ["lr_3e-4", "lr_1e-3", "lr_3e-3"]:
                runs = data[bb][lr].get("plain_large", [])
                if runs:
                    best_lrg_runs = runs
                    break

        # Best conditioned model across all LRs, Ks, and mechanisms
        best_c_lr = None
        best_c_arm = None
        best_c_acc = -1.0
        best_c_runs = None
        for lr in ["lr_3e-4", "lr_1e-3", "lr_3e-3"]:
            for arm, runs in data[bb][lr].items():
                if arm in ("plain_base", "plain_medium", "plain_large", "oracle_cn2", "global_ctrl"):
                    continue
                if not runs:
                    continue
                m = np.nanmean([r["acc"] for r in runs])
                if m > best_c_acc:
                    best_c_acc = m
                    best_c_lr = lr
                    best_c_arm = arm
                    best_c_runs = runs

        # Oracle Cn2
        oracle_runs = None
        if best_c_lr:
            oracle_runs = data[bb][best_c_lr].get("oracle_cn2", [])

        best_models[bb] = {
            "label": label,
            "color": color,
            "plain_base": (best_p_lr, best_p_acc, best_p_runs),
            "plain_large": best_lrg_runs,
            "conditioned": (best_c_arm, best_c_lr, best_c_acc, best_c_runs),
            "oracle": oracle_runs,
        }
    return best_models

def get_curve(runs_list):
    if not runs_list:
        return None, None, None
    cn2_keys = sorted(runs_list[0]["cn2_acc"].keys())
    y_means = []
    y_stds = []
    for k in cn2_keys:
        vals = [r["cn2_acc"].get(k, np.nan) for r in runs_list]
        y_means.append(np.nanmean(vals) * 100.0)
        y_stds.append(np.nanstd(vals) * 100.0 if len(vals) > 1 else 0.0)
    return np.array(cn2_keys), np.array(y_means), np.array(y_stds)

def render_hero_grid(best_models: dict, layout: str, out_png: Path, out_pdf: Path):
    assert layout in ("2x4", "4x2")
    
    if layout == "2x4":
        nrows, ncols = 2, 4
        figsize = (16.0, 8.6)  # Wide banner format, optimal for 2-column top span in 4-page optics paper
        title_y = 0.985
        top_adjust = 0.84
        legend_y = 0.930
        wspace = 0.22
        hspace = 0.34
    else:  # 4x2
        nrows, ncols = 4, 2
        figsize = (9.8, 13.6)  # Taller format, 2 columns of 4 rows
        title_y = 0.985
        top_adjust = 0.915
        legend_y = 0.955
        wspace = 0.24
        hspace = 0.32

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=False)
    axes = axes.flatten()

    for i, (label, bb, color) in enumerate(MODELS):
        ax = axes[i]
        info = best_models[bb]

        p_lr, p_acc, p_runs = info["plain_base"]
        lrg_runs = info["plain_large"]
        c_arm, c_lr, c_acc, c_runs = info["conditioned"]
        o_runs = info["oracle"]

        x_cn2, y_p, std_p = get_curve(p_runs)
        _, y_lrg, std_lrg = get_curve(lrg_runs)
        _, y_c, std_c = get_curve(c_runs)
        _, y_o, _ = get_curve(o_runs)

        # 1. Plain Base curve
        if y_p is not None:
            ax.plot(x_cn2, y_p, color="#333333", linestyle="--", marker="o", markersize=4.0,
                    linewidth=1.8, label="Best Plain (Base, 1.0x)", alpha=0.9, zorder=3)
            ax.fill_between(x_cn2, y_p - std_p, y_p + std_p, color="#333333", alpha=0.12, zorder=2)

        # 2. Plain Large curve (Capacity baseline)
        if y_lrg is not None:
            ax.plot(x_cn2, y_lrg, color="#777777", linestyle=":", marker="s", markersize=3.0,
                    linewidth=1.3, label="Plain Capacity (~5x Params)", alpha=0.75, zorder=2)

        # 3. Oracle Cn2 curve
        if y_o is not None:
            ax.plot(x_cn2, y_o, color="#d95f02", linestyle="-.", linewidth=1.2,
                    label=r"Oracle $C_n^2$ Bound", alpha=0.75, zorder=2)

        # 4. Best Conditioned Winning Model (Scratch or Fine-Tuned)
        cond_label_short = HERO_DISPLAY_LABELS.get(c_arm, c_arm)
        if y_c is not None:
            ax.plot(x_cn2, y_c, color=color, linestyle="-", marker="D", markersize=4.5,
                    linewidth=2.4, label=f"Best Conditioned ({cond_label_short})", zorder=5)
            ax.fill_between(x_cn2, y_c - std_c, y_c + std_c, color=color, alpha=0.20, zorder=4)

        # Setup axis scales and ticks
        ax.set_xscale("log")
        ax.set_xlim(3.5e-10, 1.0e-7)
        ymin, ymax = CUSTOM_YLIMS.get(bb, (50.0, 102.0))
        ax.set_ylim(ymin, ymax)
        
        ticks = CUSTOM_YTICKS.get(bb, None)
        if ticks:
            ax.set_yticks(ticks)
            ax.set_yticklabels([f"{int(t)}%" for t in ticks], fontsize=8.5, fontweight="medium")

        ax.grid(True, which="both", linestyle=":", alpha=0.45)

        # Subplot Title & Architecture Badge
        ax.set_title(f"{label}", fontsize=11.5, fontweight="bold", pad=7)
        
        # Calculate key performance metrics for the badge
        overall_gain = (c_acc - p_acc) * 100.0
        ext_gain = (y_c[-1] - y_p[-1]) if (y_c is not None and y_p is not None) else 0.0

        badge_txt = (
            f"Cond: {cond_label_short}\n"
            f"Mean: {c_acc*100:.1f}% (Δ {overall_gain:+.2f}%)\n"
            f"Severe $C_n^2$: {y_c[-1]:.1f}% (Δ {ext_gain:+.1f}%)"
        )
        
        # Place badge where it doesn't overlap curves (usually bottom left)
        badge_y = 0.06 if bb not in ("swin", "vit") else 0.06
        ax.text(
            0.04, badge_y, badge_txt,
            transform=ax.transAxes,
            fontsize=7.2,
            family="sans-serif",
            fontweight="semibold",
            verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#ffffff", edgecolor="#bbbbbb", alpha=0.90)
        )

        # Axes labels depending on layout
        row_idx = i // ncols
        col_idx = i % ncols

        if col_idx == 0:
            ax.set_ylabel("Classification Accuracy", fontsize=10, fontweight="bold")
        if row_idx == (nrows - 1):
            ax.set_xlabel(r"Turbulence $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=9.5, fontweight="bold")

    # Unified Master Legend at Top
    handles, labels = axes[0].get_legend_handles_labels()
    # Normalize labels for universal legend
    clean_labels = [
        r"Best Plain Base (Optimal $\eta$)",
        "Plain Large Capacity (~5x Params)",
        r"Oracle $C_n^2$ Knowledge",
        r"Best Conditioned Model (Optimal Variant, $K$, $\eta$)",
    ]
    # Keep only handles that exist in handles
    fig.legend(
        handles[:len(clean_labels)], clean_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, legend_y),
        ncol=4 if layout == "2x4" else 2,
        frameon=True,
        fontsize=10,
        framealpha=0.95,
        edgecolor="#cccccc"
    )

    fig.suptitle(
        "Hero Benchmark: Reference Pilot Conditioning vs. Unconditioned Capacity Scaling across 8 Architectures",
        fontsize=14.0 if layout == "2x4" else 11.0,
        fontweight="bold",
        y=title_y,
    )

    plt.subplots_adjust(
        left=0.06 if layout == "2x4" else 0.09,
        right=0.97 if layout == "2x4" else 0.95,
        top=top_adjust,
        bottom=0.08 if layout == "2x4" else 0.06,
        wspace=wspace,
        hspace=hspace
    )

    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    plt.close()
    print(f"Saved {layout} Hero grid to {out_png} and {out_pdf}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workdirs",
        nargs="+",
        default=["runs/master_unified_conditioning", "runs/modulation_peft_study"],
        help="Directories containing evaluation runs.",
    )
    parser.add_argument("--artifact-dir", default="/home/lzepedanunez_google_com/.gemini/antigravity/brain/dee0f751-3379-4d64-be3b-6172b8763589")
    parser.add_argument("--fig-dir", default="figures/master_unified")
    args = parser.parse_args()

    workdirs = [Path(wd) for wd in args.workdirs]
    art_dir = Path(args.artifact_dir)
    fig_dir = Path(args.fig_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {workdirs}...")
    data = collect_hero_data(workdirs)

    print("Extracting best models per backbone...")
    best_models = extract_best_models(data)

    for layout in ["2x4", "4x2"]:
        # Save to artifacts
        out_png_art = art_dir / f"hero_grid_master_unified_{layout}.png"
        out_pdf_art = art_dir / f"hero_grid_master_unified_{layout}.pdf"
        render_hero_grid(best_models, layout, out_png_art, out_pdf_art)

        # Save to figures/master_unified
        out_png_fig = fig_dir / f"hero_grid_master_unified_{layout}.png"
        out_pdf_fig = fig_dir / f"hero_grid_master_unified_{layout}.pdf"
        render_hero_grid(best_models, layout, out_png_fig, out_pdf_fig)

    print("All Hero Image formats generated successfully!")
    return 0

if __name__ == "__main__":
    main()
