#!/usr/bin/env python3
"""
Generate detailed turbulence scale (Cn2) breakdown plots for Modulation PEFT at small learning rate (3e-4).
"""
import argparse
import re
from pathlib import Path
from collections import defaultdict
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = [
    "cnn", "resnet", "convnext", "shufflenet",
    "mixer", "modal_projection", "vit", "swin"
]

BACKBONE_DISPLAY = {
    "cnn": "CNN Baseline",
    "resnet": "ResNet-18",
    "convnext": "ConvNeXt-Femto",
    "shufflenet": "ShuffleNetV2",
    "mixer": "MLP-Mixer",
    "modal_projection": "Modal Projection",
    "vit": "ViT-Tiny",
    "swin": "Swin-Tiny",
}

ARM_DISPLAY = {
    "plain": "Plain Baseline (Pre-trained)",
    "frozen_k4": "Frozen PEFT (LCT K=4)",
    "frozen_uni": "Frozen PEFT (LCT Uniform)",
    "full_ft_k4": "Full Fine-Tuning (Unfrozen)",
    "scratch_k4": "Scratch Conditioned (K=4)",
}

ARM_COLORS = {
    "plain": "#7f7f7f",       # Gray
    "frozen_k4": "#2ca02c",    # Green
    "frozen_uni": "#17becf",   # Cyan
    "full_ft_k4": "#ff7f0e",   # Orange
    "scratch_k4": "#1f77b4",   # Blue
}

ARM_STYLES = {
    "plain": {"ls": "--", "marker": "o", "alpha": 0.85, "lw": 1.8},
    "frozen_k4": {"ls": "-", "marker": "s", "alpha": 0.95, "lw": 2.2},
    "frozen_uni": {"ls": ":", "marker": "^", "alpha": 0.85, "lw": 1.8},
    "full_ft_k4": {"ls": "-", "marker": "D", "alpha": 0.95, "lw": 2.0},
    "scratch_k4": {"ls": "-.", "marker": "v", "alpha": 0.85, "lw": 1.8},
}

def collect_cn2_data(peft_root: Path, master_root: Path, target_lr: str = "3e-4"):
    # (bb, arm, cn2) -> list of floats
    data = defaultdict(list)
    
    def process_dir(root: Path):
        for res_file in sorted(root.glob("**/eval/best/results.h5")):
            cfg_path = res_file.parents[2] / "config.json"
            if not cfg_path.is_file():
                continue
            stem = cfg_path.parent.name
            m_lr = re.search(r"lr_(3e-4|1e-3|3e-3)", stem)
            if not m_lr or m_lr.group(1) != target_lr:
                continue
            m_bb = re.search(r"coarse50_([a-z0-9_]+?)_(peft|film|adaln|plain)", stem)
            if not m_bb:
                continue
            bb = m_bb.group(1)
            
            if "peft_frozen_lct_k4" in stem:
                arm = "frozen_k4"
            elif "peft_frozen_lct_uniform" in stem:
                arm = "frozen_uni"
            elif "peft_full_ft_lct_k4" in stem:
                arm = "full_ft_k4"
            elif "plain_base" in stem:
                arm = "plain"
            elif "film_lct_k4" in stem or "adaln_lct_k4" in stem:
                arm = "scratch_k4"
            else:
                continue
                
            try:
                with h5py.File(res_file, "r") as f:
                    if "table" not in f:
                        continue
                    tbl = f["table"][:]
                    acc_rows = tbl[tbl["metric"] == b"accuracy"]
                    for r in acc_rows:
                        cn2 = float(r["cn2"])
                        ds = r["dataset"].decode()
                        if "study500" in ds or np.isnan(cn2):
                            continue
                        val = float(r["value"])
                        data[(bb, arm, float(f"{cn2:.2e}"))].append(val)
            except Exception as e:
                print(f"Warning reading {res_file}: {e}")

    process_dir(peft_root)
    process_dir(master_root)
    return data

def plot_all_backbones_cn2(data, cn2_list, out_png: Path, out_pdf: Path, lr_str: str = "3e-4"):
    fig, axes = plt.subplots(2, 4, figsize=(20, 9), sharex=True)
    axes = axes.flatten()

    for i, bb in enumerate(ORDER):
        ax = axes[i]
        for arm in ["plain", "frozen_k4", "frozen_uni", "full_ft_k4", "scratch_k4"]:
            means = []
            stds = []
            for c in cn2_list:
                vals = data.get((bb, arm, c), [])
                if vals:
                    means.append(np.mean(vals) * 100.0)
                    stds.append(np.std(vals) * 100.0)
                else:
                    means.append(np.nan)
                    stds.append(np.nan)
            
            means = np.array(means)
            stds = np.array(stds)
            valid = ~np.isnan(means)
            if not np.any(valid):
                continue

            x = np.array(cn2_list)[valid]
            y = means[valid]
            y_std = stds[valid]

            style = ARM_STYLES[arm]
            ax.plot(x, y, label=ARM_DISPLAY[arm], color=ARM_COLORS[arm],
                    linestyle=style["ls"], marker=style["marker"],
                    linewidth=style["lw"], alpha=style["alpha"], markersize=5)
            ax.fill_between(x, y - y_std, y + y_std, color=ARM_COLORS[arm], alpha=0.15)

        ax.set_xscale("log")
        ax.set_title(BACKBONE_DISPLAY[bb], fontsize=12, fontweight="bold")
        ax.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        
        # Adaptive y limits
        y_min = 20 if bb == "convnext" else (50 if bb in ("swin", "vit", "modal_projection") else 80)
        ax.set_ylim(y_min, 102)

    for ax in axes[4:]:
        ax.set_xlabel(r"Turbulence Strength $C_n^2$ (Log Scale)", fontsize=11, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, fontsize=11,
               bbox_to_anchor=(0.5, 0.98))
    fig.suptitle(rf"Performance Across 13 Physical Turbulence Scales ($\eta = {lr_str}$)",
                 fontsize=15, fontweight="bold", y=1.02)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved 8-panel Cn2 plot to {out_png} and {out_pdf}")

def plot_flagship_showcase_cn2(data, cn2_list, out_png: Path, out_pdf: Path, lr_str: str = "3e-4"):
    """Focused 2x2 comparison highlighting Swin, ViT, ConvNeXt, and ShuffleNet."""
    flagship_bbs = ["swin", "vit", "convnext", "shufflenet"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    axes = axes.flatten()

    for i, bb in enumerate(flagship_bbs):
        ax = axes[i]
        for arm in ["plain", "frozen_k4", "full_ft_k4", "scratch_k4"]:
            means = []
            stds = []
            for c in cn2_list:
                vals = data.get((bb, arm, c), [])
                if vals:
                    means.append(np.mean(vals) * 100.0)
                    stds.append(np.std(vals) * 100.0)
                else:
                    means.append(np.nan)
                    stds.append(np.nan)
            
            means = np.array(means)
            stds = np.array(stds)
            valid = ~np.isnan(means)
            if not np.any(valid):
                continue

            x = np.array(cn2_list)[valid]
            y = means[valid]
            y_std = stds[valid]

            style = ARM_STYLES[arm]
            ax.plot(x, y, label=ARM_DISPLAY[arm], color=ARM_COLORS[arm],
                    linestyle=style["ls"], marker=style["marker"],
                    linewidth=style["lw"] + 0.5, alpha=style["alpha"], markersize=6)
            ax.fill_between(x, y - y_std, y + y_std, color=ARM_COLORS[arm], alpha=0.18)

        ax.set_xscale("log")
        ax.set_title(f"{BACKBONE_DISPLAY[bb]} (PEFT Adaptation)", fontsize=13, fontweight="bold")
        ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.5)
        
        if bb == "convnext":
            ax.set_ylim(20, 102)
        elif bb in ("swin", "vit"):
            ax.set_ylim(55, 102)
        else:
            ax.set_ylim(85, 102)

    for ax in axes[2:]:
        ax.set_xlabel(r"Physical Turbulence Strength $C_n^2$ ($\text{m}^{-2/3}$)", fontsize=12, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, fontsize=11,
               bbox_to_anchor=(0.5, 0.98))
    fig.suptitle(rf"Modulation PEFT Channel Adaptation Across Turbulence Scales ($\eta = {lr_str}$)",
                 fontsize=15, fontweight="bold", y=1.02)

    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved flagship Cn2 showcase plot to {out_png} and {out_pdf}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--peft-dir", default="runs/modulation_peft_study")
    parser.add_argument("--master-dir", default="runs/master_unified_conditioning")
    parser.add_argument("--artifact-dir", default="/home/lzepedanunez_google_com/.gemini/antigravity/brain/dee0f751-3379-4d64-be3b-6172b8763589")
    parser.add_argument("--lr", default="3e-4")
    args = parser.parse_args()

    peft_root = Path(args.peft_dir)
    master_root = Path(args.master_dir)
    art_dir = Path(args.artifact_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    print(f"Collecting per-Cn2 data for LR={args.lr}...")
    data = collect_cn2_data(peft_root, master_root, target_lr=args.lr)

    cn2_set = set(k[2] for k in data.keys())
    cn2_list = sorted(list(cn2_set))
    print(f"Found {len(cn2_list)} turbulence levels: {cn2_list}")

    out_8p_png = art_dir / f"peft_turbulence_breakdown_8x1_lr_{args.lr}.png"
    out_8p_pdf = art_dir / f"peft_turbulence_breakdown_8x1_lr_{args.lr}.pdf"
    plot_all_backbones_cn2(data, cn2_list, out_8p_png, out_8p_pdf, lr_str=args.lr)

    out_4p_png = art_dir / f"peft_turbulence_showcase_flagship_lr_{args.lr}.png"
    out_4p_pdf = art_dir / f"peft_turbulence_showcase_flagship_lr_{args.lr}.pdf"
    plot_flagship_showcase_cn2(data, cn2_list, out_4p_png, out_4p_pdf, lr_str=args.lr)

    return 0

if __name__ == "__main__":
    main()
