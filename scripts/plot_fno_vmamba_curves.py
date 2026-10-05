#!/usr/bin/env python3
"""Plot performance curves comparing FNO and VMamba against established backbones across all 13 turbulence levels.

Generates:
- figures/new_architectures_and_experiments/fno_vmamba_evaluation_curves.png
- figures/new_architectures_and_experiments/fno_vmamba_evaluation_curves.pdf
- results/fno_vmamba_test_metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import shutil

import sys
sys.path.insert(0, ".")
from csc.cn2 import CN2_GRID
from scripts.plot_hero_master_grid import MODELS, collect_hero_data, extract_best_models


def extract_h5_cn2_acc(path: Path) -> dict[float, float]:
  with h5py.File(path, "r") as f:
    ds = f["datasets/lg15/res500_bin1/test/all_cn2"]
    log_cn2 = ds["log_cn2"][:]
    pred = ds["pred"][:]
    targets = ds["targets"][:]

    unique_log_cn2 = np.unique(log_cn2)
    cn2_acc = {}
    for lcn2 in unique_log_cn2:
      mask = log_cn2 == lcn2
      raw_val = float(10**lcn2)
      # Match to exact CN2_GRID float
      cn2 = min(CN2_GRID, key=lambda target: abs(target - raw_val))
      acc = float(np.mean(pred[mask] == targets[mask]))
      cn2_acc[cn2] = acc
  return cn2_acc


def main():
  fig_dir = Path("figures/new_architectures_and_experiments")
  fig_dir.mkdir(parents=True, exist_ok=True)
  res_dir = Path("results")
  res_dir.mkdir(parents=True, exist_ok=True)

  # 1. Load FNO and VMamba results
  fno_base_h5 = Path("runs/fno_vmamba_study/fno_baseline/20261005-004729-223709df/eval/best/predictions.h5")
  fno_film_h5 = Path("runs/fno_vmamba_study/fno_film_k4/20261005-004736-4b3224cc/eval/best_k4/predictions.h5")
  vmamba_base_h5 = Path("runs/fno_vmamba_study/vmamba_baseline/20261005-004742-2966db64/eval/best/predictions.h5")
  vmamba_adaln_h5 = Path("runs/fno_vmamba_study/vmamba_adaln_k4/20261005-004749-daaac766/eval/best_k4/predictions.h5")

  fno_base_acc = extract_h5_cn2_acc(fno_base_h5)
  fno_film_acc = extract_h5_cn2_acc(fno_film_h5)
  vmamba_base_acc = extract_h5_cn2_acc(vmamba_base_h5)
  vmamba_adaln_acc = extract_h5_cn2_acc(vmamba_adaln_h5)

  # 2. Load hero benchmark data for comparison backbones
  hero_data = collect_hero_data([
    Path("runs/master_unified_conditioning"),
    Path("runs/modulation_peft_study"),
  ])
  best = extract_best_models(hero_data)

  # Collect metrics json
  cn2_list = sorted(list(fno_base_acc.keys()))

  metrics = {
    "fno_baseline": {
      "params": 1340751,
      "overall_acc": float(np.mean(list(fno_base_acc.values()))),
      "cn2_acc": fno_base_acc,
    },
    "fno_film_k4": {
      "params": 1440015,
      "overall_acc": float(np.mean(list(fno_film_acc.values()))),
      "cn2_acc": fno_film_acc,
    },
    "vmamba_baseline": {
      "params": 221455,
      "overall_acc": float(np.mean(list(vmamba_base_acc.values()))),
      "cn2_acc": vmamba_base_acc,
    },
    "vmamba_adaln_k4": {
      "params": 321295,
      "overall_acc": float(np.mean(list(vmamba_adaln_acc.values()))),
      "cn2_acc": vmamba_adaln_acc,
    },
  }

  with open(res_dir / "fno_vmamba_test_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
  print(f"Saved test metrics to {res_dir / 'fno_vmamba_test_metrics.json'}")

  # 3. Create publication-quality figure
  plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
  })

  fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300, sharey=True)

  # Panel A: Fourier Neural Operator (Physics-Informed Operator) vs Convolutions
  ax = axes[0]
  # ResNet Plain & Cond
  res_p = [best["resnet"]["plain_base"][2][0]["cn2_acc"][c] for c in cn2_list]
  res_c = [best["resnet"]["conditioned"][3][0]["cn2_acc"][c] for c in cn2_list]
  ax.plot(cn2_list, [y * 100 for y in res_p], "--", color="#2ca02c", alpha=0.6, label="ResNet-18 Plain (11.4M)")
  ax.plot(cn2_list, [y * 100 for y in res_c], "-", color="#2ca02c", lw=1.8, label="ResNet-18 LCT (11.8M)")

  # ConvNeXt Plain & Cond
  cnx_p = [best["convnext"]["plain_base"][2][0]["cn2_acc"][c] for c in cn2_list]
  cnx_c = [best["convnext"]["conditioned"][3][0]["cn2_acc"][c] for c in cn2_list]
  ax.plot(cn2_list, [y * 100 for y in cnx_p], "--", color="#9467bd", alpha=0.6, label="ConvNeXt-T Plain (28.2M)")
  ax.plot(cn2_list, [y * 100 for y in cnx_c], "-", color="#9467bd", lw=1.8, label="ConvNeXt-T FiLM (28.3M)")

  # FNO Baseline & FiLM
  fno_p = [fno_base_acc[c] for c in cn2_list]
  fno_c = [fno_film_acc[c] for c in cn2_list]
  ax.plot(cn2_list, [y * 100 for y in fno_p], "--o", color="#d62728", lw=2.2, ms=5, label="FNO-2D Plain (1.34M, 10x smaller)")
  ax.plot(cn2_list, [y * 100 for y in fno_c], "-s", color="#b2182b", lw=2.5, ms=5, label="FNO-2D FiLM (1.44M, K=4)")

  ax.set_xscale("log")
  ax.set_xlabel(r"Refractive Index Structure Constant $C_n^2$ ($\mathrm{m}^{-2/3}$)")
  ax.set_ylabel("Classification Accuracy (%)")
  ax.set_title(r"(a) Fourier Neural Operator vs Convolutional Baselines", fontweight="bold")
  ax.grid(True, which="both", ls=":", alpha=0.5)
  ax.legend(loc="lower left", framealpha=0.92)
  ax.set_ylim(78, 101)

  # Panel B: Vision Mamba (Linear SSM) vs Attention & Patch Transformers
  ax = axes[1]
  # ViT Plain & Cond
  vit_p = [best["vit"]["plain_base"][2][0]["cn2_acc"][c] for c in cn2_list]
  vit_c = [best["vit"]["conditioned"][3][0]["cn2_acc"][c] for c in cn2_list]
  ax.plot(cn2_list, [y * 100 for y in vit_p], "--", color="#8c564b", alpha=0.6, label="ViT-Tiny Plain (5.7M)")
  ax.plot(cn2_list, [y * 100 for y in vit_c], "-", color="#8c564b", lw=1.8, label="ViT-Tiny Cross-Attn (5.8M)")

  # Swin Plain & Cond
  swin_p = [best["swin"]["plain_base"][2][0]["cn2_acc"][c] for c in cn2_list]
  swin_c = [best["swin"]["conditioned"][3][0]["cn2_acc"][c] for c in cn2_list]
  ax.plot(cn2_list, [y * 100 for y in swin_p], "--", color="#e377c2", alpha=0.6, label="Swin-Tiny Plain (28.3M)")
  ax.plot(cn2_list, [y * 100 for y in swin_c], "-", color="#e377c2", lw=1.8, label="Swin-Tiny AdaLN (28.3M)")

  # VMamba Baseline & AdaLN
  vm_p = [vmamba_base_acc[c] for c in cn2_list]
  vm_c = [vmamba_adaln_acc[c] for c in cn2_list]
  ax.plot(cn2_list, [y * 100 for y in vm_p], "--o", color="#1f77b4", lw=2.2, ms=5, label="VMamba Plain (0.22M, 50x smaller!)")
  ax.plot(cn2_list, [y * 100 for y in vm_c], "-s", color="#08519c", lw=2.5, ms=5, label="VMamba AdaLN (0.32M, K=4)")

  # Swin collapse annotation
  ax.annotate(
    "Swin Plain drops to 65.0%",
    xy=(6.0e-8, 78.2),
    xytext=(1.2e-8, 80.0),
    arrowprops=dict(arrowstyle="->", color="#e377c2", lw=1.2),
    fontsize=8.5,
    color="#e377c2",
    fontweight="bold",
  )

  ax.set_xscale("log")
  ax.set_xlabel(r"Refractive Index Structure Constant $C_n^2$ ($\mathrm{m}^{-2/3}$)")
  ax.set_title(r"(b) Vision Mamba (Linear $\mathcal{O}(N)$ SSM) vs Vision Transformers", fontweight="bold")
  ax.grid(True, which="both", ls=":", alpha=0.5)
  ax.legend(loc="lower left", framealpha=0.92)

  fig.tight_layout()

  out_png = fig_dir / "fno_vmamba_evaluation_curves.png"
  out_pdf = fig_dir / "fno_vmamba_evaluation_curves.pdf"
  fig.savefig(out_png, dpi=300, bbox_inches="tight")
  fig.savefig(out_pdf, bbox_inches="tight")
  plt.close(fig)
  print(f"Generated figures: {out_png} and {out_pdf}")

  # Mirror to artifacts directory
  art_dir = Path("/home/lzepedanunez_google_com/.gemini/antigravity/brain/dee0f751-3379-4d64-be3b-6172b8763589")
  if art_dir.exists():
    shutil.copy2(out_png, art_dir / "fno_vmamba_evaluation_curves.png")
    shutil.copy2(out_pdf, art_dir / "fno_vmamba_evaluation_curves.pdf")
    print(f"Mirrored figures to {art_dir}")


if __name__ == "__main__":
  main()
