#!/usr/bin/env python
"""Generate publication-quality table-grid plots of Test Accuracy vs Turbulence Level.

Grid: 8 rows (models) x 3 columns (learning rates: 3e-4, 1e-3, 3e-3).
Each panel displays the mean test accuracy across 5 seeds with shaded std bands.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WORKDIR = Path("runs/exhaustive_13cn2_pilots_sweep")
ARTIFACT_DIR = Path("/home/lzepedanunez_google_com/.gemini/antigravity/brain/4a7c94c1-61ff-483e-a9c0-5fdfe4610c0b")
FIG_DIR = ARTIFACT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = [
  ("resnet", "ResNet-18"),
  ("cnn", "Standard CNN"),
  ("shufflenet", "ShuffleNet"),
  ("convnext", "ConvNeXt"),
  ("mixer", "MLP-Mixer"),
  ("vit", "ViT (Transformer)"),
  ("swin", "Swin (Transformer)"),
  ("modal_projection", "ModalProjection (Physics)"),
]

LR_ORDER = ["lr_3e-4", "lr_1e-3", "lr_3e-3"]
LR_LABELS = {"lr_3e-4": r"$\eta = 3 \times 10^{-4}$", "lr_1e-3": r"$\eta = 1 \times 10^{-3}$", "lr_3e-3": r"$\eta = 3 \times 10^{-3}$"}

# Arm color and style palette
ARM_CONFIG = {
  "film_late": {"color": "#1f77b4", "ls": "-", "lw": 2.2, "label": "FiLM Late (Ours)"},
  "adaln_late": {"color": "#1f77b4", "ls": "-", "lw": 2.2, "label": "AdaLN Late (Ours)"},
  "film_all": {"color": "#d62728", "ls": "--", "lw": 1.8, "label": "FiLM All"},
  "adaln_all": {"color": "#d62728", "ls": "--", "lw": 1.8, "label": "AdaLN All"},
  "plain": {"color": "#2ca02c", "ls": "-.", "lw": 1.8, "label": "Plain Baseline ($K=0$)"},
  "oracle_cn2": {"color": "#9467bd", "ls": ":", "lw": 2.0, "label": r"$C_n^2$ Oracle Ceiling"},
  "diff_realization": {"color": "#8c564b", "ls": (0, (3, 1, 1, 1)), "lw": 1.6, "label": "Diff Realization (Control)"},
  "bn_adapt": {"color": "#ff7f0e", "ls": ":", "lw": 1.4, "label": "BN Adapt (Norm)"},
}


def load_data():
  data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
  cn2_grid = None

  for p in WORKDIR.rglob("eval/best/results.h5"):
    run_dir = p.parents[2]
    cfg_file = run_dir / "config.json"
    if not cfg_file.is_file():
      continue
    with open(cfg_file) as f:
      cfg = json.load(f)
    parts = cfg["name"].split("/")
    bb, arm, lr, seed = parts[2], parts[3], parts[4], int(parts[5].replace("seed", ""))

    with h5py.File(p, "r") as h:
      if cn2_grid is None:
        cn2_grid = np.array(h["meta/cn2"][:13])
      ds_names = [d.decode() for d in h["meta/dataset_names"][:13]]
      accs = [float(h[f"scalars/{d}/accuracy"][()]) for d in ds_names]
      data[bb][arm][lr].append(np.array(accs))

  return data, cn2_grid


def plot_master_grid(data, cn2_grid):
  nrows = len(MODEL_ORDER)
  ncols = len(LR_ORDER)

  fig, axes = plt.subplots(nrows, ncols, figsize=(18, 26), sharex=True, sharey=True)
  fig.subplots_adjust(hspace=0.22, wspace=0.12, top=0.94, bottom=0.05, left=0.07, right=0.98)

  fig.suptitle(
    r"Test Accuracy vs. Turbulence Level ($C_n^2$) Across Models and Learning Rates (Mean $\pm 1\sigma$ Band, 5 Seeds)",
    fontsize=16,
    fontweight="bold",
    y=0.97,
  )

  # Collect legend handles
  legend_handles = {}

  for row_idx, (model_key, model_title) in enumerate(MODEL_ORDER):
    for col_idx, lr_key in enumerate(LR_ORDER):
      ax = axes[row_idx, col_idx]

      # Draw arms
      for arm_key, cfg in ARM_CONFIG.items():
        if arm_key in data[model_key] and lr_key in data[model_key][arm_key]:
          runs = data[model_key][arm_key][lr_key]
          if not runs:
            continue
          arr = np.stack(runs, axis=0)  # (N_seeds, 13)
          mean_curve = np.mean(arr, axis=0)
          std_curve = np.std(arr, axis=0)

          line = ax.plot(
            cn2_grid,
            mean_curve,
            color=cfg["color"],
            linestyle=cfg["ls"],
            linewidth=cfg["lw"],
            label=cfg["label"],
          )[0]
          ax.fill_between(
            cn2_grid,
            np.clip(mean_curve - std_curve, 0.0, 1.0),
            np.clip(mean_curve + std_curve, 0.0, 1.0),
            color=cfg["color"],
            alpha=0.18,
          )
          if cfg["label"] not in legend_handles:
            legend_handles[cfg["label"]] = line

      ax.set_xscale("log")
      ax.set_ylim(-0.02, 1.04)
      ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.5)
      ax.tick_params(labelsize=10)

      # Column header on first row
      if row_idx == 0:
        ax.set_title(LR_LABELS[lr_key], fontsize=13, fontweight="bold", pad=8)

      # Row header on left
      if col_idx == 0:
        ax.set_ylabel(f"{model_title}\nAccuracy", fontsize=11, fontweight="bold")

      # X-axis label on bottom row
      if row_idx == nrows - 1:
        ax.set_xlabel(r"Turbulence $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=11)

  # Global legend at top
  fig.legend(
    legend_handles.values(),
    legend_handles.keys(),
    loc="upper center",
    bbox_to_anchor=(0.52, 0.958),
    ncol=4,
    fontsize=11,
    frameon=True,
    fancybox=True,
    shadow=True,
  )

  out_path = FIG_DIR / "all_models_turbulence_sweep_grid.png"
  plt.savefig(out_path, dpi=200)
  plt.close()
  print(f"Saved master grid to {out_path}")


def plot_individual_models(data, cn2_grid):
  for model_key, model_title in MODEL_ORDER:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    fig.suptitle(
      f"{model_title}: Test Accuracy vs. Turbulence Level ($C_n^2$) across Learning Rates",
      fontsize=14,
      fontweight="bold",
      y=1.02,
    )

    legend_handles = {}

    for col_idx, lr_key in enumerate(LR_ORDER):
      ax = axes[col_idx]
      for arm_key, cfg in ARM_CONFIG.items():
        if arm_key in data[model_key] and lr_key in data[model_key][arm_key]:
          runs = data[model_key][arm_key][lr_key]
          if not runs:
            continue
          arr = np.stack(runs, axis=0)
          mean_curve = np.mean(arr, axis=0)
          std_curve = np.std(arr, axis=0)

          line = ax.plot(
            cn2_grid,
            mean_curve,
            color=cfg["color"],
            linestyle=cfg["ls"],
            linewidth=cfg["lw"],
            label=cfg["label"],
          )[0]
          ax.fill_between(
            cn2_grid,
            np.clip(mean_curve - std_curve, 0.0, 1.0),
            np.clip(mean_curve + std_curve, 0.0, 1.0),
            color=cfg["color"],
            alpha=0.2,
          )
          if cfg["label"] not in legend_handles:
            legend_handles[cfg["label"]] = line

      ax.set_xscale("log")
      ax.set_ylim(0.25 if model_key != "bn_adapt" else -0.02, 1.03)
      ax.set_title(LR_LABELS[lr_key], fontsize=12, fontweight="bold")
      ax.set_xlabel(r"Turbulence Level $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=10)
      if col_idx == 0:
        ax.set_ylabel("Test Accuracy", fontsize=11, fontweight="bold")
      ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.5)

    fig.legend(
      legend_handles.values(),
      legend_handles.keys(),
      loc="upper center",
      bbox_to_anchor=(0.5, 0.94),
      ncol=len(legend_handles),
      fontsize=10,
      frameon=True,
    )
    plt.tight_layout()
    out_path = FIG_DIR / f"panel_{model_key}.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {model_key} panel to {out_path}")


def main():
  print("Loading dataset curves...")
  data, cn2_grid = load_data()
  print(f"Found turbulence grid with {len(cn2_grid)} points: {cn2_grid}")
  print("Generating master 8x3 grid plot...")
  plot_master_grid(data, cn2_grid)
  print("Generating individual model row plots...")
  plot_individual_models(data, cn2_grid)
  print("All plots generated successfully!")


if __name__ == "__main__":
  main()
