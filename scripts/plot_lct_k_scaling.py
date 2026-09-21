#!/usr/bin/env python3
"""Generate publication figures for LCT Pilot Scaling (K in {1, 2, 3, 4}).

Produces:
1. Accuracy vs Pilot Budget K across 8 architectures (mean ± 1 std across 5 seeds).
2. Per-Cn2 turbulence degradation curves across K in {1, 2, 3, 4}.
3. High-turbulence (peak Cn2 = 8.0e-8) scaling saturation analysis.
"""

from __future__ import annotations

import argparse
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

MODELS = [
    ("ResNet-18", "resnet", "#2ca02c"),
    ("ShuffleNet-V2", "shufflenet", "#ff7f0e"),
    ("CNN-6", "cnn", "#1f77b4"),
    ("MLP-Mixer", "mixer", "#e377c2"),
    ("ViT-Tiny", "vit", "#9467bd"),
    ("Swin-Tiny", "swin", "#8c564b"),
    ("ConvNeXt-Femto", "convnext", "#d62728"),
    ("Modal Projection", "modal_projection", "#17becf"),
]

LEARNING_RATES = ["lr_3e-4", "lr_1e-3", "lr_3e-3"]
PILOT_BUDGETS = [1, 2, 3, 4]
ARTIFACT_DIR = Path("/home/lzepedanunez_google_com/.gemini/antigravity/brain/dee0f751-3379-4d64-be3b-6172b8763589")


def load_lct_scaling_data(workdir: Path) -> dict[str, dict[str, dict[int, list[dict[str, Any]]]]]:
  """Load evaluated runs organized by [bb][lr][k] -> list of seed dicts."""
  root = workdir / "exhaustive_13cn2_lct_k_sweep" / "coarse50"
  data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

  if not root.exists():
    print(f"Warning: {root} does not exist yet.")
    return data

  runs = list(root.glob("**/eval/best/results.h5"))
  print(f"Loading {len(runs)} evaluated runs from {root}...")

  for r in runs:
    parts = r.parts
    idx = parts.index("coarse50")
    bb = parts[idx + 1]
    arm = parts[idx + 2]

    # Extract k from arm name e.g. film_lct_k2 -> 2
    k_val = None
    for k in (1, 2, 3, 4):
      if f"_k{k}" in arm:
        k_val = k
        break
    if k_val is None:
      continue

    lr = None
    seed = None
    for p in parts[idx + 3:]:
      if p.startswith("lr_"):
        lr = p
      elif p.startswith("seed"):
        seed = p

    if not lr or not seed:
      continue

    try:
      with h5py.File(r, "r") as f:
        mean_acc = float(f["aggregate"]["mean_accuracy"][()])
        auac = float(f["aggregate"]["auac"][()])
        cn2_acc = {}
        for row in f["table"][:]:
          m = row["metric"].decode() if isinstance(row["metric"], bytes) else row["metric"]
          ds = row["dataset"].decode() if isinstance(row["dataset"], bytes) else row["dataset"]
          if m == "accuracy" and "all_cn2" not in ds:
            cn2_acc[round(float(row["cn2"]), 12)] = float(row["value"])
    except Exception:
      continue

    data[bb][lr][k_val].append({
        "mean_acc": mean_acc,
        "auac": auac,
        "cn2_acc": cn2_acc,
        "seed": seed,
    })

  return data


def plot_accuracy_vs_k_grid(data: dict, out_dir: Path):
  """Plot 2x4 grid: Accuracy vs K (1, 2, 3, 4) for all 8 architectures across 3 LRs."""
  print("Generating Accuracy vs K grid...")
  fig, axes = plt.subplots(2, 4, figsize=(20, 10), dpi=300, sharey=False)
  axes = axes.flatten()

  lr_styles = {
      "lr_3e-4": (":", "^", "3e-4"),
      "lr_1e-3": ("-", "o", "1e-3 (Peak)"),
      "lr_3e-3": ("--", "s", "3e-3"),
  }

  for i, (title, bb, color) in enumerate(MODELS):
    ax = axes[i]
    for lr, (ls, marker, lr_lbl) in lr_styles.items():
      k_vals = []
      mean_accs = []
      std_accs = []

      for k in PILOT_BUDGETS:
        runs = data[bb][lr].get(k, [])
        if runs:
          accs = [r["mean_acc"] for r in runs]
          k_vals.append(k)
          mean_accs.append(np.mean(accs))
          std_accs.append(np.std(accs, ddof=1) if len(accs) > 1 else 0.0)

      if k_vals:
        k_arr = np.array(k_vals)
        m_arr = np.array(mean_accs)
        s_arr = np.array(std_accs)

        ax.plot(
            k_arr,
            m_arr,
            linestyle=ls,
            marker=marker,
            color=color,
            alpha=0.9 if "Peak" in lr_lbl else 0.6,
            linewidth=2.2 if "Peak" in lr_lbl else 1.5,
            markersize=6,
            label=f"$\eta = {lr_lbl}$",
        )
        ax.fill_between(
            k_arr,
            np.maximum(0, m_arr - s_arr),
            np.minimum(1, m_arr + s_arr),
            color=color,
            alpha=0.15 if "Peak" in lr_lbl else 0.08,
        )

    ax.set_title(f"{title} (LCT)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Number of Pilot Beams (K)", fontsize=10.5)
    ax.set_ylabel("Held-Out Test Accuracy", fontsize=10.5)
    ax.set_xticks(PILOT_BUDGETS)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=1))
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.9)

  fig.suptitle(
      r"$\mathbf{Lightweight\ Conditioning\ Transformer\ (LCT)\ Scaling:\ Test\ Accuracy\ vs.\ Pilot\ Budget\ K \in \{1, 2, 3, 4\}}$" "\n"
      r"(Mean $\pm 1\sigma$ across 5 Random Seeds on 13 Turbulence Levels)",
      fontsize=14,
      y=0.99,
  )
  plt.tight_layout(rect=[0, 0.01, 1, 0.96])

  out_png = out_dir / "lct_scaling_accuracy_vs_k.png"
  out_pdf = out_dir / "lct_scaling_accuracy_vs_k.pdf"
  plt.savefig(out_png, dpi=300, bbox_inches="tight")
  plt.savefig(out_pdf, dpi=300, bbox_inches="tight")
  plt.close(fig)
  print(f"Saved: {out_png} and {out_pdf}")


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--workdir",
      type=Path,
      default=Path("runs/exhaustive_13cn2_lct_k_scaling"),
  )
  parser.add_argument(
      "--out-dir",
      type=Path,
      default=Path("figures"),
  )
  args = parser.parse_args()

  args.out_dir.mkdir(parents=True, exist_ok=True)
  ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

  data = load_lct_scaling_data(args.workdir)
  if not data:
    print("No data available to plot yet.")
    return 0

  plot_accuracy_vs_k_grid(data, args.out_dir)

  for fname in ["lct_scaling_accuracy_vs_k.png", "lct_scaling_accuracy_vs_k.pdf"]:
    src = args.out_dir / fname
    if src.exists():
      shutil.copy2(src, ARTIFACT_DIR / fname)
      print(f"Copied {fname} to artifact directory")

  return 0


if __name__ == "__main__":
  main()
