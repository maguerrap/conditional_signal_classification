#!/usr/bin/env python3
"""Generate Master 8x3 and 16:9 publication grids showing the Best Conditioning Scheme

For every entry in the grid, systematically picks the exact (K, conditioning scheme, encoder)
configuration that achieves the highest test accuracy across all sweeps.
Includes dedicated scaling for Swin-Tiny to prevent legend-curve collision.

Matches the exact aspect ratio, canvas dimensions (16x22 in, 4768x6516 px),
badge styling, fonts, and layout of grid_plain_vs_conditioned_8x3.png.
"""

from __future__ import annotations

import argparse
import json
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

# Canonical order of backbones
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
LR_LABELS = {
    "lr_3e-4": r"$\eta = 3 \times 10^{-4}$",
    "lr_1e-3": r"$\eta = 1 \times 10^{-3}$",
    "lr_3e-3": r"$\eta = 3 \times 10^{-3}$",
}

ARTIFACT_DIR = Path("/home/lzepedanunez_google_com/.gemini/antigravity/brain/dee0f751-3379-4d64-be3b-6172b8763589")


def parse_conditioning_config(cfg: dict[str, Any]) -> tuple[str, bool] | None:
  """Extract canonical descriptor (tag, is_lct) from experiment config."""
  cond = cfg.get("model", {}).get("conditioning", {})
  mech = cond.get("mechanism", "none")
  if mech in ("none", "oracle_cn2", "bn_adapt", "shuffled"):
    return None

  enc = "LCT" if cond.get("encoder") == "lct" else "CNN"
  is_lct = (enc == "LCT")
  k_max = cond.get("k_max", 1)
  k_train = cond.get("k_train", "fixed")
  k_str = f"K={k_max}" if k_train == "fixed" else "Adaptive K"
  stages = cond.get("stages")
  is_late = (stages == [-1] or stages == [-1,])

  if mech == "film":
    m_str = "FiLM Late" if is_late else "FiLM"
  elif mech in ("adaln", "adaln_zero"):
    m_str = "AdaLN Late" if is_late else "AdaLN"
  elif mech == "xattn":
    m_str = "1D-XAttn"
  elif mech == "xattn_rope":
    m_str = "2D-RoPE"
  elif mech == "channel_concat":
    m_str = "Concat"
  elif "lora" in mech:
    rank = cond.get("lora_rank", 8)
    m_str = f"LoRA (r={rank})"
  else:
    m_str = mech

  tag = f"{m_str}-{enc} ({k_str})"
  return tag, is_lct


def load_all_sweeps() -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, dict[str, dict[str, list[dict[str, Any]]]]]]:
  """Load evaluated runs from all completed sweeps.
  
  Returns:
    plain_data[bb][lr] -> list of run dicts
    cond_data[bb][lr][tag] -> list of run dicts (each containing acc, cn2_acc, is_lct, seed)
  """
  roots = [
      Path("runs/exhaustive_13cn2_lct_k_scaling/exhaustive_13cn2_lct_k_sweep/coarse50"),
      Path("runs/exhaustive_13cn2_lct_rope/exhaustive_13cn2_lct_rope_sweep/coarse50"),
      Path("runs/pilot_scaling_sweep/pilot_scaling_sweep/coarse50"),
      Path("runs/exhaustive_13cn2_lrsweep/coarse50"),
      Path("runs/exhaustive_13cn2_pilots_sweep/exhaustive_13cn2_pilots_sweep/coarse50"),
  ]

  plain_data = defaultdict(lambda: defaultdict(list))
  cond_data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

  total_files = 0
  for root in roots:
    if not root.exists():
      continue
    runs = list(root.glob("**/eval/best/results.h5"))
    print(f"Scanning {len(runs)} runs under {root}...")
    for r in runs:
      cfg_file = r.parent.parent.parent / "config.json"
      if not cfg_file.exists():
        continue
      try:
        with open(cfg_file) as f:
          cfg = json.load(f)
      except Exception:
        continue

      parts = r.parts
      idx = parts.index("coarse50")
      bb = parts[idx + 1]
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
          worst_acc = float(f["aggregate"]["worst_accuracy"][()])
          cn2_acc = {}
          for row in f["table"][:]:
            m = row["metric"].decode() if isinstance(row["metric"], bytes) else row["metric"]
            ds = row["dataset"].decode() if isinstance(row["dataset"], bytes) else row["dataset"]
            if m == "accuracy" and "all_cn2" not in ds:
              cn2_acc[round(float(row["cn2"]), 12)] = float(row["value"])
      except Exception:
        continue

      run_item = {
          "mean_acc": mean_acc,
          "auac": auac,
          "worst_acc": worst_acc,
          "cn2_acc": cn2_acc,
          "seed": seed,
      }

      cond = cfg.get("model", {}).get("conditioning", {})
      if cond.get("mechanism") == "none":
        plain_data[bb][lr].append(run_item)
      else:
        parsed = parse_conditioning_config(cfg)
        if parsed:
          tag, is_lct = parsed
          run_item["is_lct"] = is_lct
          cond_data[bb][lr][tag].append(run_item)

      total_files += 1

  print(f"Total evaluated runs indexed: {total_files}")
  return plain_data, cond_data


def compute_mean_std(runs: list[dict[str, Any]]) -> tuple[list[float], np.ndarray, np.ndarray, float]:
  """Compute cn2s, mean per-cn2 accuracy, std per-cn2 accuracy, and mean overall accuracy."""
  if not runs:
    return [], np.array([]), np.array([]), float("nan")

  all_cn2s = sorted(list(runs[0]["cn2_acc"].keys()))
  means = []
  stds = []
  overalls = [r["mean_acc"] for r in runs if not math.isnan(r["mean_acc"])]

  for c in all_cn2s:
    vals = [r["cn2_acc"][c] for r in runs if c in r["cn2_acc"]]
    means.append(np.mean(vals) if vals else float("nan"))
    stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)

  overall_mean = float(np.mean(overalls)) if overalls else float("nan")
  return all_cn2s, np.array(means), np.array(stds), overall_mean


def find_best_scheme_per_cell(
    plain_data: dict[str, dict[str, list[dict[str, Any]]]],
    cond_data: dict[str, dict[str, dict[str, list[dict[str, Any]]]]],
) -> dict[tuple[str, str], dict[str, Any]]:
  """Find the best performing (K, conditioning scheme) for each (arch, lr)."""
  best_map = {}
  for _, arch, _ in MODELS:
    for lr in LEARNING_RATES:
      p_runs = plain_data[arch].get(lr, [])
      _, _, _, p_ov = compute_mean_std(p_runs)

      best_tag = None
      best_ov = -1.0
      best_is_lct = False
      best_runs = []

      candidate_tags = cond_data[arch].get(lr, {})
      for tag, runs in candidate_tags.items():
        if not runs:
          continue
        _, _, _, ov = compute_mean_std(runs)
        if ov > best_ov:
          best_ov = ov
          best_tag = tag
          best_is_lct = runs[0].get("is_lct", False)
          best_runs = runs

      delta = (best_ov - p_ov) if (not math.isnan(best_ov) and not math.isnan(p_ov)) else float("nan")

      best_map[(arch, lr)] = {
          "best_tag": best_tag,
          "is_lct": best_is_lct,
          "best_ov": best_ov,
          "p_ov": p_ov,
          "delta": delta,
          "best_runs": best_runs,
          "plain_runs": p_runs,
      }
  return best_map


def plot_master_8x3_grid(
    plain_data: dict,
    cond_data: dict,
    best_map: dict,
    out_dir: Path,
    filename_prefix: str = "grid_master_best_conditioning",
):
  """Generate master 8x3 grid with dedicated headroom for Swin-Tiny."""
  print(f"Generating 8x3 Grid: {filename_prefix}_8x3.png ...")
  plt.rcParams.update({
      "font.family": "sans-serif",
      "font.size": 10,
      "axes.labelsize": 11,
      "axes.titlesize": 11,
      "xtick.labelsize": 9.0,
      "ytick.labelsize": 9.0,
      "legend.fontsize": 8.0,
      "figure.titlesize": 14.5,
  })

  n_rows = len(MODELS)
  n_cols = len(LEARNING_RATES)

  fig, axes = plt.subplots(
      n_rows,
      n_cols,
      figsize=(16.0, 2.75 * n_rows),
      dpi=300,
      sharex=True,
  )

  c_base = "#1f3a60"  # Deep navy slate for baseline

  for r, (title, arch, arch_color) in enumerate(MODELS):
    # Calculate dynamic range for this row across all 3 columns
    row_min_val, row_max_val = 1.0, 0.0
    cached = {}

    for c, lr in enumerate(LEARNING_RATES):
      cell_info = best_map[(arch, lr)]
      p_cn2s, p_m, p_s, p_ov = compute_mean_std(cell_info["plain_runs"])
      _, b_m, b_s, b_ov = compute_mean_std(cell_info["best_runs"])

      cached[(r, c)] = (p_cn2s, p_m, p_s, p_ov, b_m, b_s, b_ov, cell_info)

      for m, s in [(p_m, p_s), (b_m, b_s)]:
        if len(m) > 0:
          row_min_val = min(row_min_val, float(np.nanmin(m - s)))
          row_max_val = max(row_max_val, float(np.nanmax(m + s)))

    span = row_max_val - row_min_val
    margin = max(0.015, span * 0.08)

    if arch == "swin":
      # Dedicated scaling for Swin-Tiny: provide headroom so legend does NOT obstruct lines
      y_low = 0.38
      y_high = 1.15
    else:
      y_low = max(0.0, math.floor((row_min_val - margin) * 50) / 50)
      y_high = min(1.005, math.ceil((row_max_val + margin * 0.5) * 50) / 50)
      if y_high - y_low < 0.05:
        y_low = max(0.0, y_low - 0.02)
        y_high = min(1.0, y_high + 0.02)

    for c, lr in enumerate(LEARNING_RATES):
      ax = axes[r, c]
      (p_cn2s, p_m, p_s, p_ov, b_m, b_s, b_ov, cell_info) = cached[(r, c)]
      best_tag = cell_info["best_tag"]
      is_lct = cell_info["is_lct"]

      if len(p_cn2s) > 0:
        # 1. Plain Unconditional Baseline
        if len(p_m) > 0:
          ax.plot(
              p_cn2s,
              p_m,
              label=f"Plain ({p_ov*100:.1f}%)" if not math.isnan(p_ov) else "Plain",
              color=c_base,
              linestyle="--",
              marker="o",
              markersize=4.0,
              linewidth=1.8,
              alpha=0.9,
          )
          ax.fill_between(
              p_cn2s,
              np.maximum(0, p_m - p_s),
              np.minimum(1, p_m + p_s),
              color=c_base,
              alpha=0.13,
          )

        # 2. Best-Performing Conditioned Model (CNN or LCT)
        if len(b_m) > 0:
          cond_marker = "*" if is_lct else "s"
          cond_ms = 7.0 if is_lct else 4.5
          cond_lw = 2.4 if is_lct else 2.0
          ax.plot(
              p_cn2s,
              b_m,
              label=f"{best_tag} ({b_ov*100:.1f}%)" if not math.isnan(b_ov) else best_tag,
              color=arch_color,
              linestyle="-",
              marker=cond_marker,
              markersize=cond_ms,
              linewidth=cond_lw,
              alpha=0.95,
          )
          ax.fill_between(
              p_cn2s,
              np.maximum(0, b_m - b_s),
              np.minimum(1, b_m + b_s),
              color=arch_color,
              alpha=0.20,
          )

        # Delta Gain Badge
        if not math.isnan(b_ov) and not math.isnan(p_ov):
          delta = b_ov - p_ov
          delta_str = f"Δ = {delta*100:+.2f}%"
          badge_color = "#e6ffed" if delta > 0.0005 else ("#fff5f5" if delta < -0.005 else "#f6f8fa")
          badge_edge = "#2da44e" if delta > 0.0005 else ("#cf222e" if delta < -0.005 else "#d0d7de")
          text_color = "#1a7f37" if delta > 0.0005 else ("#a40e26" if delta < -0.005 else "#57606a")

          badge_y = 0.08 if arch == "swin" else (0.12 if (len(p_m) > 0 and p_m[0] > 0.8) else 0.70)
          lct_star = " ★" if is_lct else ""
          ax.text(
              0.04,
              badge_y,
              f"Plain: {p_ov*100:.1f}%\nBest: {best_tag}{lct_star}\n({b_ov*100:.1f}%, {delta_str})",
              transform=ax.transAxes,
              fontsize=8.2,
              verticalalignment="bottom",
              fontweight="bold",
              color=text_color,
              bbox=dict(boxstyle="round,pad=0.32", facecolor=badge_color, edgecolor=badge_edge, alpha=0.92),
          )

      ax.set_xscale("log")
      ax.set_ylim(y_low, y_high)

      if arch == "swin":
        ax.set_yticks([0.40, 0.60, 0.80, 1.00])
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0))
      else:
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0 if span > 0.15 else 1))

      ax.grid(True, which="major", linestyle="-", alpha=0.25, color="gray")
      ax.grid(True, which="minor", linestyle=":", alpha=0.12, color="gray")

      if r == 0:
        ax.set_title(f"{LR_LABELS[lr]}", fontsize=12.5, fontweight="bold", pad=10)

      if c == 0:
        ax.set_ylabel(f"{title}\nTest Accuracy", fontsize=10.5, fontweight="semibold")

      if r == n_rows - 1:
        ax.set_xlabel(r"Turbulence Strength $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=11)

      ax.legend(loc="upper right", framealpha=0.90, prop={"size": 7.6})

  fig.suptitle(
      r"Test Accuracy vs. Turbulence Severity $C_n^2$: Best (K, Conditioning) Scheme vs. Plain Baseline" "\n"
      r"(Optimal Scheme Selected per Backbone & Learning Rate; ★ = LCT Transformer Core; Shaded Bands = $\pm 1\sigma$ across Seeds)",
      fontsize=14.0,
      fontweight="bold",
      y=0.995,
  )
  plt.tight_layout(rect=[0, 0.01, 1, 0.985])

  out_file = out_dir / f"{filename_prefix}_8x3.png"
  pdf_file = out_dir / f"{filename_prefix}_8x3.pdf"
  plt.savefig(out_file, dpi=300, bbox_inches="tight")
  plt.savefig(pdf_file, dpi=300, bbox_inches="tight")
  plt.close(fig)
  print(f"Saved: {out_file} and {pdf_file}")


def plot_master_16x9_grid(
    plain_data: dict,
    cond_data: dict,
    best_map: dict,
    out_dir: Path,
    filename_prefix: str = "grid_master_best_conditioning",
):
  """Generate 4x6 widescreen layout with dedicated headroom for Swin-Tiny."""
  print(f"Generating 16:9 Widescreen Grid: {filename_prefix}_16x9.png ...")
  plt.rcParams.update({
      "font.family": "sans-serif",
      "font.size": 8.5,
      "axes.labelsize": 9.5,
      "axes.titlesize": 10.0,
      "xtick.labelsize": 8.0,
      "ytick.labelsize": 8.0,
      "legend.fontsize": 7.2,
  })

  fig, axes = plt.subplots(4, 6, figsize=(24.0, 13.5), dpi=300, sharex=True)
  c_base = "#1f3a60"

  for r in range(4):
    for block, arch_idx in enumerate([r, r + 4]):
      title, arch, arch_color = MODELS[arch_idx]

      row_min_val, row_max_val = 1.0, 0.0
      cached = []
      for c_lr, lr in enumerate(LEARNING_RATES):
        cell_info = best_map[(arch, lr)]
        p_cn2s, p_m, p_s, p_ov = compute_mean_std(cell_info["plain_runs"])
        _, b_m, b_s, b_ov = compute_mean_std(cell_info["best_runs"])
        cached.append((p_cn2s, p_m, p_s, p_ov, b_m, b_s, b_ov, cell_info))

        for m, s in [(p_m, p_s), (b_m, b_s)]:
          if len(m) > 0:
            row_min_val = min(row_min_val, float(np.nanmin(m - s)))
            row_max_val = max(row_max_val, float(np.nanmax(m + s)))

      span = row_max_val - row_min_val
      margin = max(0.02, span * 0.10)

      if arch == "swin":
        y_low = 0.38
        y_high = 1.15
      else:
        y_low = max(0.0, math.floor((row_min_val - margin) * 50) / 50)
        y_high = min(1.005, math.ceil((row_max_val + margin * 0.5) * 50) / 50)
        if y_high - y_low < 0.06:
          y_low = max(0.0, y_low - 0.02)
          y_high = min(1.0, y_high + 0.02)

      for c_lr, lr in enumerate(LEARNING_RATES):
        col_idx = block * 3 + c_lr
        ax = axes[r, col_idx]
        (p_cn2s, p_m, p_s, p_ov, b_m, b_s, b_ov, cell_info) = cached[c_lr]
        best_tag = cell_info["best_tag"]
        is_lct = cell_info["is_lct"]

        if len(p_cn2s) > 0:
          if len(p_m) > 0:
            ax.plot(
                p_cn2s,
                p_m,
                label=f"Plain ({p_ov*100:.1f}%)" if not math.isnan(p_ov) else "Plain",
                color=c_base,
                linestyle="--",
                marker="o",
                markersize=3.5,
                linewidth=1.6,
                alpha=0.9,
            )
            ax.fill_between(p_cn2s, np.maximum(0, p_m - p_s), np.minimum(1, p_m + p_s), color=c_base, alpha=0.14)

          if len(b_m) > 0:
            cond_marker = "*" if is_lct else "s"
            cond_ms = 5.5 if is_lct else 3.8
            cond_lw = 2.2 if is_lct else 1.8
            ax.plot(
                p_cn2s,
                b_m,
                label=f"{best_tag} ({b_ov*100:.1f}%)" if not math.isnan(b_ov) else best_tag,
                color=arch_color,
                linestyle="-",
                marker=cond_marker,
                markersize=cond_ms,
                linewidth=cond_lw,
            )
            ax.fill_between(p_cn2s, np.maximum(0, b_m - b_s), np.minimum(1, b_m + b_s), color=arch_color, alpha=0.22)

          if not math.isnan(p_ov) and not math.isnan(b_ov):
            delta = (b_ov - p_ov) * 100.0
            sign = "+" if delta >= 0 else ""
            badge_color = "#1b5e20" if delta > 0.05 else ("#b71c1c" if delta < -0.05 else "#424242")
            badge_bg = "#e8f5e9" if delta > 0.05 else ("#ffebee" if delta < -0.05 else "#f5f5f5")
            badge_text = f"$\\Delta$ = {sign}{delta:.2f}%"
            badge_y = 0.08 if arch == "swin" else 0.15
            ax.text(
                0.04,
                badge_y,
                badge_text,
                transform=ax.transAxes,
                fontsize=8.2,
                fontweight="bold",
                color=badge_color,
                bbox=dict(boxstyle="round,pad=0.25", facecolor=badge_bg, edgecolor=badge_color, alpha=0.95, linewidth=1.0),
            )

        ax.set_xscale("log")
        ax.set_ylim(y_low, y_high)

        if arch == "swin":
          ax.set_yticks([0.40, 0.60, 0.80, 1.00])
          ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0))
        else:
          ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=0 if span > 0.15 else 1))

        ax.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.5)
        ax.grid(True, which="minor", linestyle=":", linewidth=0.3, alpha=0.25)

        if r == 0:
          ax.set_title(f"{LR_LABELS[lr]}", fontsize=11, fontweight="bold", pad=6)

        if c_lr == 0:
          ax.set_ylabel(f"{title}\nAccuracy", fontsize=9.0, fontweight="bold")

        if r == 3:
          ax.set_xlabel(r"$C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=9.5, fontweight="bold")

        ax.legend(loc="upper right", framealpha=0.90, edgecolor="#cccccc")

  fig.suptitle(
      r"$\mathbf{Best\ (K,\ Conditioning)\ Scheme\ (CNN\ or\ LCT)\ vs.\ Plain\ Baseline\ (16:9\ Widescreen\ View)}$",
      fontsize=14.5,
      y=0.995,
  )
  plt.tight_layout(rect=[0, 0, 1, 0.98])

  out_file = out_dir / f"{filename_prefix}_16x9.png"
  pdf_file = out_dir / f"{filename_prefix}_16x9.pdf"
  plt.savefig(out_file, dpi=300, bbox_inches="tight")
  plt.savefig(pdf_file, dpi=300, bbox_inches="tight")
  plt.close(fig)
  print(f"Saved: {out_file} and {pdf_file}")


def main():
  parser = argparse.ArgumentParser(description="Generate master 8x3 grid of best conditioning schemes.")
  parser.add_argument(
      "--out-dir",
      type=Path,
      default=Path("figures"),
      help="Directory to save figures",
  )
  args = parser.parse_args()

  out_dir: Path = args.out_dir
  out_dir.mkdir(parents=True, exist_ok=True)
  ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

  # 1. Load data from ALL sweeps
  plain_data, cond_data = load_all_sweeps()

  # 2. Find best scheme per cell across either CNN or LCT
  best_map = find_best_scheme_per_cell(plain_data, cond_data)

  print("\n=== SELECTED BEST SCHEMES PER CELL ===")
  for title, arch, _ in MODELS:
    print(f"\n{title}:")
    for lr in LEARNING_RATES:
      info = best_map[(arch, lr)]
      star = " [LCT ★]" if info["is_lct"] else " [CNN]"
      print(f"  {lr}: Best = {info['best_tag']:28s}{star} | Acc = {info['best_ov']*100:.2f}% | Plain = {info['p_ov']*100:.2f}% | Δ = {info['delta']*100:+.2f}%")

  # 3. Generate Master Best Conditioning Grids
  plot_master_8x3_grid(plain_data, cond_data, best_map, out_dir, filename_prefix="grid_master_best_conditioning")
  plot_master_16x9_grid(plain_data, cond_data, best_map, out_dir, filename_prefix="grid_master_best_conditioning")

  # Copy to artifact directory
  for fname in [
      "grid_master_best_conditioning_8x3.png",
      "grid_master_best_conditioning_8x3.pdf",
      "grid_master_best_conditioning_16x9.png",
      "grid_master_best_conditioning_16x9.pdf",
  ]:
    src = out_dir / fname
    if src.is_file():
      shutil.copy2(src, ARTIFACT_DIR / fname)
      print(f"Copied {fname} to artifact directory")

  print("\nMaster best conditioning grids successfully generated!")


if __name__ == "__main__":
  main()
