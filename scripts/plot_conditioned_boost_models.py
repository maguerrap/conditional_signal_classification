#!/usr/bin/env python3
"""Plot multi-row comparison (Loss and Accuracy) of unconditional baseline vs.

conditioned models for the architectures where conditioning provided a
meaningful boost.

Excludes noisy Oracle curves for clarity and posterity.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import glob
import h5py
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# Candidate model definitions: (display_name, arch_key, cond_variant, cond_label, color)
ALL_BOOST_MODELS = [
  ("Hierarchical Transformer (Swin)", "swin", "adaln_zero", "AdaLN-Zero", "#8c564b"),
  ("Modern ConvNet (ConvNeXt)", "convnext", "film", "FiLM", "#d62728"),
  ("All-MLP Architecture (MLP-Mixer)", "mixer", "film", "FiLM", "#e377c2"),
  ("Vision Transformer (ViT)", "vit", "adaln_zero", "AdaLN-Zero", "#9467bd"),
  ("Residual ConvNet (ResNet-18)", "resnet", "film", "FiLM", "#2ca02c"),
]

# Complete set of all 8 architectures in the benchmark
ALL_8_MODELS = [
  ("Hierarchical Transformer (Swin)", "swin", "adaln_zero", "AdaLN-Zero", "#8c564b"),
  ("Modern ConvNet (ConvNeXt)", "convnext", "film", "FiLM", "#d62728"),
  ("Vision Transformer (ViT)", "vit", "adaln_zero", "AdaLN-Zero", "#9467bd"),
  ("All-MLP Architecture (MLP-Mixer)", "mixer", "film", "FiLM", "#e377c2"),
  ("Residual ConvNet (ResNet-18)", "resnet", "film", "FiLM", "#2ca02c"),
  ("Standard ConvNet (CNN)", "cnn", "film", "FiLM", "#1f77b4"),
  ("Efficient ConvNet (ShuffleNet-V2)", "shufflenet", "film", "FiLM", "#ff7f0e"),
  ("Physics-Informed (Modal Projection)", "modal_projection", "film", "FiLM", "#17becf"),
]


def load_metrics(root: Path, arch: str, cond: str) -> tuple[dict[float, list[float]], dict[float, list[float]]]:
  """Load per-Cn2 accuracy and NLL across available random seeds."""
  accs_by_cn2 = defaultdict(list)
  nlls_by_cn2 = defaultdict(list)

  pattern = str(root / arch / cond / "seed*" / "*" / "eval" / "best" / "results.h5")
  paths = sorted(glob.glob(pattern))
  for p in paths:
    with h5py.File(p, "r") as f:
      tbl = f["table"][:]
      for row in tbl:
        metric = row["metric"].decode() if isinstance(row["metric"], bytes) else row["metric"]
        ds = row["dataset"].decode() if isinstance(row["dataset"], bytes) else row["dataset"]
        if "all_cn2" in ds:
          continue
        cn2 = float(row["cn2"])
        val = float(row["value"])
        if metric == "accuracy":
          accs_by_cn2[cn2].append(val)
        elif metric == "nll":
          nlls_by_cn2[cn2].append(val)

  return accs_by_cn2, nlls_by_cn2


def compute_stats(data_dict: dict[float, list[float]]) -> tuple[list[float], np.ndarray, np.ndarray]:
  """Return sorted Cn2s, means, and standard deviations."""
  cn2s = sorted(data_dict.keys())
  means = np.array([np.mean(data_dict[k]) for k in cn2s])
  stds = np.array([np.std(data_dict[k]) if len(data_dict[k]) > 1 else 0.0 for k in cn2s])
  return cn2s, means, stds


def render_plot(
  models: list[tuple[str, str, str, str, str]],
  data_root: Path,
  out_prefix: Path,
  title: str,
):
  """Generate and save the publication-quality multi-row figure."""
  # Aesthetics
  plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10,
    "legend.framealpha": 0.92,
  })

  n_rows = len(models)
  row_height = 3.1 if n_rows > 5 else 3.25
  fig, axes = plt.subplots(n_rows, 2, figsize=(15, row_height * n_rows), dpi=300, sharex=True)
  if n_rows == 1:
    axes = np.expand_dims(axes, 0)

  c_uncond = "#2c3e50"  # Deep slate navy for unconditional baseline

  for i, (name, arch, cond, cond_label, color) in enumerate(models):
    ax_loss = axes[i, 0]
    ax_acc = axes[i, 1]

    # 1. Unconditional Baseline (plain)
    p_accs, p_nlls = load_metrics(data_root, arch, "plain")
    cn2s, p_loss_m, p_loss_s = compute_stats(p_nlls)
    _, p_acc_m, p_acc_s = compute_stats(p_accs)

    ax_loss.plot(
      cn2s, p_loss_m,
      label="Unconditional Baseline",
      color=c_uncond,
      linestyle="-",
      marker="o",
      markersize=5.5,
      linewidth=2.0,
      alpha=0.9,
    )
    ax_loss.fill_between(
      cn2s,
      np.maximum(1e-8, p_loss_m - p_loss_s),
      p_loss_m + p_loss_s,
      color=c_uncond,
      alpha=0.12,
    )

    ax_acc.plot(
      cn2s, p_acc_m,
      label="Unconditional Baseline",
      color=c_uncond,
      linestyle="-",
      marker="o",
      markersize=5.5,
      linewidth=2.0,
      alpha=0.9,
    )
    ax_acc.fill_between(cn2s, p_acc_m - p_acc_s, p_acc_m + p_acc_s, color=c_uncond, alpha=0.12)

    # 2. Conditioned Model
    c_accs, c_nlls = load_metrics(data_root, arch, cond)
    _, c_loss_m, c_loss_s = compute_stats(c_nlls)
    _, c_acc_m, c_acc_s = compute_stats(c_accs)

    ax_loss.plot(
      cn2s, c_loss_m,
      label=f"Conditioned ({cond_label})",
      color=color,
      linestyle="--",
      marker="s",
      markersize=5.5,
      linewidth=2.2,
      alpha=0.95,
    )
    ax_loss.fill_between(
      cn2s,
      np.maximum(1e-8, c_loss_m - c_loss_s),
      c_loss_m + c_loss_s,
      color=color,
      alpha=0.15,
    )

    ax_acc.plot(
      cn2s, c_acc_m,
      label=f"Conditioned ({cond_label})",
      color=color,
      linestyle="--",
      marker="s",
      markersize=5.5,
      linewidth=2.2,
      alpha=0.95,
    )
    ax_acc.fill_between(cn2s, c_acc_m - c_acc_s, c_acc_m + c_acc_s, color=color, alpha=0.15)

    # Compute quantitative badges
    mean_p_acc = np.mean(p_acc_m) * 100
    mean_c_acc = np.mean(c_acc_m) * 100
    delta_acc = mean_c_acc - mean_p_acc
    max_acc_gain = np.max(c_acc_m - p_acc_m) * 100

    # Badges
    acc_badge = f"Overall Acc: {mean_p_acc:.1f}% -> {mean_c_acc:.1f}% ({delta_acc:+.2f}%)\nMax Single-Cn2 Boost: {max_acc_gain:+.1f}%"
    if c_loss_m[0] <= p_loss_m[0]:
      low_nll_ratio = p_loss_m[0] / c_loss_m[0] if c_loss_m[0] > 0 else 1.0
      loss_badge = f"Low-Cn2 NLL: {p_loss_m[0]:.2e} -> {c_loss_m[0]:.2e} ({low_nll_ratio:.1f}x lower)"
    else:
      low_nll_ratio = c_loss_m[0] / p_loss_m[0] if p_loss_m[0] > 0 else 1.0
      loss_badge = f"Low-Cn2 NLL: {p_loss_m[0]:.2e} -> {c_loss_m[0]:.2e} ({low_nll_ratio:.1f}x higher)"

    # Style Left Panel (Test Loss)
    ax_loss.set_xscale("log")
    ax_loss.set_yscale("log")
    min_loss = min(float(np.min(p_loss_m)), float(np.min(c_loss_m)))
    max_loss = max(float(np.max(p_loss_m)), float(np.max(c_loss_m)))
    ax_loss.set_ylim(max(1e-6, min(1e-5, min_loss * 0.5)), max(6.0, max_loss * 1.5))
    ax_loss.set_ylabel(r"Test Loss $J(\theta) = \mathrm{NLL}$")
    ax_loss.set_title(f"{name} — Test Loss", fontweight="bold", loc="left")
    ax_loss.grid(True, which="major", linestyle="-", alpha=0.25, color="gray")
    ax_loss.grid(True, which="minor", linestyle=":", alpha=0.12, color="gray")
    ax_loss.legend(loc="upper left")
    ax_loss.text(
      0.98, 0.93, loss_badge, transform=ax_loss.transAxes,
      ha="right", va="top", fontsize=9.0, fontweight="medium",
      bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#ced4da", alpha=0.92),
    )

    # Style Right Panel (Accuracy)
    ax_acc.set_xscale("log")
    min_acc = min(float(np.min(p_acc_m)), float(np.min(c_acc_m)))
    ax_acc.set_ylim(min(0.28, min_acc - 0.05), 1.025)
    ax_acc.yaxis.set_major_formatter(ticker.PercentFormatter(1.0, decimals=0))
    ax_acc.set_ylabel("Top-1 Classification Accuracy")
    ax_acc.set_title(f"{name} — Top-1 Accuracy", fontweight="bold", loc="left")
    ax_acc.grid(True, which="major", linestyle="-", alpha=0.25, color="gray")
    ax_acc.grid(True, which="minor", linestyle=":", alpha=0.12, color="gray")
    ax_acc.legend(loc="lower left")
    ax_acc.text(
      0.98, 0.06, acc_badge, transform=ax_acc.transAxes,
      ha="right", va="bottom", fontsize=9.0, fontweight="medium",
      bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#ced4da", alpha=0.92),
    )

  # Bottom X labels
  axes[-1, 0].set_xlabel(r"Turbulence severity $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=12)
  axes[-1, 1].set_xlabel(r"Turbulence severity $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=12)

  fig.suptitle(title, fontsize=14.5, fontweight="bold", y=0.995)
  plt.tight_layout(rect=[0, 0.01, 1, 0.992])

  out_png = out_prefix.with_suffix(".png")
  out_pdf = out_prefix.with_suffix(".pdf")
  out_prefix.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_png, dpi=300, bbox_inches="tight")
  fig.savefig(out_pdf, bbox_inches="tight")
  plt.close(fig)
  print(f"Saved: {out_png}")
  print(f"Saved: {out_pdf}")


def main():
  default_data = (
    Path("runs/exhaustive_13cn2/exhaustive_13cn2/coarse50")
    if Path("runs/exhaustive_13cn2/exhaustive_13cn2/coarse50").exists()
    else Path("runs/exhaustive/exhaustive/coarse50")
  )
  parser = argparse.ArgumentParser(
    description="Plot unconditional vs. conditioned performance across model architectures."
  )
  parser.add_argument(
    "--data-root",
    type=Path,
    default=default_data,
    help="Root directory containing benchmark evaluation runs.",
  )
  parser.add_argument(
    "--out-dir",
    type=Path,
    default=Path("runs/exhaustive_13cn2/figures"),
    help="Directory to save output figures.",
  )
  args = parser.parse_args()

  top_figures = Path("figures")
  top_figures.mkdir(parents=True, exist_ok=True)
  args.out_dir.mkdir(parents=True, exist_ok=True)

  # 1. Primary 4-model configuration (Swin, ConvNeXt, MLP-Mixer, ViT)
  primary_models = [m for m in ALL_BOOST_MODELS if m[1] in ["swin", "convnext", "mixer", "vit"]]
  render_plot(
    primary_models,
    args.data_root,
    args.out_dir / "boost_models_unconditional_vs_conditioned",
    "13-Level Turbulence Grid: Architectures with Significant Conditioning Boost (50px)",
  )
  render_plot(
    primary_models,
    args.data_root,
    top_figures / "boost_models_unconditional_vs_conditioned",
    "13-Level Turbulence Grid: Architectures with Significant Conditioning Boost (50px)",
  )
  render_plot(
    primary_models,
    args.data_root,
    top_figures / "boost_models_unconditional_vs_conditioned_13cn2",
    "13-Level Turbulence Grid: Architectures with Significant Conditioning Boost (50px)",
  )

  # 2. 5-model configuration (including ResNet-18)
  all_5_models = ALL_BOOST_MODELS
  render_plot(
    all_5_models,
    args.data_root,
    args.out_dir / "boost_models_5archs_unconditional_vs_conditioned",
    "Architectures with Conditioning Boost (Including ResNet-18): Unconditional vs. Conditioned Performance",
  )
  render_plot(
    all_5_models,
    args.data_root,
    top_figures / "boost_models_5archs_unconditional_vs_conditioned",
    "Architectures with Conditioning Boost (Including ResNet-18): Unconditional vs. Conditioned Performance",
  )

  # 3. All 8 Models configuration (Full Exhaustive Suite)
  render_plot(
    ALL_8_MODELS,
    args.data_root,
    args.out_dir / "boost_models_all_archs_unconditional_vs_conditioned",
    "13-Level Turbulence Study: Unconditional Baseline vs. Conditioned Across All 8 Architectures",
  )
  render_plot(
    ALL_8_MODELS,
    args.data_root,
    top_figures / "boost_models_all_archs_unconditional_vs_conditioned",
    "13-Level Turbulence Study: Unconditional Baseline vs. Conditioned Across All 8 Architectures",
  )
  render_plot(
    ALL_8_MODELS,
    args.data_root,
    top_figures / "all_models_unconditional_vs_conditioned",
    "13-Level Turbulence Study: Unconditional Baseline vs. Conditioned Across All 8 Architectures",
  )
  render_plot(
    ALL_8_MODELS,
    args.data_root,
    args.out_dir / "all_models_unconditional_vs_conditioned",
    "13-Level Turbulence Study: Unconditional Baseline vs. Conditioned Across All 8 Architectures",
  )


if __name__ == "__main__":
  main()

