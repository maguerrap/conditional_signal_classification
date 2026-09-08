#!/usr/bin/env python3
"""Generate a large multi-row figure where each row corresponds to one model architecture,

comparing unconditional baseline performance vs. conditioned performance across turbulence levels (Cn2).
"""

from collections import defaultdict
from pathlib import Path
import glob
import h5py
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


def load_all_metrics(root: Path, arch: str, cond: str) -> tuple[dict[float, list[float]], dict[float, list[float]]]:
  """Extract per-Cn2 metrics across all seeds for a given architecture and conditioning."""
  accs_by_cn2 = defaultdict(list)
  nlls_by_cn2 = defaultdict(list)
  
  paths = sorted(glob.glob(str(root / arch / cond / "seed*" / "*" / "eval" / "best" / "results.h5")))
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
  """Return sorted Cn2s, means, and stds."""
  cn2s = sorted(data_dict.keys())
  means = np.array([np.mean(data_dict[k]) for k in cn2s])
  stds = np.array([np.std(data_dict[k]) if len(data_dict[k]) > 1 else 0.0 for k in cn2s])
  return cn2s, means, stds


def main():
  default_data = (
    Path("runs/exhaustive_13cn2/exhaustive_13cn2/coarse50")
    if Path("runs/exhaustive_13cn2/exhaustive_13cn2/coarse50").exists()
    else Path("runs/exhaustive/exhaustive/coarse50")
  )
  out_dir = Path("figures")
  out_dir.mkdir(parents=True, exist_ok=True)
  runs_fig_dir = Path("runs/exhaustive_13cn2/figures")
  runs_fig_dir.mkdir(parents=True, exist_ok=True)

  # Configure typography & aesthetics
  plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
  })

  # Architectures in order of performance and families:
  # (Display Title, arch_key, primary_cond, cond_label, arch_color, has_hypernet)
  models = [
    ("ResNet-18 (Residual ConvNet)", "resnet", "film", "FiLM", "#2ca02c", False),
    ("ShuffleNet-V2 (Efficient ConvNet)", "shufflenet", "film", "FiLM", "#ff7f0e", True),
    ("CNN (Standard ConvNet)", "cnn", "film", "FiLM", "#1f77b4", False),
    ("MLP-Mixer (All-MLP Architecture)", "mixer", "film", "FiLM", "#e377c2", False),
    ("Vision Transformer (ViT)", "vit", "adaln_zero", "AdaLN-Zero", "#9467bd", False),
    ("Hierarchical Transformer (Swin)", "swin", "adaln_zero", "AdaLN-Zero", "#8c564b", False),
    ("ConvNeXt (Modern Depthwise ConvNet)", "convnext", "film", "FiLM", "#d62728", True),
    ("Modal Projection (Physics-Informed)", "modal_projection", "film", "FiLM", "#17becf", False),
  ]

  n_rows = len(models)
  fig, axes = plt.subplots(n_rows, 2, figsize=(15, 3.1 * n_rows), dpi=300, sharex=True)

  # Define palette for curves
  c_uncond = "#2c3e50"   # Deep slate navy for unconditional
  c_oracle = "#008080"   # Teal for oracle upper bound
  c_alt = "#8e44ad"      # Purple for HyperNet / Cross-Attn

  for i, (title, arch, cond, cond_label, cond_color, has_alt) in enumerate(models):
    ax_loss = axes[i, 0]
    ax_acc = axes[i, 1]

    # 1. Unconditional Baseline (plain)
    p_accs, p_nlls = load_all_metrics(default_data, arch, "plain")
    cn2s, p_loss_m, p_loss_s = compute_stats(p_nlls)
    _, p_acc_m, p_acc_s = compute_stats(p_accs)

    ax_loss.plot(cn2s, p_loss_m, label="Unconditional Baseline", color=c_uncond,
                 linestyle="-", marker="o", markersize=5, linewidth=2.0, alpha=0.9)
    ax_loss.fill_between(
      cn2s,
      np.maximum(1e-8, p_loss_m - p_loss_s),
      p_loss_m + p_loss_s,
      color=c_uncond,
      alpha=0.12,
    )

    ax_acc.plot(cn2s, p_acc_m, label="Unconditional Baseline", color=c_uncond,
                linestyle="-", marker="o", markersize=5, linewidth=2.0, alpha=0.9)
    ax_acc.fill_between(cn2s, p_acc_m - p_acc_s, p_acc_m + p_acc_s, color=c_uncond, alpha=0.12)

    # 2. Conditioned Model (FiLM / AdaLN-Zero)
    c_accs, c_nlls = load_all_metrics(default_data, arch, cond)
    _, c_loss_m, c_loss_s = compute_stats(c_nlls)
    _, c_acc_m, c_acc_s = compute_stats(c_accs)

    ax_loss.plot(cn2s, c_loss_m, label=f"Conditioned ({cond_label})", color=cond_color,
                 linestyle="--", marker="s", markersize=5, linewidth=2.2, alpha=0.95)
    ax_loss.fill_between(
      cn2s,
      np.maximum(1e-8, c_loss_m - c_loss_s),
      c_loss_m + c_loss_s,
      color=cond_color,
      alpha=0.15,
    )

    ax_acc.plot(cn2s, c_acc_m, label=f"Conditioned ({cond_label})", color=cond_color,
                linestyle="--", marker="s", markersize=5, linewidth=2.2, alpha=0.95)
    ax_acc.fill_between(cn2s, c_acc_m - c_acc_s, c_acc_m + c_acc_s, color=cond_color, alpha=0.15)

    # 3. Optional Alternative Conditioning (HyperNet LoRA / Cross-Attention)
    alt_cond = "hypernet_lora_r8" if has_alt else None
    if alt_cond:
      a_accs, a_nlls = load_all_metrics(default_data, arch, alt_cond)
      if a_accs:
        _, a_loss_m, _ = compute_stats(a_nlls)
        _, a_acc_m, _ = compute_stats(a_accs)
        ax_loss.plot(cn2s, a_loss_m, label="Conditioned (HyperNet LoRA)", color=c_alt,
                     linestyle=":", marker="^", markersize=4.5, linewidth=1.7, alpha=0.85)
        ax_acc.plot(cn2s, a_acc_m, label="Conditioned (HyperNet LoRA)", color=c_alt,
                    linestyle=":", marker="^", markersize=4.5, linewidth=1.7, alpha=0.85)

    # 4. Oracle Cn2 (Theoretical Upper Bound Ceiling)
    o_accs, o_nlls = load_all_metrics(default_data, arch, "oracle_cn2")
    if o_accs:
      _, o_loss_m, _ = compute_stats(o_nlls)
      _, o_acc_m, _ = compute_stats(o_accs)
      ax_loss.plot(cn2s, o_loss_m, label=r"Oracle $C_n^2$ Bound", color=c_oracle,
                   linestyle="-.", marker="d", markersize=4, linewidth=1.5, alpha=0.75)
      ax_acc.plot(cn2s, o_acc_m, label=r"Oracle $C_n^2$ Bound", color=c_oracle,
                  linestyle="-.", marker="d", markersize=4, linewidth=1.5, alpha=0.75)

    # Calculate overall delta for annotation badge
    mean_p_acc = np.mean(p_acc_m) * 100
    mean_c_acc = np.mean(c_acc_m) * 100
    delta_acc = mean_c_acc - mean_p_acc
    sign = "+" if delta_acc >= 0 else ""
    badge_text = f"Overall Acc: {mean_p_acc:.1f}% -> {mean_c_acc:.1f}% ({sign}{delta_acc:.2f}%)"

    # Style Left Panel (Test Loss)
    ax_loss.set_xscale("log")
    ax_loss.set_yscale("log")
    min_loss = min(float(np.min(p_loss_m)), float(np.min(c_loss_m)))
    max_loss = max(float(np.max(p_loss_m)), float(np.max(c_loss_m)))
    ax_loss.set_ylim(max(1e-6, min(1e-5, min_loss * 0.5)), max(6.0, max_loss * 1.5))
    ax_loss.set_ylabel(r"Test Loss $J(\theta)$", fontsize=11)
    ax_loss.set_title(f"{title} — Test Loss", fontweight="bold", loc="left")
    ax_loss.grid(True, which="major", linestyle="-", alpha=0.25, color="gray")
    ax_loss.grid(True, which="minor", linestyle=":", alpha=0.12, color="gray")
    ax_loss.legend(loc="upper left", framealpha=0.9, fontsize=9)

    # Style Right Panel (Accuracy)
    ax_acc.set_xscale("log")
    min_acc = min(float(np.min(p_acc_m)), float(np.min(c_acc_m)))
    ax_acc.set_ylim(min(0.28, min_acc - 0.05), 1.025)
    ax_acc.yaxis.set_major_formatter(ticker.PercentFormatter(1.0, decimals=0))
    ax_acc.set_ylabel("Top-1 Accuracy", fontsize=11)
    ax_acc.set_title(f"{title} — Accuracy", fontweight="bold", loc="left")
    ax_acc.grid(True, which="major", linestyle="-", alpha=0.25, color="gray")
    ax_acc.grid(True, which="minor", linestyle=":", alpha=0.12, color="gray")
    ax_acc.legend(loc="lower left", framealpha=0.9, fontsize=9)

    # Add summary text box in the right panel
    ax_acc.text(0.98, 0.05, badge_text, transform=ax_acc.transAxes,
                ha="right", va="bottom", fontsize=9.5, fontweight="semibold",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="lightgray", alpha=0.9))

  # Bottom X-labels
  axes[-1, 0].set_xlabel(r"Turbulence severity $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=12)
  axes[-1, 1].set_xlabel(r"Turbulence severity $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=12)

  fig.suptitle("Model Architecture Comparison: Unconditional Performance vs. Conditioned Performance across Turbulence Regimes",
               fontsize=15, fontweight="bold", y=0.995)
  plt.tight_layout(rect=[0, 0.01, 1, 0.992])

  for target_dir in [out_dir, runs_fig_dir]:
    out_png = target_dir / "all_models_rows_unconditional_vs_conditioned.png"
    out_pdf = target_dir / "all_models_rows_unconditional_vs_conditioned.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Successfully generated:\n  - {out_png}\n  - {out_pdf}")
  plt.close(fig)


if __name__ == "__main__":
  main()

