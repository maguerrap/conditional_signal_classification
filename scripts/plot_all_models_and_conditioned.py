#!/usr/bin/env python3
"""Plot test loss and accuracy vs Cn2 across all 8 model architectures

and their conditioned versions from the exhaustive benchmark.
"""

from collections import defaultdict
from pathlib import Path
import glob
import h5py
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


def load_all_metrics(arch: str, cond: str) -> tuple[dict[float, list[float]], dict[float, list[float]]]:
  """Extract per-Cn2 metrics across all seeds for a given architecture and conditioning."""
  accs_by_cn2 = defaultdict(list)
  nlls_by_cn2 = defaultdict(list)
  
  paths = glob.glob(f"runs/exhaustive/exhaustive/coarse50/{arch}/{cond}/seed*/*/eval/best/results.h5")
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
  out_dir = Path("figures")
  out_dir.mkdir(parents=True, exist_ok=True)

  # Configure typography & aesthetics
  plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.titlesize": 15,
  })

  # Architectural definitions: (Display Name, dir name, primary conditioning, color, marker)
  archs = [
    ("ResNet-18", "resnet", "film", "#2ca02c", "^"),
    ("ShuffleNet-V2", "shufflenet", "film", "#ff7f0e", "s"),
    ("CNN", "cnn", "film", "#1f77b4", "o"),
    ("MLP-Mixer", "mixer", "film", "#e377c2", "X"),
    ("ViT", "vit", "adaln_zero", "#9467bd", "v"),
    ("Swin", "swin", "adaln_zero", "#8c564b", "P"),
    ("ConvNeXt", "convnext", "film", "#d62728", "D"),
    ("Modal Projection", "modal_projection", "film", "#17becf", "<"),
  ]

  # =========================================================================
  # 1. Master 2-Panel Plot: All Models Plain vs Conditioned
  # =========================================================================
  fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

  for name, arch, cond, color, marker in archs:
    # Baseline
    p_accs, p_nlls = load_all_metrics(arch, "plain")
    cn2s, p_loss_m, p_loss_s = compute_stats(p_nlls)
    _, p_acc_m, p_acc_s = compute_stats(p_accs)

    # Conditioned
    c_accs, c_nlls = load_all_metrics(arch, cond)
    _, c_loss_m, c_loss_s = compute_stats(c_nlls)
    _, c_acc_m, c_acc_s = compute_stats(c_accs)

    cond_label = "AdaLN-0" if "adaln" in cond else "FiLM"

    # Plot on ax_loss
    ax_loss.plot(cn2s, p_loss_m, color=color, linestyle="-", marker=marker, markersize=5,
                 linewidth=1.8, alpha=0.85, label=f"{name} (Plain)")
    ax_loss.plot(cn2s, c_loss_m, color=color, linestyle="--", marker=marker, markersize=4.5,
                 linewidth=1.8, alpha=0.9, fillstyle="none", label=f"{name} ({cond_label})")
    ax_loss.fill_between(cn2s, p_loss_m - p_loss_s, p_loss_m + p_loss_s, color=color, alpha=0.1)
    ax_loss.fill_between(cn2s, c_loss_m - c_loss_s, c_loss_m + c_loss_s, color=color, alpha=0.1)

    # Plot on ax_acc
    ax_acc.plot(cn2s, p_acc_m, color=color, linestyle="-", marker=marker, markersize=5,
                linewidth=1.8, alpha=0.85, label=f"{name} (Plain)")
    ax_acc.plot(cn2s, c_acc_m, color=color, linestyle="--", marker=marker, markersize=4.5,
                linewidth=1.8, alpha=0.9, fillstyle="none", label=f"{name} ({cond_label})")
    ax_acc.fill_between(cn2s, p_acc_m - p_acc_s, p_acc_m + p_acc_s, color=color, alpha=0.1)
    ax_acc.fill_between(cn2s, c_acc_m - c_acc_s, c_acc_m + c_acc_s, color=color, alpha=0.1)

  # Style Loss Axis
  ax_loss.set_xscale("log")
  ax_loss.set_yscale("log")
  ax_loss.set_xlabel(r"Turbulence severity $C_n^2$ ($\mathrm{m}^{-2/3}$)")
  ax_loss.set_ylabel(r"Test Loss $J(\theta) = \mathrm{NLL}$")
  ax_loss.set_ylim(1e-5, 3.0)
  ax_loss.grid(True, which="major", linestyle="-", alpha=0.3, color="gray")
  ax_loss.grid(True, which="minor", linestyle=":", alpha=0.15, color="gray")
  ax_loss.set_title("Test Loss vs Turbulence Severity")

  # Style Acc Axis
  ax_acc.set_xscale("log")
  ax_acc.set_xlabel(r"Turbulence severity $C_n^2$ ($\mathrm{m}^{-2/3}$)")
  ax_acc.set_ylabel("Top-1 Classification Accuracy")
  ax_acc.set_ylim(0.55, 1.01)
  ax_acc.yaxis.set_major_formatter(ticker.PercentFormatter(1.0, decimals=0))
  ax_acc.grid(True, which="major", linestyle="-", alpha=0.3, color="gray")
  ax_acc.grid(True, which="minor", linestyle=":", alpha=0.15, color="gray")
  ax_acc.set_title("Classification Accuracy vs Turbulence Severity")

  # Separate clean legend with two columns
  handles, labels = ax_acc.get_legend_handles_labels()
  ax_acc.legend(handles, labels, loc="lower left", fontsize=8.5, ncol=2, framealpha=0.9)

  fig.suptitle("All Architectures: Unconditioned Baselines (Solid) vs. Conditioned Models (Dashed)", fontsize=14, y=0.98)
  plt.tight_layout()
  fig.savefig(out_dir / "all_models_plain_vs_conditioned.png", dpi=300, bbox_inches="tight")
  fig.savefig(out_dir / "all_models_plain_vs_conditioned.pdf", bbox_inches="tight")
  plt.close(fig)
  print(f"Saved {out_dir / 'all_models_plain_vs_conditioned.png'}")

  # =========================================================================
  # 2. Per-Architecture 8-Panel Grid (Accuracy)
  # =========================================================================
  fig, axes = plt.subplots(2, 4, figsize=(18, 9), dpi=300, sharex=True, sharey=True)
  axes = axes.flatten()

  for idx, (name, arch, cond, color, _) in enumerate(archs):
    ax = axes[idx]
    
    # 1. Plain
    p_accs, _ = load_all_metrics(arch, "plain")
    cn2s, p_m, p_s = compute_stats(p_accs)
    ax.plot(cn2s, p_m, label="Baseline (Plain)", color="black", linestyle="-", marker="o", markersize=4, linewidth=1.6)

    # 2. Conditioned (FiLM / AdaLN-Zero)
    c_accs, _ = load_all_metrics(arch, cond)
    _, c_m, c_s = compute_stats(c_accs)
    c_name = "AdaLN-Zero" if "adaln_zero" in cond else "FiLM"
    ax.plot(cn2s, c_m, label=f"Conditioned ({c_name})", color=color, linestyle="--", marker="s", markersize=4.5, linewidth=2.0)
    ax.fill_between(cn2s, c_m - c_s, c_m + c_s, color=color, alpha=0.15)

    # 3. HyperNet / Alt conditioning if available
    alt_cond = "hypernet_lora_r8" if arch in ["shufflenet", "convnext", "cnn"] else ("xattn" if arch == "vit" else None)
    if alt_cond:
      a_accs, _ = load_all_metrics(arch, alt_cond)
      if a_accs:
        _, a_m, _ = compute_stats(a_accs)
        a_name = "HyperNet LoRA" if "hypernet" in alt_cond else "Cross-Attn"
        ax.plot(cn2s, a_m, label=a_name, color="#e377c2" if alt_cond == "hypernet_lora_r8" else "#8c564b",
                linestyle=":", marker="^", markersize=4, linewidth=1.5)

    # 4. Oracle Cn2 (Theoretical Upper Bound)
    o_accs, _ = load_all_metrics(arch, "oracle_cn2")
    if o_accs:
      _, o_m, _ = compute_stats(o_accs)
      ax.plot(cn2s, o_m, label=r"Oracle $C_n^2$", color="#17becf", linestyle="-.", marker="d", markersize=4, linewidth=1.5)

    ax.set_xscale("log")
    ax.set_ylim(0.55, 1.01)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title(f"{name}", fontweight="bold", fontsize=12)
    ax.grid(True, which="major", linestyle="-", alpha=0.25)
    ax.grid(True, which="minor", linestyle=":", alpha=0.12)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.85)

    if idx >= 4:
      ax.set_xlabel(r"$C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=10)
    if idx % 4 == 0:
      ax.set_ylabel("Top-1 Accuracy", fontsize=10)

  fig.suptitle("Per-Architecture Classification Accuracy vs Turbulence Severity: Baseline vs. Conditioning Variants",
               fontsize=14, y=0.98)
  plt.tight_layout()
  fig.savefig(out_dir / "all_models_grid_accuracy.png", dpi=300, bbox_inches="tight")
  fig.savefig(out_dir / "all_models_grid_accuracy.pdf", bbox_inches="tight")
  plt.close(fig)
  print(f"Saved {out_dir / 'all_models_grid_accuracy.png'}")

  # =========================================================================
  # 3. Per-Architecture 8-Panel Grid (Test Loss / NLL)
  # =========================================================================
  fig, axes = plt.subplots(2, 4, figsize=(18, 9), dpi=300, sharex=True, sharey=True)
  axes = axes.flatten()

  for idx, (name, arch, cond, color, _) in enumerate(archs):
    ax = axes[idx]
    
    # 1. Plain
    _, p_nlls = load_all_metrics(arch, "plain")
    cn2s, p_m, p_s = compute_stats(p_nlls)
    ax.plot(cn2s, p_m, label="Baseline (Plain)", color="black", linestyle="-", marker="o", markersize=4, linewidth=1.6)

    # 2. Conditioned (FiLM / AdaLN-Zero)
    _, c_nlls = load_all_metrics(arch, cond)
    _, c_m, c_s = compute_stats(c_nlls)
    c_name = "AdaLN-Zero" if "adaln_zero" in cond else "FiLM"
    ax.plot(cn2s, c_m, label=f"Conditioned ({c_name})", color=color, linestyle="--", marker="s", markersize=4.5, linewidth=2.0)
    ax.fill_between(cn2s, c_m - c_s, c_m + c_s, color=color, alpha=0.15)

    # 3. HyperNet / Alt conditioning if available
    alt_cond = "hypernet_lora_r8" if arch in ["shufflenet", "convnext", "cnn"] else ("xattn" if arch == "vit" else None)
    if alt_cond:
      _, a_nlls = load_all_metrics(arch, alt_cond)
      if a_nlls:
        _, a_m, _ = compute_stats(a_nlls)
        a_name = "HyperNet LoRA" if "hypernet" in alt_cond else "Cross-Attn"
        ax.plot(cn2s, a_m, label=a_name, color="#e377c2" if alt_cond == "hypernet_lora_r8" else "#8c564b",
                linestyle=":", marker="^", markersize=4, linewidth=1.5)

    # 4. Oracle Cn2
    _, o_nlls = load_all_metrics(arch, "oracle_cn2")
    if o_nlls:
      _, o_m, _ = compute_stats(o_nlls)
      ax.plot(cn2s, o_m, label=r"Oracle $C_n^2$", color="#17becf", linestyle="-.", marker="d", markersize=4, linewidth=1.5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 4.0)
    ax.set_title(f"{name}", fontweight="bold", fontsize=12)
    ax.grid(True, which="major", linestyle="-", alpha=0.25)
    ax.grid(True, which="minor", linestyle=":", alpha=0.12)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.85)

    if idx >= 4:
      ax.set_xlabel(r"$C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=10)
    if idx % 4 == 0:
      ax.set_ylabel(r"Test Loss $J(\theta) = \mathrm{NLL}$", fontsize=10)

  fig.suptitle("Per-Architecture Test Loss vs Turbulence Severity: Baseline vs. Conditioning Variants",
               fontsize=14, y=0.98)
  plt.tight_layout()
  fig.savefig(out_dir / "all_models_grid_loss.png", dpi=300, bbox_inches="tight")
  fig.savefig(out_dir / "all_models_grid_loss.pdf", bbox_inches="tight")
  plt.close(fig)
  print(f"Saved {out_dir / 'all_models_grid_loss.png'}")


if __name__ == "__main__":
  main()
