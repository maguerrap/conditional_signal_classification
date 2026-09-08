#!/usr/bin/env python3
"""Plot test loss and accuracy vs Cn2 across all evaluated models from the exhaustive benchmark."""

from pathlib import Path
import glob
import h5py
import matplotlib.pyplot as plt
import numpy as np


def load_metrics(h5_path: str | Path) -> tuple[dict[float, float], dict[float, float]]:
  """Extract per-Cn2 (accuracy, nll) dicts from results.h5."""
  h5_path = Path(h5_path)
  with h5py.File(h5_path, "r") as f:
    tbl = f["table"][:]
    accs, nlls = {}, {}
    for row in tbl:
      metric = row["metric"].decode() if isinstance(row["metric"], bytes) else row["metric"]
      ds = row["dataset"].decode() if isinstance(row["dataset"], bytes) else row["dataset"]
      if "all_cn2" in ds:
        continue
      cn2 = float(row["cn2"])
      val = float(row["value"])
      if metric == "accuracy":
        accs[cn2] = val
      elif metric == "nll":
        nlls[cn2] = val
  return accs, nlls


def main():
  out_dir = Path("figures")
  out_dir.mkdir(parents=True, exist_ok=True)

  # Architecture definitions and distinct colors
  models = [
    ("CNN", "cnn", "#1f77b4", "o"),
    ("ShuffleNet-V2", "shufflenet", "#ff7f0e", "s"),
    ("ResNet-18", "resnet", "#2ca02c", "^"),
    ("ConvNeXt", "convnext", "#d62728", "D"),
    ("ViT", "vit", "#9467bd", "v"),
    ("Swin", "swin", "#8c564b", "P"),
    ("MLP-Mixer", "mixer", "#e377c2", "X"),
  ]

  # -------------------------------------------------------------------------
  # Figure A: Master 2-Panel Plot (Test Loss & Accuracy for all Baselines)
  # -------------------------------------------------------------------------
  fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

  for name, bb, color, marker in models:
    plain_paths = glob.glob(f"runs/exhaustive/exhaustive/coarse50/{bb}/plain/seed0/*/eval/best/results.h5")
    if not plain_paths:
      continue
    accs, nlls = load_metrics(plain_paths[0])
    cn2s = sorted(accs.keys())
    losses = [nlls[k] for k in cn2s]
    accuracies = [accs[k] for k in cn2s]

    ax_loss.plot(cn2s, losses, label=name, color=color, marker=marker, markersize=5.5, linewidth=1.8, alpha=0.9)
    ax_acc.plot(cn2s, accuracies, label=name, color=color, marker=marker, markersize=5.5, linewidth=1.8, alpha=0.9)

  ax_loss.set_xscale("log")
  ax_loss.set_yscale("log")
  ax_loss.set_xlabel(r"$C_n^2\ (\mathrm{m}^{-2/3})$", fontsize=12)
  ax_loss.set_ylabel("Loss (NLL)", fontsize=12)
  ax_loss.set_title("All Architectures - Test Loss vs Turbulence Severity", fontsize=13, fontweight="bold")
  ax_loss.grid(True, which="major", linestyle="-", linewidth=0.6, alpha=0.5)
  ax_loss.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.4)
  ax_loss.legend(frameon=True, fancybox=True, framealpha=0.9, loc="upper left", fontsize=10)
  ax_loss.set_ylim(1e-5, 2.0)

  ax_acc.set_xscale("log")
  ax_acc.set_xlabel(r"$C_n^2\ (\mathrm{m}^{-2/3})$", fontsize=12)
  ax_acc.set_ylabel("Top-1 Accuracy", fontsize=12)
  ax_acc.set_title("All Architectures - Test Accuracy vs Turbulence Severity", fontsize=13, fontweight="bold")
  ax_acc.grid(True, which="major", linestyle="-", linewidth=0.6, alpha=0.5)
  ax_acc.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.4)
  ax_acc.legend(frameon=True, fancybox=True, framealpha=0.9, loc="lower left", fontsize=10)
  ax_acc.set_ylim(0.70, 1.005)

  plt.tight_layout()
  fig.savefig(out_dir / "all_models_baselines_vs_cn2.png", bbox_inches="tight")
  fig.savefig(out_dir / "all_models_baselines_vs_cn2.pdf", bbox_inches="tight")
  print("Saved figures/all_models_baselines_vs_cn2.png and .pdf")
  plt.close(fig)

  # -------------------------------------------------------------------------
  # Figure B: 2x2 Grid comparing Baseline vs Conditional across all Architectures
  # -------------------------------------------------------------------------
  fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
  (ax_loss_base, ax_acc_base), (ax_loss_cond, ax_acc_cond) = axes

  for name, bb, color, marker in models:
    plain_paths = glob.glob(f"runs/exhaustive/exhaustive/coarse50/{bb}/plain/seed0/*/eval/best/results.h5")
    cond_paths = glob.glob(f"runs/exhaustive/exhaustive/coarse50/{bb}/film/seed0/*/eval/best/results.h5")
    if not cond_paths:
      cond_paths = glob.glob(f"runs/exhaustive/exhaustive/coarse50/{bb}/adaln_zero/seed0/*/eval/best/results.h5")

    if plain_paths:
      accs, nlls = load_metrics(plain_paths[0])
      cn2s = sorted(accs.keys())
      ax_loss_base.plot(cn2s, [nlls[k] for k in cn2s], label=name, color=color, marker=marker, markersize=5, linewidth=1.6)
      ax_acc_base.plot(cn2s, [accs[k] for k in cn2s], label=name, color=color, marker=marker, markersize=5, linewidth=1.6)

    if cond_paths:
      accs_c, nlls_c = load_metrics(cond_paths[0])
      cn2s_c = sorted(accs_c.keys())
      cond_name = f"{name} (FiLM)" if bb not in ("vit", "swin") else f"{name} (AdaLN-0)"
      ax_loss_cond.plot(cn2s_c, [nlls_c[k] for k in cn2s_c], label=cond_name, color=color, marker=marker, markersize=5, linewidth=1.6)
      ax_acc_cond.plot(cn2s_c, [accs_c[k] for k in cn2s_c], label=cond_name, color=color, marker=marker, markersize=5, linewidth=1.6)

  for ax in (ax_loss_base, ax_loss_cond):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$C_n^2\ (\mathrm{m}^{-2/3})$", fontsize=11)
    ax.set_ylabel("Loss (NLL)", fontsize=11)
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, alpha=0.5)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.4)
    ax.legend(frameon=True, fancybox=True, framealpha=0.9, loc="upper left", fontsize=9)
    ax.set_ylim(1e-5, 2.0)

  for ax in (ax_acc_base, ax_acc_cond):
    ax.set_xscale("log")
    ax.set_xlabel(r"$C_n^2\ (\mathrm{m}^{-2/3})$", fontsize=11)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, alpha=0.5)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.4)
    ax.legend(frameon=True, fancybox=True, framealpha=0.9, loc="lower left", fontsize=9)
    ax.set_ylim(0.70, 1.005)

  ax_loss_base.set_title("Unconditional Baselines - Test Loss", fontsize=12, fontweight="bold")
  ax_acc_base.set_title("Unconditional Baselines - Test Accuracy", fontsize=12, fontweight="bold")
  ax_loss_cond.set_title("Conditional Models - Test Loss", fontsize=12, fontweight="bold")
  ax_acc_cond.set_title("Conditional Models - Test Accuracy", fontsize=12, fontweight="bold")

  plt.tight_layout()
  fig.savefig(out_dir / "all_models_2x2_comparison_vs_cn2.png", bbox_inches="tight")
  fig.savefig(out_dir / "all_models_2x2_comparison_vs_cn2.pdf", bbox_inches="tight")
  print("Saved figures/all_models_2x2_comparison_vs_cn2.png and .pdf")
  plt.close(fig)


if __name__ == "__main__":
  main()

