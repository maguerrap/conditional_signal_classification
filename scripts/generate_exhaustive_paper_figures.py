#!/usr/bin/env python3
"""Generate publication-quality figures matching Figures 1-4 of the paper draft

using the existing exhaustive benchmark results (runs/exhaustive/exhaustive/coarse50/).
"""

from pathlib import Path
import h5py
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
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


def plot_comparison_figure(
  curves: list[dict],
  title_prefix: str,
  out_prefix: str,
  y_acc_lim: tuple[float, float] = (0.91, 1.005),
  y_loss_lim: tuple[float, float] = (1e-6, 1.0),
):
  """Plot 2-panel figure matching the paper draft layout and styling."""
  fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)

  # Configure font and aesthetic parameters
  plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
  })

  # --- Left Panel: Test Loss ---
  for c in curves:
    cn2s = sorted(c["nll"].keys())
    losses = [c["nll"][k] for k in cn2s]
    ax_loss.plot(
      cn2s,
      losses,
      label=c["label"],
      color=c["color"],
      marker=c.get("marker", "o"),
      markersize=c.get("markersize", 6),
      linewidth=c.get("linewidth", 1.8),
      linestyle=c.get("linestyle", "-"),
      alpha=0.9,
    )

  ax_loss.set_xscale("log")
  ax_loss.set_yscale("log")
  ax_loss.set_xlabel(r"$C_n^2\ (\mathrm{m}^{-2/3})$", fontsize=12)
  ax_loss.set_ylabel("Loss", fontsize=12)
  ax_loss.set_title(f"{title_prefix} Comparison - Test Loss", fontsize=13, fontweight="bold")
  ax_loss.grid(True, which="major", linestyle="-", linewidth=0.6, alpha=0.5)
  ax_loss.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.4)
  ax_loss.legend(frameon=True, fancybox=True, framealpha=0.9, loc="upper left")
  if y_loss_lim:
    ax_loss.set_ylim(y_loss_lim)

  # --- Right Panel: Test Accuracy ---
  for c in curves:
    cn2s = sorted(c["accuracy"].keys())
    accs = [c["accuracy"][k] for k in cn2s]
    ax_acc.plot(
      cn2s,
      accs,
      label=c["label"],
      color=c["color"],
      marker=c.get("marker", "o"),
      markersize=c.get("markersize", 6),
      linewidth=c.get("linewidth", 1.8),
      linestyle=c.get("linestyle", "-"),
      alpha=0.9,
    )

  ax_acc.set_xscale("log")
  ax_acc.set_xlabel(r"$C_n^2\ (\mathrm{m}^{-2/3})$", fontsize=12)
  ax_acc.set_ylabel("Accuracy", fontsize=12)
  ax_acc.set_title(f"{title_prefix} Comparison - Test Accuracy", fontsize=13, fontweight="bold")
  ax_acc.grid(True, which="major", linestyle="-", linewidth=0.6, alpha=0.5)
  ax_acc.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.4)
  ax_acc.legend(frameon=True, fancybox=True, framealpha=0.9, loc="lower left")
  if y_acc_lim:
    ax_acc.set_ylim(y_acc_lim)

  plt.tight_layout()
  out_dir = Path("figures")
  out_dir.mkdir(parents=True, exist_ok=True)
  
  png_path = out_dir / f"{out_prefix}.png"
  pdf_path = out_dir / f"{out_prefix}.pdf"
  fig.savefig(png_path, bbox_inches="tight")
  fig.savefig(pdf_path, bbox_inches="tight")
  print(f"Saved: {png_path}")
  print(f"Saved: {pdf_path}")
  plt.close(fig)


def main():
  # --- 1. CNN Comparison (Figure 2 Style) ---
  cnn_plain_acc, cnn_plain_nll = load_metrics(
    "runs/exhaustive/exhaustive/coarse50/cnn/plain/seed0/exhaustive_coarse50_cnn_plain_seed0-7bbbe5c5/eval/best/results.h5"
  )
  cnn_k1_acc, cnn_k1_nll = load_metrics(
    "runs/exhaustive/exhaustive/coarse50/cnn/film/seed0/exhaustive_coarse50_cnn_film_seed0-34001f93/eval/best_k1/results.h5"
  )
  cnn_film_acc, cnn_film_nll = load_metrics(
    "runs/exhaustive/exhaustive/coarse50/cnn/film/seed0/exhaustive_coarse50_cnn_film_seed0-34001f93/eval/best/results.h5"
  )
  cnn_mean_acc, cnn_mean_nll = load_metrics(
    "runs/exhaustive/exhaustive/coarse50/cnn/film_cnn_mean/seed0/exhaustive_coarse50_cnn_film_cnn_mean_seed0-3b0fe424/eval/best/results.h5"
  )
  cnn_oracle_acc, cnn_oracle_nll = load_metrics(
    "runs/exhaustive/exhaustive/coarse50/cnn/oracle_cn2/seed0/exhaustive_coarse50_cnn_oracle_cn2_seed0-2dfa0bb2/eval/best/results.h5"
  )

  # Figure 2: Paper-style (Baseline vs FiLM K=1 vs FiLM K=4 / DeepSets)
  cnn_paper_curves = [
    {
      "label": "CNN",
      "accuracy": cnn_plain_acc,
      "nll": cnn_plain_nll,
      "color": "#1f77b4",  # Blue
      "marker": "o",
    },
    {
      "label": "FiLM CNN (1 sample)",
      "accuracy": cnn_k1_acc,
      "nll": cnn_k1_nll,
      "color": "#ff7f0e",  # Orange
      "marker": "s",
    },
    {
      "label": "FiLM CNN (DeepSets)",
      "accuracy": cnn_film_acc,
      "nll": cnn_film_nll,
      "color": "#2ca02c",  # Green
      "marker": "^",
    },
  ]
  plot_comparison_figure(
    cnn_paper_curves,
    title_prefix="CNN",
    out_prefix="figure_2_cnn_exhaustive",
    y_acc_lim=(0.86, 1.005),
    y_loss_lim=(1e-5, 1.0),
  )

  # Comprehensive CNN Comparison (All Exhaustive Arms)
  cnn_exhaustive_curves = [
    {
      "label": "CNN (Baseline)",
      "accuracy": cnn_plain_acc,
      "nll": cnn_plain_nll,
      "color": "#1f77b4",
      "marker": "o",
    },
    {
      "label": "FiLM CNN (K=1 sample)",
      "accuracy": cnn_k1_acc,
      "nll": cnn_k1_nll,
      "color": "#ff7f0e",
      "marker": "s",
    },
    {
      "label": "FiLM CNN (CNN Mean)",
      "accuracy": cnn_mean_acc,
      "nll": cnn_mean_nll,
      "color": "#9467bd",  # Purple
      "marker": "D",
    },
    {
      "label": "FiLM CNN (CNN DeepSets)",
      "accuracy": cnn_film_acc,
      "nll": cnn_film_nll,
      "color": "#2ca02c",
      "marker": "^",
    },
    {
      "label": "Oracle Cn2 (Upper Bound)",
      "accuracy": cnn_oracle_acc,
      "nll": cnn_oracle_nll,
      "color": "#d62728",  # Red
      "marker": "*",
      "linestyle": "--",
    },
  ]
  plot_comparison_figure(
    cnn_exhaustive_curves,
    title_prefix="CNN Exhaustive",
    out_prefix="figure_cnn_exhaustive_all_variants",
    y_acc_lim=(0.86, 1.005),
    y_loss_lim=(1e-7, 1.0),
  )

  # --- 2. ShuffleNet Comparison (Figure 4 Style) ---
  sn_plain_acc, sn_plain_nll = load_metrics(
    "runs/exhaustive/exhaustive/coarse50/shufflenet/plain/seed0/exhaustive_coarse50_shufflenet_plain_seed0-8337bd2c/eval/best/results.h5"
  )
  sn_film_acc, sn_film_nll = load_metrics(
    "runs/exhaustive/exhaustive/coarse50/shufflenet/film/seed0/exhaustive_coarse50_shufflenet_film_seed0-259cf317/eval/best/results.h5"
  )
  sn_lora_acc, sn_lora_nll = load_metrics(
    "runs/exhaustive/exhaustive/coarse50/shufflenet/hypernet_lora_r8/seed0/exhaustive_coarse50_shufflenet_hypernet_lora_r8_seed0-9b7691b8/eval/best/results.h5"
  )
  sn_oracle_acc, sn_oracle_nll = load_metrics(
    "runs/exhaustive/exhaustive/coarse50/shufflenet/oracle_cn2/seed0/exhaustive_coarse50_shufflenet_oracle_cn2_seed0-3ed440fa/eval/best/results.h5"
  )

  sn_curves = [
    {
      "label": "ShuffleNet",
      "accuracy": sn_plain_acc,
      "nll": sn_plain_nll,
      "color": "#1f77b4",
      "marker": "o",
    },
    {
      "label": "FiLM ShuffleNet",
      "accuracy": sn_film_acc,
      "nll": sn_film_nll,
      "color": "#ff7f0e",
      "marker": "s",
    },
    {
      "label": "HyperNet LoRA (r=8)",
      "accuracy": sn_lora_acc,
      "nll": sn_lora_nll,
      "color": "#2ca02c",
      "marker": "^",
    },
    {
      "label": "Oracle Cn2 (Upper Bound)",
      "accuracy": sn_oracle_acc,
      "nll": sn_oracle_nll,
      "color": "#d62728",
      "marker": "*",
      "linestyle": "--",
    },
  ]
  plot_comparison_figure(
    sn_curves,
    title_prefix="ShuffleNet",
    out_prefix="figure_4_shufflenet_exhaustive",
    y_acc_lim=(0.85, 1.005),
    y_loss_lim=(1e-5, 1.0),
  )


if __name__ == "__main__":
  main()
