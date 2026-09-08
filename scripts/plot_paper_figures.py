#!/usr/bin/env python3
"""Generate publication-ready figures matching Figures 1-4 from the paper draft.

Notes on paraxial wave equation and turbulence through random media:
- Figure 1: CNN native (500px)
- Figure 2: CNN downsampled (50px)
- Figure 3: ShuffleNet native (500px)
- Figure 4: ShuffleNet downsampled (50px)

Plots two side-by-side subplots:
  (Left)  Test Loss (NLL) vs Cn2 on log-log scale.
  (Right) Test Accuracy vs Cn2 on semilog-x scale.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import h5py
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


def load_metrics_from_h5(h5_path: Path | str) -> dict[str, dict[float, float]]:
  """Extract per-Cn2 accuracy and NLL from results.h5."""
  h5_path = Path(h5_path)
  if not h5_path.is_file():
    raise FileNotFoundError(f"Missing results file: {h5_path}")

  accuracies: dict[float, float] = {}
  nlls: dict[float, float] = {}

  with h5py.File(h5_path, "r") as f:
    if "table" not in f:
      raise KeyError(f"Expected 'table' dataset in {h5_path}")
    tbl = f["table"][:]
    for row in tbl:
      metric = row["metric"].decode() if isinstance(row["metric"], bytes) else row["metric"]
      ds = row["dataset"].decode() if isinstance(row["dataset"], bytes) else row["dataset"]
      if "all_cn2" in ds:
        continue
      cn2 = float(row["cn2"])
      val = float(row["value"])
      if metric == "accuracy":
        accuracies[cn2] = val
      elif metric == "nll":
        nlls[cn2] = val

  return {"accuracy": accuracies, "nll": nlls}


def plot_paper_figure(
  curves: list[dict],
  title_prefix: str,
  out_path: Path | str,
  *,
  y_acc_lim: tuple[float, float] | None = None,
  y_loss_lim: tuple[float, float] | None = None,
) -> None:
  """Plot 2-panel comparison matching the paper styling."""
  fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)

  # --- Left Panel: Test Loss ---
  for curve in curves:
    cn2s = sorted(curve["nll"].keys())
    losses = [curve["nll"][c] for c in cn2s]
    ax_loss.plot(
      cn2s,
      losses,
      label=curve["label"],
      color=curve.get("color"),
      marker=curve.get("marker", "o"),
      markersize=curve.get("markersize", 6),
      linewidth=curve.get("linewidth", 1.8),
      linestyle=curve.get("linestyle", "-"),
    )

  ax_loss.set_xscale("log")
  ax_loss.set_yscale("log")
  ax_loss.set_xlabel(r"$C_n^2\ (\mathrm{m}^{-2/3})$", fontsize=12)
  ax_loss.set_ylabel("Loss", fontsize=12)
  ax_loss.set_title(f"{title_prefix} Comparison - Test Loss", fontsize=13, fontweight="bold")
  ax_loss.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.6)
  ax_loss.legend(frameon=True, fancybox=True, framealpha=0.9, loc="upper left", fontsize=10)
  if y_loss_lim:
    ax_loss.set_ylim(y_loss_lim)

  # --- Right Panel: Test Accuracy ---
  for curve in curves:
    cn2s = sorted(curve["accuracy"].keys())
    accs = [curve["accuracy"][c] for c in cn2s]
    ax_acc.plot(
      cn2s,
      accs,
      label=curve["label"],
      color=curve.get("color"),
      marker=curve.get("marker", "o"),
      markersize=curve.get("markersize", 6),
      linewidth=curve.get("linewidth", 1.8),
      linestyle=curve.get("linestyle", "-"),
    )

  ax_acc.set_xscale("log")
  ax_acc.set_xlabel(r"$C_n^2\ (\mathrm{m}^{-2/3})$", fontsize=12)
  ax_acc.set_ylabel("Accuracy", fontsize=12)
  ax_acc.set_title(f"{title_prefix} Comparison - Test Accuracy", fontsize=13, fontweight="bold")
  ax_acc.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.6)
  ax_acc.legend(frameon=True, fancybox=True, framealpha=0.9, loc="lower left", fontsize=10)
  if y_acc_lim:
    ax_acc.set_ylim(y_acc_lim)

  plt.tight_layout()
  out_path = Path(out_path)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_path, bbox_inches="tight")
  print(f"Saved figure to {out_path}")

  # Also save PNG if PDF was requested, or vice versa
  alt_path = out_path.with_suffix(".png" if out_path.suffix == ".pdf" else ".pdf")
  fig.savefig(alt_path, bbox_inches="tight")
  print(f"Saved figure to {alt_path}")
  plt.close(fig)


def main():
  parser = argparse.ArgumentParser(description="Plot publication figures matching paper draft.")
  parser.add_argument("--model", choices=["cnn", "shufflenet"], default="cnn", help="Model family")
  parser.add_argument("--run-plain", type=str, required=True, help="Path to unconditional baseline run")
  parser.add_argument("--run-film", type=str, required=True, help="Path to FiLM conditional run")
  parser.add_argument("--eval-plain", type=str, default="best", help="Eval subdir for plain run")
  parser.add_argument("--eval-k1", type=str, default="best_k1", help="Eval subdir for FiLM K=1")
  parser.add_argument("--eval-k2", type=str, default="best_k2", help="Eval subdir for FiLM K=2")
  parser.add_argument("--out", type=str, default=None, help="Output image file (.pdf or .png)")
  parser.add_argument("--downsampled", action="store_true", help="Whether input is downsampled (50px)")

  args = parser.parse_args()

  plain_path = Path(args.run_plain) / "eval" / args.eval_plain / "results.h5"
  film_k1_path = Path(args.run_film) / "eval" / args.eval_k1 / "results.h5"
  film_k2_path = Path(args.run_film) / "eval" / args.eval_k2 / "results.h5"

  model_title = "CNN" if args.model == "cnn" else "ShuffleNet"

  curves = [
    {
      "label": model_title,
      **load_metrics_from_h5(plain_path),
      "color": "#1f77b4",  # blue
      "marker": "o",
    },
    {
      "label": f"FiLM {model_title} (1 sample)",
      **load_metrics_from_h5(film_k1_path),
      "color": "#ff7f0e",  # orange
      "marker": "s",
    },
    {
      "label": f"FiLM {model_title} (2 samples)",
      **load_metrics_from_h5(film_k2_path),
      "color": "#2ca02c",  # green
      "marker": "^",
    },
  ]

  if args.out is None:
    tag = "downsampled" if args.downsampled else "native"
    args.out = f"figures/figure_{args.model}_{tag}.png"

  y_acc_lim = (0.91, 1.005) if args.model == "cnn" else (0.76, 1.005)

  plot_paper_figure(
    curves=curves,
    title_prefix=model_title,
    out_path=args.out,
    y_acc_lim=y_acc_lim,
  )


if __name__ == "__main__":
  main()
