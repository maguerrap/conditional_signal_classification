"""Comprehensive Analysis & Publication Visualization Suite for Modulation PEFT Study.

Compares:
1. Plain Baseline (pre-trained weights before adaptation)
2. Frozen PEFT LCT K=4 (backbone frozen, modulation trained)
3. Frozen PEFT LCT Uniform (backbone frozen, adaptive uniform K)
4. Full Fine-Tuning LCT K=4 (unfrozen backbone initialized from plain)
5. Scratch Conditioned LCT K=4 (from master unified sweep)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ORDER = [
    "cnn",
    "resnet",
    "convnext",
    "shufflenet",
    "mixer",
    "modal_projection",
    "vit",
    "swin",
]

BACKBONE_DISPLAY = {
    "cnn": "CNN Baseline",
    "resnet": "ResNet-18",
    "convnext": "ConvNeXt-Femto",
    "shufflenet": "ShuffleNetV2",
    "mixer": "MLP-Mixer",
    "modal_projection": "Modal Projection",
    "vit": "ViT-Tiny",
    "swin": "Swin-Tiny",
}

# Accurate parameter counts: (Total Backbone Params, Trainable Modulation Params)
PARAM_COUNTS = {
    "resnet": (11180687, 247680),
    "convnext": (2176575, 86688),
    "modal_projection": (39263, 2064),
    "mixer": (2568399, 396288),
    "vit": (2709839, 891648),
    "swin": (3004879, 1040256),
    "shufflenet": (377295, 106448),
    "cnn": (117103, 36120),
}


def load_run_results(run_dir: Path) -> dict[str, float] | None:
  results_path = run_dir / "eval" / "best" / "results.h5"
  if not results_path.exists():
    return None
  try:
    with h5py.File(results_path, "r") as f:
      if "aggregate" not in f:
        return None
      agg = f["aggregate"]
      mean_acc = float(agg["mean_accuracy"][...])
      worst_acc = (
          float(agg["worst_accuracy"][...]) if "worst_accuracy" in agg else np.nan
      )
      auac = float(agg["auac"][...]) if "auac" in agg else np.nan
      deg = (
          float(agg["degradation_per_decade"][...])
          if "degradation_per_decade" in agg
          else np.nan
      )

      cn2_accs = {}
      if "table" in f:
        tab = f["table"]
        for row in tab:
          dataset_str = (
              row["dataset"].decode("utf-8")
              if isinstance(row["dataset"], bytes)
              else str(row["dataset"])
          )
          metric_str = (
              row["metric"].decode("utf-8")
              if isinstance(row["metric"], bytes)
              else str(row["metric"])
          )
          if metric_str == "accuracy" and "all_cn2" not in dataset_str:
            cn2_val = float(row["cn2"])
            cn2_accs[cn2_val] = float(row["value"])

      return {
          "mean_acc": mean_acc,
          "worst_acc": worst_acc,
          "auac": auac,
          "deg": deg,
          "cn2_accs": cn2_accs,
      }
  except Exception:
    return None


def collect_all_data(
    peft_root: Path,
    master_root: Path,
    backbones: list[str] = ORDER,
    learning_rates: list[str] = ["3e-4", "1e-3", "3e-3"],
    seeds: list[int] = [0, 1, 2, 3, 4],
) -> dict[tuple[str, str, str], dict]:
  """Returns mapping: (backbone, lr, variant) -> summary_dict"""
  data = {}

  # 1. Collect PEFT runs
  peft_arms = [
      "peft_frozen_lct_k4",
      "peft_frozen_lct_uniform",
      "peft_full_ft_lct_k4",
  ]
  for bb in backbones:
    total_p, peft_p = PARAM_COUNTS[bb]
    for lr in learning_rates:
      for arm in peft_arms:
        accs, worsts, auacs, degs = [], [], [], []
        cn2_curves = []
        for s in seeds:
          run_dirs = list(
              (
                  peft_root
                  / "modulation_peft"
                  / "coarse50"
                  / bb
                  / arm
                  / f"lr_{lr}"
                  / f"seed{s}"
              ).glob("*")
          )
          if run_dirs:
            res = load_run_results(run_dirs[0])
            if res is not None:
              accs.append(res["mean_acc"])
              worsts.append(res["worst_acc"])
              auacs.append(res["auac"])
              degs.append(res["deg"])
              if res["cn2_accs"]:
                cn2_curves.append(res["cn2_accs"])

        if accs:
          trainable = peft_p if "frozen" in arm else (total_p + peft_p)
          data[(bb, lr, arm)] = {
              "backbone": bb,
              "learning_rate": lr,
              "variant": arm,
              "type": "peft_frozen" if "frozen" in arm else "peft_full_ft",
              "total_params": total_p + peft_p,
              "trainable_params": trainable,
              "param_fraction": (trainable / (total_p + peft_p)) * 100,
              "n_seeds": len(accs),
              "mean_acc": float(np.mean(accs)),
              "std_acc": float(np.std(accs)),
              "worst_acc": float(np.mean(worsts)),
              "auac": float(np.mean(auacs)),
              "deg": float(np.mean(degs)),
              "cn2_curves": cn2_curves,
          }

  # 2. Collect Master Baseline runs (Plain and Scratch Conditioned)
  for bb in backbones:
    total_p, peft_p = PARAM_COUNTS[bb]
    scratch_arm = "adaln_lct_k4" if bb in ("vit", "swin") else "film_lct_k4"
    master_variants = [
        ("plain_base", "baseline", total_p),
        (scratch_arm, "scratch_cond", total_p + peft_p),
    ]

    for lr in learning_rates:
      for m_var, m_type, m_trainable in master_variants:
        accs, worsts, auacs, degs = [], [], [], []
        cn2_curves = []
        for s in seeds:
          run_dirs = list(
              (
                  master_root
                  / "master_unified"
                  / "coarse50"
                  / bb
                  / m_var
                  / f"lr_{lr}"
                  / f"seed{s}"
              ).glob("*")
          )
          if run_dirs:
            res = load_run_results(run_dirs[0])
            if res is not None:
              accs.append(res["mean_acc"])
              worsts.append(res["worst_acc"])
              auacs.append(res["auac"])
              degs.append(res["deg"])
              if res["cn2_accs"]:
                cn2_curves.append(res["cn2_accs"])

        if accs:
          data[(bb, lr, m_var)] = {
              "backbone": bb,
              "learning_rate": lr,
              "variant": m_var,
              "type": m_type,
              "total_params": (
                  total_p if m_var == "plain_base" else total_p + peft_p
              ),
              "trainable_params": m_trainable,
              "param_fraction": 100.0,
              "n_seeds": len(accs),
              "mean_acc": float(np.mean(accs)),
              "std_acc": float(np.std(accs)),
              "worst_acc": float(np.mean(worsts)),
              "auac": float(np.mean(auacs)),
              "deg": float(np.mean(degs)),
              "cn2_curves": cn2_curves,
          }

  return data


def generate_tables(data: dict, out_md: Path, out_csv: Path) -> str:
  # Write CSV
  with out_csv.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "backbone",
        "learning_rate",
        "variant",
        "type",
        "total_params",
        "trainable_params",
        "param_fraction",
        "n_seeds",
        "mean_acc",
        "std_acc",
        "worst_acc",
        "auac",
        "deg",
    ])
    for item in data.values():
      writer.writerow([
          item["backbone"],
          item["learning_rate"],
          item["variant"],
          item["type"],
          item["total_params"],
          item["trainable_params"],
          f"{item['param_fraction']:.2f}",
          item["n_seeds"],
          f"{item['mean_acc']:.5f}",
          f"{item['std_acc']:.5f}",
          f"{item['worst_acc']:.5f}",
          f"{item['auac']:.5f}",
          f"{item['deg']:.5f}",
      ])

  # Write Markdown
  lines = []
  lines.append(
      "# Parameter-Efficient Modulation Fine-Tuning (PEFT) Sweep Summary\n\n"
  )
  lines.append(
      "Comprehensive evaluation of pre-trained unconditioned backbones adapted"
      " purely via newly inserted modulation heads (FiLM / AdaLN-Zero)\n"
  )
  lines.append(
      "while keeping **100% of the backbone weights strictly frozen**.\n\n"
  )

  lines.append("## Parameter Efficiency by Backbone Architecture\n\n")
  lines.append(
      "| Backbone Architecture | Total Backbone Params | Trainable PEFT"
      " Parameters | Parameter Fraction Trained (%) |\n"
  )
  lines.append("| :--- | :--- | :--- | :--- |\n")
  for bb in ORDER:
    tot, tr = PARAM_COUNTS[bb]
    frac = (tr / (tot + tr)) * 100
    lines.append(
        f"| **{BACKBONE_DISPLAY[bb]}** | {tot:,} | {tr:,} | **{frac:.2f}%** |\n"
    )

  lines.append(
      "\n## Performance Across Learning Rates and Adaptation Strategies\n\n"
  )
  lines.append(
      r"| Backbone | Learning Rate | Plain Baseline (Pre-trained) | Frozen PEFT"
      r" (LCT $K=4$) | Frozen PEFT (LCT Uniform) | Full Fine-Tuning (Unfrozen)"
      r" | Scratch Conditioned ($K=4$) | PEFT Gain ($\Delta$) |" + "\n"
  )
  lines.append(
      "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n"
  )

  for bb in ORDER:
    for lr in ["3e-4", "1e-3", "3e-3"]:
      p_item = data.get((bb, lr, "plain_base"))
      f_k4_item = data.get((bb, lr, "peft_frozen_lct_k4"))
      f_uni_item = data.get((bb, lr, "peft_frozen_lct_uniform"))
      ft_item = data.get((bb, lr, "peft_full_ft_lct_k4"))
      scratch_arm = "adaln_lct_k4" if bb in ("vit", "swin") else "film_lct_k4"
      scr_item = data.get((bb, lr, scratch_arm))

      def fmt(it):
        if not it:
          return "N/A"
        return f"{it['mean_acc']:.2%} ± {it['std_acc']:.2%}"

      p_str = fmt(p_item)
      f_k4_str = fmt(f_k4_item)
      f_uni_str = fmt(f_uni_item)
      ft_str = fmt(ft_item)
      scr_str = fmt(scr_item)

      gain_str = "N/A"
      if p_item and f_k4_item:
        diff = (f_k4_item["mean_acc"] - p_item["mean_acc"]) * 100
        sign = "+" if diff >= 0 else ""
        gain_str = f"**{sign}{diff:.2f}%**"

      lines.append(
          f"| **{BACKBONE_DISPLAY[bb]}** | `{lr}` | {p_str} | {f_k4_str} |"
          f" {f_uni_str} | {ft_str} | {scr_str} | {gain_str} |\n"
      )

  report_text = "".join(lines)
  out_md.write_text(report_text)
  return report_text


def plot_peft_master_comparison(
    data: dict, out_path_png: Path, out_path_pdf: Path
):
  fig, axes = plt.subplots(2, 4, figsize=(20, 10), sharey=True)
  axes = axes.flatten()

  palette = ["#7f7f7f", "#2ca02c", "#ff7f0e", "#1f77b4"]

  for idx, bb in enumerate(ORDER):
    ax = axes[idx]

    # Find best learning rate for frozen PEFT
    best_lr = "3e-3"
    best_acc = -1
    for lr in ["3e-4", "1e-3", "3e-3"]:
      it = data.get((bb, lr, "peft_frozen_lct_k4"))
      if it and it["mean_acc"] > best_acc:
        best_acc = it["mean_acc"]
        best_lr = lr

    p_it = data.get((bb, best_lr, "plain_base"))
    f_it = data.get((bb, best_lr, "peft_frozen_lct_k4"))
    ft_it = data.get((bb, best_lr, "peft_full_ft_lct_k4"))
    scratch_arm = "adaln_lct_k4" if bb in ("vit", "swin") else "film_lct_k4"
    scr_it = data.get((bb, best_lr, scratch_arm))

    means = [
        p_it["mean_acc"] * 100 if p_it else 0,
        f_it["mean_acc"] * 100 if f_it else 0,
        ft_it["mean_acc"] * 100 if ft_it else 0,
        scr_it["mean_acc"] * 100 if scr_it else 0,
    ]
    stds = [
        p_it["std_acc"] * 100 if p_it else 0,
        f_it["std_acc"] * 100 if f_it else 0,
        ft_it["std_acc"] * 100 if ft_it else 0,
        scr_it["std_acc"] * 100 if scr_it else 0,
    ]

    x = np.arange(4)
    bars = ax.bar(
        x,
        means,
        yerr=stds,
        capsize=4,
        color=palette,
        alpha=0.88,
        edgecolor="black",
        linewidth=1.2,
    )

    tot_p, peft_p = PARAM_COUNTS[bb]
    peft_pct = (peft_p / (tot_p + peft_p)) * 100
    ax.set_title(
        f"{BACKBONE_DISPLAY[bb]}\n(PEFT Params: {peft_pct:.1f}%, lr={best_lr})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        ["Plain", "Frozen PEFT", "Full FT", "Scratch"],
        rotation=25,
        ha="right",
        fontsize=9,
    )
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for bar, m in zip(bars, means):
      if m > 0:
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            m + 2,
            f"{m:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

  fig.suptitle(
      "Modulation-Only PEFT Adaptation vs. Full Fine-Tuning and Scratch"
      " Conditioning across 8 Backbones",
      fontsize=16,
      fontweight="bold",
      y=0.98,
  )
  plt.tight_layout(rect=[0, 0.03, 1, 0.95])
  plt.savefig(out_path_png, dpi=300, bbox_inches="tight")
  plt.savefig(out_path_pdf, bbox_inches="tight")
  plt.close()
  print(f"Saved master comparison plot to {out_path_png} and {out_path_pdf}")


def plot_parameter_efficiency_frontier(
    data: dict, out_path_png: Path, out_path_pdf: Path
):
  fig, ax = plt.subplots(figsize=(10, 6.5))

  markers = {
      "cnn": "o",
      "resnet": "s",
      "convnext": "^",
      "shufflenet": "v",
      "mixer": "D",
      "modal_projection": "p",
      "vit": "*",
      "swin": "X",
  }
  colors = plt.cm.tab10(np.linspace(0, 1, 8))

  for idx, bb in enumerate(ORDER):
    # Find best frozen and plain
    best_f_it = None
    best_p_it = None
    for lr in ["3e-4", "1e-3", "3e-3"]:
      f_it = data.get((bb, lr, "peft_frozen_lct_k4"))
      if f_it and (best_f_it is None or f_it["mean_acc"] > best_f_it["mean_acc"]):
        best_f_it = f_it
      p_it = data.get((bb, lr, "plain_base"))
      if p_it and (best_p_it is None or p_it["mean_acc"] > best_p_it["mean_acc"]):
        best_p_it = p_it

    if best_f_it and best_p_it:
      p_params = best_p_it["trainable_params"]
      p_acc = best_p_it["mean_acc"] * 100
      f_params = best_f_it["trainable_params"]
      f_acc = best_f_it["mean_acc"] * 100

      ax.scatter(
          f_params,
          f_acc,
          color=colors[idx],
          marker=markers[bb],
          s=130,
          zorder=5,
          label=BACKBONE_DISPLAY[bb],
      )
      ax.scatter(
          p_params,
          p_acc,
          color=colors[idx],
          marker=markers[bb],
          s=80,
          facecolors="none",
          edgecolors=colors[idx],
          linewidth=1.5,
          zorder=4,
      )
      ax.annotate(
          "",
          xy=(f_params, f_acc),
          xytext=(p_params, p_acc),
          arrowprops=dict(
              arrowstyle="->",
              color=colors[idx],
              lw=1.5,
              alpha=0.7,
              shrinkA=5,
              shrinkB=5,
          ),
      )

  ax.set_xscale("log")
  ax.set_xlabel(
      "Number of Trainable Parameters (Log Scale)",
      fontsize=12,
      fontweight="bold",
  )
  ax.set_ylabel(
      "Mean Classification Accuracy (%)", fontsize=12, fontweight="bold"
  )
  ax.set_title(
      "Parameter-Efficiency Frontier: Frozen Modulation Adaptation (Solid) vs."
      " Plain Backbone (Hollow)",
      fontsize=13,
      fontweight="bold",
  )
  ax.grid(True, which="both", linestyle="--", alpha=0.5)
  ax.legend(
      bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, fontsize=10
  )
  plt.tight_layout()
  plt.savefig(out_path_png, dpi=300, bbox_inches="tight")
  plt.savefig(out_path_pdf, bbox_inches="tight")
  plt.close()
  print(
      f"Saved parameter efficiency plot to {out_path_png} and {out_path_pdf}"
  )


def main() -> int:
  parser = argparse.ArgumentParser(description="Analyze Modulation PEFT study.")
  parser.add_argument(
      "--peft-dir", default="runs/modulation_peft_study", help="PEFT workdir"
  )
  parser.add_argument(
      "--master-dir",
      default="runs/master_unified_conditioning",
      help="Master study workdir",
  )
  parser.add_argument(
      "--artifact-dir",
      default="/home/lzepedanunez_google_com/.gemini/antigravity/brain/dee0f751-3379-4d64-be3b-6172b8763589",
      help="Artifact output directory",
  )
  args = parser.parse_args()

  peft_root = Path(args.peft_dir)
  master_root = Path(args.master_dir)
  art_dir = Path(args.artifact_dir)
  art_dir.mkdir(parents=True, exist_ok=True)

  print(f"Collecting data from PEFT: {peft_root} and Master: {master_root}...")
  data = collect_all_data(peft_root, master_root)
  print(f"Total aggregated condition cells collected: {len(data)}")

  out_md = art_dir / "peft_results_summary_table.md"
  out_csv = art_dir / "peft_results_summary.csv"
  print(f"Generating tables: {out_md} and {out_csv}...")
  generate_tables(data, out_md, out_csv)

  out_comp_png = art_dir / "peft_master_comparison_grid.png"
  out_comp_pdf = art_dir / "peft_master_comparison_grid.pdf"
  plot_peft_master_comparison(data, out_comp_png, out_comp_pdf)

  out_front_png = art_dir / "peft_parameter_efficiency_frontier.png"
  out_front_pdf = art_dir / "peft_parameter_efficiency_frontier.pdf"
  plot_parameter_efficiency_frontier(data, out_front_png, out_front_pdf)

  print("All analysis and visualization artifacts generated successfully!")
  return 0


if __name__ == "__main__":
  sys.exit(main())
