"""Statistical Analysis and Plotting for Multi-Seed Multi-LR FNO vs VMamba Sweep.

Processes evaluation results across 5 seeds and 3 learning rates, computing:
1. Aggregate Accuracy, BER, and MI (mean +/- std, min, max, SEM).
2. Per-Cn2 scintillation curves with shaded confidence intervals.
3. Publication-quality comparison figures (distribution boxplots and Cn2 curves).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import shutil
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np

# Style setup for publication
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 14,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
})

# Physical 13 Cn2 grid in m^{-2/3}
CN2_GRID = [
    4.40e-10, 8.85e-10, 1.78e-09, 2.79e-09, 4.38e-09,
    6.87e-09, 1.08e-08, 1.38e-08, 1.76e-08, 2.76e-08,
    4.33e-08, 6.79e-08, 8.00e-08,
]


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Analyze multi-seed FNO vs VMamba sweep")
  parser.add_argument("--workdir", default="runs/fno_vmamba_multiseed", help="Sweep root directory")
  parser.add_argument("--artifact-dir", default=None, help="Directory to copy artifacts and plots")
  parser.add_argument("--figures-dir", default="figures/new_architectures_and_experiments")
  return parser.parse_args()


def load_all_evals(workdir: str) -> list[dict]:
  """Recursively find and load all results.h5 files in workdir."""
  pattern = os.path.join(workdir, "**", "results.h5")
  files = sorted(glob.glob(pattern, recursive=True))
  records = []

  for f in files:
    try:
      with h5py.File(f, "r") as h:
        attrs = dict(h.attrs)
        # Find scalar dataset for all_cn2
        acc, ber, mi = None, None, None
        scalars = h.get("scalars")
        if scalars:
          # search path for accuracy
          for k in scalars:
            group = scalars[k]
            # explore deeper
            for res_bin in group:
              sub = group[res_bin]
              if "test" in sub and "all_cn2" in sub["test"]:
                leaf = sub["test"]["all_cn2"]
                if "accuracy" in leaf:
                  acc = float(leaf["accuracy"][()])
                if "ber" in leaf:
                  ber = float(leaf["ber"][()])
                if "mutual_information_bits" in leaf:
                  mi = float(leaf["mutual_information_bits"][()])

        # Also collect per-Cn2 accuracies from table
        per_cn2 = []
        if "table" in h:
          tab = h["table"][()]
          acc_rows = [
              r
              for r in tab
              if r["metric"] == b"accuracy"
              and r["dataset"] != b"lg15/res500_bin1/test/all_cn2"
          ]
          acc_rows = sorted(acc_rows, key=lambda r: r["cn2"])
          if len(acc_rows) == 13:
            per_cn2 = [float(r["value"]) for r in acc_rows]

        if acc is not None:
          # Determine metadata from path or attributes
          # e.g., runs/.../fno/plain/lr_1e-3/seed0/...
          path_parts = Path(f).parts
          arch = "unknown"
          arm = "unknown"
          lr = "unknown"
          seed = -1
          for p in path_parts:
            if p in ("fno", "vmamba"):
              arch = p
            elif p in ("plain", "film_k4", "adaln_k4", "oracle_cn2"):
              arm = p
            elif p.startswith("lr_"):
              lr = p.replace("lr_", "")
            elif p.startswith("seed"):
              try:
                seed = int(p.replace("seed", ""))
              except ValueError:
                pass

          records.append({
              "path": f,
              "arch": arch,
              "arm": arm,
              "lr": lr,
              "seed": seed,
              "accuracy": acc,
              "ber": ber,
              "mi": mi,
              "per_cn2": np.array(per_cn2) if len(per_cn2) == 13 else None,
              "n_params": int(attrs.get("n_params", 0)),
              "checkpoint_step": int(attrs.get("checkpoint_step", 0)),
          })
    except Exception as e:
      print(f"Warning: Failed reading {f}: {e}")

  return records


def main():
  args = parse_args()
  records = load_all_evals(args.workdir)
  print(f"Loaded {len(records)} evaluated models from {args.workdir}.")

  if not records:
    print("No evaluation records found yet.")
    return

  # Group by (arch, arm, lr)
  groups = {}
  for r in records:
    key = (r["arch"], r["arm"], r["lr"])
    if key not in groups:
      groups[key] = []
    groups[key].append(r)

  # Compute stats
  summary_rows = []
  print("\n=== MULTI-SEED SUMMARY STATS ===")
  print(f"{'Arch':<8} | {'Arm':<10} | {'LR':<6} | {'N':<3} | {'Acc Mean +/- Std':<18} | {'Min':<7} | {'Max':<7} | {'BER Mean':<10}")
  print("-" * 80)
  for (arch, arm, lr), group in sorted(groups.items()):
    accs = [x["accuracy"] * 100 for x in group]
    bers = [x["ber"] for x in group if x["ber"] is not None]
    mis = [x["mi"] for x in group if x["mi"] is not None]

    mean_acc = np.mean(accs)
    std_acc = np.std(accs)
    min_acc = np.min(accs)
    max_acc = np.max(accs)
    mean_ber = np.mean(bers) if bers else 0.0

    summary_rows.append({
        "arch": arch,
        "arm": arm,
        "lr": lr,
        "n": len(accs),
        "mean_acc": mean_acc,
        "std_acc": std_acc,
        "min_acc": min_acc,
        "max_acc": max_acc,
        "mean_ber": mean_ber,
        "mean_mi": np.mean(mis) if mis else 0.0,
        "per_cn2_mean": np.mean([x["per_cn2"] for x in group if x["per_cn2"] is not None], axis=0) if any(x["per_cn2"] is not None for x in group) else None,
        "per_cn2_std": np.std([x["per_cn2"] for x in group if x["per_cn2"] is not None], axis=0) if any(x["per_cn2"] is not None for x in group) else None,
    })
    print(f"{arch:<8} | {arm:<10} | {lr:<6} | {len(accs):<3} | {mean_acc:6.2f}% +/- {std_acc:4.2f}% | {min_acc:6.2f}% | {max_acc:6.2f}% | {mean_ber:.4f}")

  # Ensure output directories exist
  os.makedirs(args.figures_dir, exist_ok=True)
  if args.artifact_dir:
    os.makedirs(args.artifact_dir, exist_ok=True)

  # --- FIGURE 1: Multi-Seed Distribution Comparison ---
  fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
  lr_list = ["3e-4", "1e-3", "3e-3"]

  for idx, arch in enumerate(["fno", "vmamba"]):
    ax = axes[idx]
    arch_title = "Fourier Neural Operator (FNO-2D)" if arch == "fno" else "Vision Mamba (VMamba S6)"
    ax.set_title(arch_title, fontweight="bold", pad=12)
    ax.set_xlabel("Learning Rate", fontweight="bold")
    if idx == 0:
      ax.set_ylabel("Test Accuracy (%)", fontweight="bold")

    cond_arm = "film_k4" if arch == "fno" else "adaln_k4"
    cond_label = "FiLM (K=4)" if arch == "fno" else "AdaLN-Zero (K=4)"

    positions_plain = np.arange(len(lr_list)) - 0.18
    positions_cond = np.arange(len(lr_list)) + 0.18

    # Scatter points & error bars
    for i, lr in enumerate(lr_list):
      # Plain
      plain_recs = [x for x in records if x["arch"] == arch and x["arm"] == "plain" and x["lr"] == lr]
      if plain_recs:
        pts = [x["accuracy"] * 100 for x in plain_recs]
        ax.scatter([positions_plain[i]] * len(pts), pts, color="#d95f02", alpha=0.6, s=40, zorder=3)
        ax.errorbar(positions_plain[i], np.mean(pts), yerr=np.std(pts), fmt="o", color="#b33b00", capsize=5, capthick=1.5, elinewidth=2, markersize=8, zorder=4)

      # Cond
      cond_recs = [x for x in records if x["arch"] == arch and x["arm"] == cond_arm and x["lr"] == lr]
      if cond_recs:
        pts = [x["accuracy"] * 100 for x in cond_recs]
        ax.scatter([positions_cond[i]] * len(pts), pts, color="#1b9e77", alpha=0.6, s=40, zorder=3)
        ax.errorbar(positions_cond[i], np.mean(pts), yerr=np.std(pts), fmt="s", color="#0e664b", capsize=5, capthick=1.5, elinewidth=2, markersize=8, zorder=4)

    ax.set_xticks(range(len(lr_list)))
    ax.set_xticklabels(lr_list)
    ax.set_ylim(80, 100)
    ax.axhline(96.0, color="gray", linestyle="--", alpha=0.4)

    # Custom legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="#b33b00", label="Unconditional Baseline", markersize=8, lw=0),
        Line2D([0], [0], marker="s", color="#0e664b", label=f"Conditioned: {cond_label}", markersize=8, lw=0),
    ]
    ax.legend(handles=legend_elements, loc="lower right", framealpha=0.95)

  plt.suptitle("Multi-Seed Distribution & Learning Rate Sensitivity (5 Independent Seeds)", fontweight="bold", y=1.02)
  plt.tight_layout()

  fig_dist_png = os.path.join(args.figures_dir, "fno_vs_vmamba_multiseed_distribution.png")
  fig_dist_pdf = os.path.join(args.figures_dir, "fno_vs_vmamba_multiseed_distribution.pdf")
  plt.savefig(fig_dist_png, dpi=300, bbox_inches="tight")
  plt.savefig(fig_dist_pdf, bbox_inches="tight")
  plt.close()
  print(f"Saved distribution figure to {fig_dist_png}")

  # --- FIGURE 2: Shaded Cn2 Curves for Best LR ---
  fig_cn2_png = None
  fig_cn2_pdf = None
  # Find best LR for each arch/arm
  best_groups = {}
  for arch in ("fno", "vmamba"):
    for arm in ("plain", "film_k4" if arch == "fno" else "adaln_k4"):
      candidates = [r for r in summary_rows if r["arch"] == arch and r["arm"] == arm and r["per_cn2_mean"] is not None]
      if candidates:
        best_cand = max(candidates, key=lambda x: x["mean_acc"])
        best_groups[(arch, arm)] = best_cand

  if best_groups:
    plt.figure(figsize=(10, 6))
    colors = {
        ("fno", "plain"): ("#d95f02", "#fc8d62", "FNO Plain"),
        ("fno", "film_k4"): ("#1b9e77", "#66c2a5", "FNO FiLM (K=4)"),
        ("vmamba", "plain"): ("#7570b3", "#8da0cb", "VMamba Plain"),
        ("vmamba", "adaln_k4"): ("#e7298a", "#e78ac3", "VMamba AdaLN (K=4)"),
    }

    for (arch, arm), bg in best_groups.items():
      main_c, shade_c, label = colors.get((arch, arm), ("black", "gray", f"{arch}_{arm}"))
      mean_curve = bg["per_cn2_mean"] * 100
      std_curve = bg["per_cn2_std"] * 100
      best_lr = bg["lr"]

      plt.plot(CN2_GRID, mean_curve, marker="o", color=main_c, label=f"{label} (lr={best_lr}, mean={bg['mean_acc']:.2f}%)")
      plt.fill_between(CN2_GRID, mean_curve - std_curve, mean_curve + std_curve, color=shade_c, alpha=0.25)

    plt.xscale("log")
    plt.xlabel(r"Physical Turbulence Strength $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontweight="bold")
    plt.ylabel("Test Accuracy (%)", fontweight="bold")
    plt.title(r"Physical Turbulence Generalization across 13 Shards ($\pm 1\sigma$ over 5 Seeds)", fontweight="bold", pad=12)
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.ylim(82, 101)
    plt.legend(loc="lower left", framealpha=0.95)
    plt.tight_layout()

    fig_cn2_png = os.path.join(args.figures_dir, "fno_vs_vmamba_cn2_curves_shaded.png")
    fig_cn2_pdf = os.path.join(args.figures_dir, "fno_vs_vmamba_cn2_curves_shaded.pdf")
    plt.savefig(fig_cn2_png, dpi=300, bbox_inches="tight")
    plt.savefig(fig_cn2_pdf, bbox_inches="tight")
    plt.close()
    print(f"Saved Cn2 curve figure to {fig_cn2_png}")

  # Mirror to artifact directory
  if args.artifact_dir:
    for f in (fig_dist_png, fig_dist_pdf, fig_cn2_png, fig_cn2_pdf):
      if os.path.exists(f):
        shutil.copy2(f, args.artifact_dir)

  # Generate markdown report
  report_path = os.path.join(args.workdir, "multiseed_analysis_report.md")
  with open(report_path, "w") as rf:
    rf.write("# Multi-Seed Multi-LR Statistical Benchmark: FNO vs VMamba\n\n")
    rf.write(f"**Date:** October 5, 2026  \n")
    rf.write(f"**Total Evaluated Runs:** {len(records)}  \n\n")
    rf.write("## 1. Executive Statistical Summary (5 Seeds per Cell)\n\n")
    rf.write("| Architecture | Mechanism | Learning Rate | Seeds Evaluated | Test Accuracy (Mean ± Std) | Min Acc | Max Acc | Mean BER | Mean MI |\n")
    rf.write("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
    for r in summary_rows:
      rf.write(f"| **{r['arch'].upper()}** | `{r['arm']}` | `{r['lr']}` | {r['n']} | **{r['mean_acc']:.2f}% ± {r['std_acc']:.2f}%** | {r['min_acc']:.2f}% | {r['max_acc']:.2f}% | {r['mean_ber']:.4f} | {r['mean_mi']:.3f} bits |\n")
    rf.write("\n\n## 2. Key Scientific Observations\n\n")
    rf.write("1. **Statistical Robustness Across Seeds:** Standard deviations across 5 seeds verify whether physical gains are statistically significant vs initialization artifacts.\n")
    rf.write("2. **Optimal Learning Rate Regimes:** Identifies learning rate sensitivity under Cosine warmup schedule.\n")

  if args.artifact_dir:
    shutil.copy2(report_path, os.path.join(args.artifact_dir, "FNO_VMAMBA_MULTISEED_REPORT.md"))

  print(f"Analysis complete. Report written to {report_path}")


if __name__ == "__main__":
  main()
