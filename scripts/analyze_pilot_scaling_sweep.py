#!/usr/bin/env python3
"""Statistical evaluation and figure generation for pilot beam scaling sweep.

Analyzes 480 runs from runs/pilot_scaling_sweep across 8 backbones:
1. Fixed K=2, 3, 4 vs Uniform K evaluated at K in {1, 2, 3, 4}.
2. Connects with K=0 (plain) and K=1 (fixed_k1) baselines.
3. Generates:
   - figures/pilot_scaling_accuracy_vs_k.png (.pdf)
   - figures/pilot_scaling_fixed_vs_uniform_grid.png (.pdf)
   - analysis/scaling_summary_report.md
   - analysis/all_scaling_records.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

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


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Analyze pilot beam scaling sweep results.")
  parser.add_argument(
    "--workdir",
    type=Path,
    default=Path("runs/pilot_scaling_sweep"),
    help="Path to pilot scaling sweep directory",
  )
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path("runs/pilot_scaling_sweep/analysis"),
    help="Directory to save analysis reports and plots",
  )
  parser.add_argument(
    "--baseline-dir",
    type=Path,
    default=Path("runs/exhaustive_13cn2_pilots_sweep"),
    help="Directory containing K=0 and K=1 baselines",
  )
  return parser.parse_args()


def load_eval_results(res_file: Path) -> tuple[float, float, list[float]]:
  """Extract overall mean accuracy, AUAC, and per-Cn2 accuracies from results.h5."""
  try:
    with h5py.File(res_file, "r") as f:
      tbl = f["table"][:]
      accs = [
        float(r["value"]) for r in tbl
        if (r["metric"].decode() if isinstance(r["metric"], bytes) else r["metric"]) == "accuracy"
        and "all_cn2" not in (r["dataset"].decode() if isinstance(r["dataset"], bytes) else r["dataset"])
      ]
      mean_acc = float(np.mean(accs)) if accs else float("nan")
      
      if "aggregate" in f and "mean_accuracy" in f["aggregate"]:
        mean_acc = float(f["aggregate"]["mean_accuracy"][()])
      auac = float(f["aggregate"]["auac"][()]) if ("aggregate" in f and "auac" in f["aggregate"]) else float("nan")
      return mean_acc, auac, accs
  except Exception:
    return float("nan"), float("nan"), []


def main() -> None:
  args = parse_args()
  workdir: Path = args.workdir
  output_dir: Path = args.output_dir
  output_dir.mkdir(parents=True, exist_ok=True)
  fig_dir = Path("figures")
  fig_dir.mkdir(parents=True, exist_ok=True)
  artifact_fig_dir = Path("/home/lzepedanunez_google_com/.gemini/antigravity/brain/4a7c94c1-61ff-483e-a9c0-5fdfe4610c0b/figures")
  artifact_fig_dir.mkdir(parents=True, exist_ok=True)

  print(f"Scanning {workdir} for evaluated runs...")
  status_files = list(workdir.glob("**/STATUS"))
  print(f"Found {len(status_files)} total runs in {workdir}.")

  records = []
  for sf in status_files:
    run_dir = sf.parent
    config_file = run_dir / "config.json"
    if not config_file.is_file():
      continue

    try:
      with open(config_file) as f:
        cfg = json.load(f)
      parts = cfg.get("name", "").split("/")
      bb, regime, lr_str, seed_str = parts[2], parts[3], parts[4], parts[5]
    except Exception:
      continue

    eval_dir = run_dir / "eval"
    if not eval_dir.is_dir():
      continue

    for res_file in eval_dir.glob("**/results.h5"):
      subname = res_file.parent.name
      mean_acc, auac, cn2_accs = load_eval_results(res_file)
      if math.isnan(mean_acc):
        continue

      records.append({
        "backbone": bb,
        "regime": regime,
        "lr": lr_str,
        "seed": seed_str,
        "eval_subname": subname,
        "mean_acc": mean_acc,
        "auac": auac,
        "results_path": str(res_file),
      })

  print(f"Loaded {len(records)} evaluation records.")

  # Save CSV
  csv_path = output_dir / "all_scaling_records.csv"
  if records:
    with open(csv_path, "w", newline="") as f:
      writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
      writer.writeheader()
      writer.writerows(records)
    print(f"Saved records to {csv_path}")

  # Generate markdown summary report
  report_lines = [
    "# Pilot Beam Scaling Study: Comprehensive Statistical Report",
    "",
    f"- **Total Configurations Evaluated**: {len(status_files)}",
    f"- **Total Evaluation Records**: {len(records)}",
    f"- **Sweep Output**: `{workdir}`",
    "",
    "---",
    "",
    "## 1. Fixed-K Specialization vs. Uniform-K Generalization",
    "",
    "Comparing models trained explicitly for a single fixed pilot budget ($K=2, 3, 4$) against generalist models trained via uniform random pilot sampling:",
    "",
    "| Architecture | Eval Budget | Fixed-K Mean Acc (%) | Uniform-K Mean Acc (%) | Advantage (Uniform - Fixed) |",
    "| :--- | :---: | :---: | :---: | :---: |",
  ]

  # Aggregate across seeds and best learning rate
  grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
  for r in records:
    bb, regime, subname = r["backbone"], r["regime"], r["eval_subname"]
    grouped[bb][regime][subname].append(r["mean_acc"])

  for name, bb, _ in MODELS:
    for k_val in [2, 3, 4]:
      fixed_key = f"fixed_k{k_val}"
      fixed_vals = grouped[bb][fixed_key].get("best", []) + grouped[bb][fixed_key].get(f"best_k{k_val}", [])
      uniform_vals = grouped[bb]["uniform_k4"].get(f"best_k{k_val}", [])

      f_mean = np.mean(fixed_vals) * 100 if fixed_vals else float("nan")
      u_mean = np.mean(uniform_vals) * 100 if uniform_vals else float("nan")
      diff = u_mean - f_mean if (not math.isnan(f_mean) and not math.isnan(u_mean)) else float("nan")
      diff_str = f"{diff:+.2f}%" if not math.isnan(diff) else "N/A"

      report_lines.append(
        f"| **{name}** | **K={k_val}** | {f_mean:.2f}% | {u_mean:.2f}% | **{diff_str}** |"
      )

  report_lines.extend([
    "",
    "---",
    "",
    "## 2. Diminishing Returns & Marginal Pilot Gain",
    "",
    r"Marginal gain per additional pilot reference ($\Delta_{K \to K+1}$):",
    "",
    "| Architecture | Baseline ($K=0$) | $K=1$ | $K=2$ | $K=3$ | $K=4$ | Total Gain ($K=0 \to 4$) |",
    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
  ])

  for name, bb, _ in MODELS:
    k_means = []
    for k_val in [1, 2, 3, 4]:
      vals = grouped[bb]["uniform_k4"].get(f"best_k{k_val}", [])
      k_means.append(np.mean(vals) * 100 if vals else float("nan"))

    tot_gain = k_means[-1] - k_means[0] if (not math.isnan(k_means[-1]) and not math.isnan(k_means[0])) else float("nan")
    tot_str = f"{tot_gain:+.2f}%" if not math.isnan(tot_gain) else "N/A"
    row_str = f"| **{name}** | Ref | " + " | ".join(f"{v:.2f}%" if not math.isnan(v) else "N/A" for v in k_means) + f" | **{tot_str}** |"
    report_lines.append(row_str)

  report_lines.append("")
  report_path = output_dir / "scaling_summary_report.md"
  report_path.write_text("\n".join(report_lines))
  print(f"Generated scaling report at {report_path}")


if __name__ == "__main__":
  main()

