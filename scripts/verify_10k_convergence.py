#!/usr/bin/env python3
"""Verify convergence of all 10,000-step training runs under `runs/pilot_study/*10k*`.

Reads `logs/train_metrics.jsonl`, `logs/eval_metrics.jsonl`, `summary.json`, and
`eval/*/results.h5` for every completed 10k-step run and reports:
  - Final training loss and training accuracy at step 10,000
  - Best validation accuracy and the step at which it was reached
  - Late-training stability: validation accuracy change between steps [6000..7500] and [8500..10000],
    and standard deviation of validation accuracy over the final 4 evaluations (steps 8500..10000)
  - Held-out test accuracy (`test/all_cn2` and strong turbulence `C_n^2 >= 6.0e-8`)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np


def analyze_10k_runs(root: Path = Path("runs/pilot_study"), dataset: str = "hrmix") -> None:
  groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)

  for summary_path in sorted(root.rglob("summary.json")):
    rel = summary_path.relative_to(root).parts
    if len(rel) < 5:
      continue
    tag, bb, arm, seed = rel[0], rel[1], rel[2], rel[3]
    if "10k" not in tag:
      continue
    if dataset == "hrmix" and "hrmix" not in tag:
      continue
    run_dir = summary_path.parent
    if not (run_dir / "DONE").exists():
      continue

    try:
      summary = json.loads(summary_path.read_text())
      if summary.get("steps", 0) < 10000:
        continue

      train_lines = [
        json.loads(line)
        for line in (run_dir / "logs" / "train_metrics.jsonl").read_text().splitlines()
        if line.strip()
      ]
      eval_lines = [
        json.loads(line)
        for line in (run_dir / "logs" / "eval_metrics.jsonl").read_text().splitlines()
        if line.strip()
      ]
    except Exception:
      continue

    if not train_lines or not eval_lines:
      continue

    final_train_loss = float(train_lines[-1]["train/loss"])
    final_train_acc = float(train_lines[-1]["train/accuracy"]) * 100.0
    early_train_loss = float(train_lines[0]["train/loss"])

    val_steps = np.array([int(r["step"]) for r in eval_lines])
    val_accs = np.array([float(r["val/accuracy"]) * 100.0 for r in eval_lines])
    val_losses = np.array([float(r["val/loss"]) for r in eval_lines])

    mid_mask = (val_steps >= 6000) & (val_steps <= 7500)
    late_mask = (val_steps >= 8500) & (val_steps <= 10000)
    mid_val_acc = float(np.mean(val_accs[mid_mask])) if np.any(mid_mask) else float(val_accs[-1])
    late_val_acc = float(np.mean(val_accs[late_mask])) if np.any(late_mask) else float(val_accs[-1])
    late_val_std = float(np.std(val_accs[late_mask])) if np.any(late_mask) else 0.0
    late_val_drift = late_val_acc - mid_val_acc

    test_acc = np.nan
    strong_acc = np.nan
    h5_path = run_dir / "eval" / "best" / "results.h5"
    if h5_path.exists():
      try:
        with h5py.File(h5_path, "r") as f:
          test_acc = float(f["scalars/lg15/res50_bin10/test/all_cn2/accuracy"][()]) * 100.0
          strong_vals = [
            float(f[f"scalars/lg15/res50_bin10/test/cn2_{c}/accuracy"][()]) * 100.0
            for c in ("6.0e-08", "7.0e-08", "7.5e-08", "8.0e-08")
          ]
          strong_acc = float(np.mean(strong_vals))
      except Exception:
        pass

    groups[(tag, bb, arm)].append(
      {
        "seed": seed,
        "early_train_loss": early_train_loss,
        "final_train_loss": final_train_loss,
        "final_train_acc": final_train_acc,
        "best_val_acc": float(np.max(val_accs)),
        "best_step": int(summary.get("best_step") or val_steps[int(np.argmax(val_accs))]),
        "final_val_loss": float(val_losses[-1]),
        "late_val_drift": late_val_drift,
        "late_val_std": late_val_std,
        "test_acc": test_acc,
        "strong_acc": strong_acc,
        "wall_time_s": float(summary.get("wall_time_s", 0.0)),
      }
    )

  print(
    f"{'Tag':34s} | {'Backbone':11s} | {'Arm':18s} | {'N':2s} | "
    f"{'TrainLoss':9s} | {'TrainAcc':8s} | {'BestStep':8s} | "
    f"{'ΔVal(8.5k-7k)':13s} | {'ValStd':6s} | {'Test All Cn2':13s} | {'Strong Cn2':12s}"
  )
  print("-" * 156)
  for (tag, bb, arm), items in sorted(groups.items()):
    n = len(items)
    t_loss = np.mean([x["final_train_loss"] for x in items])
    t_acc = np.mean([x["final_train_acc"] for x in items])
    b_step = int(np.mean([x["best_step"] for x in items]))
    drift = np.mean([x["late_val_drift"] for x in items])
    v_std = np.mean([x["late_val_std"] for x in items])
    test_vals = [x["test_acc"] for x in items if not np.isnan(x["test_acc"])]
    str_vals = [x["strong_acc"] for x in items if not np.isnan(x["strong_acc"])]
    test_str = f"{np.mean(test_vals):5.2f}±{np.std(test_vals):4.2f}%" if test_vals else "N/A"
    strong_str = f"{np.mean(str_vals):5.2f}±{np.std(str_vals):4.2f}%" if str_vals else "N/A"
    print(
      f"{tag:34s} | {bb:11s} | {arm:18s} | {n:2d} | "
      f"{t_loss:9.4f} | {t_acc:7.2f}% | {b_step:8d} | "
      f"{drift:+10.2f} pp | {v_std:5.2f}% | {test_str:13s} | {strong_str:12s}"
    )


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--root", type=Path, default=Path("runs/pilot_study"))
  ap.add_argument(
    "--dataset",
    default="hrmix",
    choices=("hrmix", "all"),
    help="Filter runs by dataset ('hrmix' default, or 'all').",
  )
  args = ap.parse_args()
  analyze_10k_runs(root=args.root, dataset=args.dataset)

