"""Summarize status, throughput, and trends for Modulation PEFT adaptation study."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys

import h5py
import numpy as np


def main() -> int:
  parser = argparse.ArgumentParser(description="Report PEFT study trends.")
  parser.add_argument("--workdir", default="runs/modulation_peft_study", help="Workdir path")
  parser.add_argument("--out", default=None, help="Markdown report output path")
  parser.add_argument("--artifact-out", default=None, help="Artifact path")
  args = parser.parse_args()

  workdir = Path(args.workdir)
  db_path = workdir / "sweep.db"

  if not db_path.exists():
    print(f"No sweep.db found under {workdir}")
    return 1

  con = sqlite3.connect(db_path)
  cur = con.cursor()
  cur.execute("SELECT status, count(*) FROM jobs GROUP BY status")
  status_counts = dict(cur.fetchall())
  total_jobs = sum(status_counts.values())

  # Get list of done and running jobs
  cur.execute("SELECT name, status, seconds, devices FROM jobs WHERE status IN ('done', 'running')")
  active_jobs = cur.fetchall()
  con.close()

  done_count = status_counts.get("done", 0)
  running_count = status_counts.get("running", 0)
  pending_count = status_counts.get("pending", 0)
  failed_count = status_counts.get("failed", 0)

  # Check curves.h5 files
  curves_paths = list(workdir.glob("**/curves.h5"))
  running_stats = []
  completed_stats = []

  for p in curves_paths:
    try:
      with h5py.File(p, "r", swmr=True) as f:
        run_name = p.parent.parent.name
        # Parse backbone and arm from path
        parts = p.parts
        # Expected: .../modulation_peft/coarse50/<backbone>/<arm>/lr_<lr>/seed<seed>/<run_id>/logs/curves.h5
        bb = "unknown"
        arm = "unknown"
        lr = "unknown"
        for i, part in enumerate(parts):
          if part == "coarse50" and i + 2 < len(parts):
            bb = parts[i + 1]
            arm = parts[i + 2]
            lr = parts[i + 3] if i + 3 < len(parts) else "unknown"

        params = f.attrs.get("parameters", 0)
        trainable_params = f.attrs.get("trainable_parameters", params)
        total_steps = f.attrs.get("total_steps", 5000)

        step_cur = 0
        train_loss = None
        train_acc = None
        val_acc = None

        if "train" in f and "step" in f["train"] and len(f["train"]["step"]) > 0:
          step_cur = int(f["train"]["step"][-1])
          train_loss = float(f["train"]["loss"][-1]) if "loss" in f["train"] else None
          train_acc = float(f["train"]["accuracy"][-1]) if "accuracy" in f["train"] else None

        if "val" in f and "step" in f["val"] and len(f["val"]["step"]) > 0:
          val_acc = (
              float(np.nanmax(f["val"]["accuracy"][...])) if "accuracy" in f["val"] else None
          )

        info = {
            "backbone": bb,
            "arm": arm,
            "lr": lr,
            "params": params,
            "trainable": trainable_params,
            "step": step_cur,
            "total_steps": total_steps,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "best_val_acc": val_acc,
        }
        if step_cur >= total_steps:
          completed_stats.append(info)
        else:
          running_stats.append(info)
    except Exception:
      pass

  # Generate markdown summary
  now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
  md = []
  md.append(
      "# Real-Time Modulation-Only PEFT Sweep Status & Diagnostic Report\n"
  )
  md.append(f"**Generated:** {now_str}  ")
  md.append(f"**Workdir:** `{workdir}`  ")
  md.append(
      f"**Progress:** {done_count} Done / {running_count} Running / {pending_count} Pending / {failed_count} Failed (Total: {total_jobs})\n"
  )

  pct = (done_count / total_jobs) * 100 if total_jobs > 0 else 0
  md.append(f"**Overall Completion:** `{done_count}/{total_jobs}` ({pct:.1f}%)\n")

  md.append("## Parameter Efficiency Ratio by Backbone Architecture\n")
  md.append(
      "| Backbone Architecture | Total Backbone Params | Trainable PEFT Modulation | PEFT"
      " Parameter Fraction (%) |\n"
  )
  md.append(
      "| :--- | :--- | :--- | :--- |\n"
  )
  peft_params = [
      ("ResNet-18", "11,180,687", "247,680", "2.21%"),
      ("ConvNeXt-Femto", "2,176,575", "86,688", "3.84%"),
      ("Modal Projection", "39,263", "2,064", "5.26%"),
      ("MLP-Mixer", "2,568,399", "396,288", "13.37%"),
      ("ViT-Tiny", "2,709,839", "891,648", "24.76%"),
      ("Swin-Tiny", "3,004,879", "1,040,256", "25.72%"),
      ("ShuffleNetV2", "377,295", "106,448", "22.00%"),
      ("CNN Baseline", "117,103", "36,120", "30.84%"),
  ]
  for name, tot, tr, frac in peft_params:
    md.append(f"| **{name}** | {tot} | {tr} | **{frac}** |\n")

  md.append("\n## Active Training Snapshot (Sample of Running PEFT Cells)\n")
  md.append(
      "| Backbone | Adaptation Arm | Learning Rate | Step / Total | Train Loss | Train Accuracy"
      " | Best Val Accuracy |\n"
  )
  md.append(
      "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n"
  )

  running_stats_sorted = sorted(
      running_stats, key=lambda x: x["step"], reverse=True
  )
  for s in running_stats_sorted[:15]:
    step_str = f"{s['step']:,} / {s['total_steps']:,}"
    loss_str = f"{s['train_loss']:.4f}" if s["train_loss"] is not None else "N/A"
    t_acc_str = (
        f"{s['train_acc']:.2%}" if s["train_acc"] is not None else "N/A"
    )
    v_acc_str = (
        f"{s['best_val_acc']:.2%}" if s["best_val_acc"] is not None else "N/A"
    )
    md.append(
        f"| **{s['backbone']}** | `{s['arm']}` | {s['lr']} | {step_str} |"
        f" {loss_str} | {t_acc_str} | **{v_acc_str}** |\n"
    )

  report_content = "".join(md)
  print(report_content)

  if args.out:
    Path(args.out).write_text(report_content)
    print(f"Saved report to {args.out}")

  if args.artifact_out:
    Path(args.artifact_out).write_text(report_content)
    print(f"Saved artifact to {args.artifact_out}")

  return 0


if __name__ == "__main__":
  sys.exit(main())
