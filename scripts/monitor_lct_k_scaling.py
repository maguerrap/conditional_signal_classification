#!/usr/bin/env python3
"""Monitor progress of the 480-run LCT Pilot Scaling Sweep."""

from __future__ import annotations

import argparse
import datetime
import sqlite3
import sys
from collections import Counter
from pathlib import Path


def format_duration(seconds: float) -> str:
  if seconds < 60:
    return f"{seconds:.0f}s"
  minutes = seconds / 60
  if minutes < 60:
    return f"{minutes:.1f}m"
  hours = minutes / 60
  return f"{hours:.2f}h"


def main():
  parser = argparse.ArgumentParser(description="Monitor LCT Pilot Scaling sweep progress.")
  parser.add_argument(
      "--workdir",
      type=Path,
      default=Path("runs/exhaustive_13cn2_lct_k_scaling"),
      help="Workdir containing sweep.db",
  )
  args = parser.parse_args()

  db_path = args.workdir / "sweep.db"
  if not db_path.exists():
    print(f"Database {db_path} does not exist yet.")
    return 1

  con = sqlite3.connect(db_path)
  cur = con.cursor()

  try:
    cur.execute("SELECT status, count(*) FROM jobs GROUP BY status")
    counts = dict(cur.fetchall())
  except Exception as e:
    print(f"Error querying jobs: {e}")
    con.close()
    return 1

  total = sum(counts.values())
  done = counts.get("done", 0)
  running = counts.get("running", 0)
  pending = counts.get("pending", 0)
  failed = counts.get("failed", 0)

  print("=" * 70)
  print(f"  LCT Pilot Scaling Sweep Progress: {args.workdir}")
  print("=" * 70)
  pct = (done / total * 100) if total > 0 else 0
  print(f"Total: {total} | Done: {done} ({pct:.1f}%) | Running: {running} | Pending: {pending} | Failed: {failed}")

  # Check active running jobs
  if running > 0:
    cur.execute(
        "SELECT devices, datetime(updated_at, 'unixepoch'), name FROM jobs WHERE status='running' ORDER BY updated_at"
    )
    rows = cur.fetchall()
    print(f"\n--- Active Jobs ({len(rows)}) ---")
    for devices, update_time, name in rows[:12]:
      short_name = name.split("coarse50/")[-1] if "coarse50/" in name else name
      dev_str = str(devices if devices is not None else "?")
      print(f"  GPU {dev_str:4s} | Started {update_time} | {short_name}")
    if len(rows) > 12:
      print(f"  ... and {len(rows) - 12} more running jobs.")

  # Check per-backbone progress
  cur.execute("SELECT name, status FROM jobs")
  all_jobs = cur.fetchall()
  bb_counts = Counter()
  bb_done = Counter()
  k_counts = Counter()
  k_done = Counter()

  for name, status in all_jobs:
    # Match coarse50_ or coarse50/
    for sep in ("coarse50/", "coarse50_"):
      if sep in name:
        parts = name.split(sep)[-1].split("/") if "/" in name.split(sep)[-1] else name.split(sep)[-1].split("_")
        # Structure: <bb>_<arm>_<k>_<lr>_<seed>...
        # Let's extract bb and k from known models
        for title, model_id, _ in [
            ("ResNet-18", "resnet", None),
            ("ShuffleNet-V2", "shufflenet", None),
            ("CNN-6", "cnn", None),
            ("MLP-Mixer", "mixer", None),
            ("ViT-Tiny", "vit", None),
            ("Swin-Tiny", "swin", None),
            ("ConvNeXt-Femto", "convnext", None),
            ("Modal Projection", "modal_projection", None),
        ]:
          if name.startswith(f"exhaustive_13cn2_lct_k_sweep_coarse50_{model_id}") or f"/{model_id}/" in name:
            bb = model_id
            break
        else:
          bb = parts[0]

        for k_str in ("k1", "k2", "k3", "k4"):
          if f"_{k_str}_" in name or f"_{k_str}/" in name:
            k_val = k_str.upper()
            break
        else:
          k_val = "K=?"

        bb_counts[bb] += 1
        k_counts[k_val] += 1
        if status == "done":
          bb_done[bb] += 1
          k_done[k_val] += 1
        break

  print("\n--- Progress by Backbone ---")
  for bb in sorted(bb_counts.keys()):
    d = bb_done[bb]
    t = bb_counts[bb]
    print(f"  {bb:18s}: {d:3d} / {t:3d} ({d/t*100:5.1f}%)")

  print("\n--- Progress by Pilot Budget (K) ---")
  for k in sorted(k_counts.keys()):
    d = k_done[k]
    t = k_counts[k]
    print(f"  {k:18s}: {d:3d} / {t:3d} ({d/t*100:5.1f}%)")

  # Throughput & ETA estimation
  cur.execute(
      "SELECT seconds FROM jobs WHERE status='done' AND seconds IS NOT NULL"
  )
  done_rows = cur.fetchall()
  if len(done_rows) >= 5:
    durations = [r[0] for r in done_rows if r[0] and r[0] > 0]
    if durations:
      avg_dur = sum(durations) / len(durations)
      # 32 concurrent slots
      effective_slot_rate = 32.0 / avg_dur * 60.0  # jobs / min
      rem_jobs = pending + running
      eta_min = rem_jobs / effective_slot_rate if effective_slot_rate > 0 else 0
      print("\n--- Throughput & ETA ---")
      print(f"  Average Job Duration: {format_duration(avg_dur)}")
      print(f"  Throughput (32 slots): {effective_slot_rate:.2f} jobs/min")
      print(f"  Estimated Time Left  : {format_duration(eta_min * 60)}")

  con.close()
  print("=" * 70)
  return 0


if __name__ == "__main__":
  sys.exit(main())
