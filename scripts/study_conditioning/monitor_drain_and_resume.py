#!/usr/bin/env python3
"""Drain and Resume Master Orchestrator for 13-Level Exhaustive Conditioning Sweep.

Monitors currently running orphaned training processes until they finish and write their
DONE sentinels, syncs their completion to sweep.db, and then cleanly relaunches the master
sweep script across all 16 GPUs (32 slots) for the remaining pending jobs.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

WORKDIR = Path("runs/exhaustive_13cn2_lrsweep")
SWEEP_DB = WORKDIR / "sweep.db"
SCRIPT_PATH = "scripts/study_conditioning/09_exhaustive_13cn2_lrsweep.sh"


def get_active_train_pids() -> dict[int, str]:
  """Return map of pid -> run_id for active csc.launch.train processes."""
  try:
    ps = subprocess.check_output(["ps", "-ef"]).decode()
  except Exception:
    return {}
  active = {}
  for line in ps.splitlines():
    if "csc.launch.train" in line:
      parts = line.split()
      if len(parts) > 1 and parts[1].isdigit():
        pid = int(parts[1])
        m = re.search(r"--run-id\s+([^\s]+)", line)
        if m:
          active[pid] = m.group(1)
  return active


def sync_done_jobs_to_db() -> int:
  """Find any jobs with DONE sentinels on disk not yet marked DONE in sweep.db."""
  if not SWEEP_DB.exists():
    return 0

  con = sqlite3.connect(SWEEP_DB)
  cur = con.cursor()

  updated = 0
  for root, _, files in os.walk(WORKDIR):
    if "DONE" in files:
      name = os.path.basename(root)
      cur.execute("SELECT status FROM jobs WHERE name = ?", (name,))
      row = cur.fetchone()
      if row and row[0] != "done":
        summary_file = Path(root) / "summary.json"
        seconds = 0.0
        if summary_file.exists():
          try:
            summary = json.loads(summary_file.read_text())
            seconds = float(summary.get("wall_time_s", 0.0))
          except Exception:
            pass
        cur.execute(
            "UPDATE jobs SET status = 'done', returncode = 0, seconds = ?,"
            " updated_at = ? WHERE name = ?",
            (seconds, time.time(), name),
        )
        updated += 1
        print(
            f"[{time.strftime('%X')}] Synced {name} to DONE in DB (wall"
            f" time: {seconds:.1f}s)",
            flush=True,
        )

  if updated > 0:
    con.commit()
  con.close()
  return updated


def main():
  print(
      f"[{time.strftime('%X')}] Starting Drain-and-Resume Watcher for"
      f" {WORKDIR}...",
      flush=True,
  )
  sync_done_jobs_to_db()

  while True:
    active = get_active_train_pids()
    sync_done_jobs_to_db()

    if not active:
      print(
          f"[{time.strftime('%X')}] All in-flight training jobs have"
          " completed cleanly!",
          flush=True,
      )
      break

    print(
        f"[{time.strftime('%X')}] Waiting for {len(active)} active training"
        " processes to finish...",
        flush=True,
    )
    time.sleep(15)

  print(
      f"[{time.strftime('%X')}] Final database sync before launching master"
      " sweep...",
      flush=True,
  )
  sync_done_jobs_to_db()

  print(
      f"[{time.strftime('%X')}] Launching master sweep via {SCRIPT_PATH}...",
      flush=True,
  )
  cmd = ["bash", SCRIPT_PATH]
  sys.stdout.flush()
  sys.stderr.flush()
  os.execvp("bash", ["bash", SCRIPT_PATH])


if __name__ == "__main__":
  main()

