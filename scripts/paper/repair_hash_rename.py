#!/usr/bin/env python3
"""One-off repair after the `pilot_subset` field changed every config hash (2026-10-19).

For every run directory whose name hash differs from the (fixed) `config_hash` of its config:
  * finished (DONE) and no finished run under the restored name -> renamed to the restored name
    (an unfinished directory already at that name is moved to the stale area first);
  * anything else (duplicate of a finished run, FAILED, killed RUNNING) -> moved to
    `runs/_stale_hash/<same relative path>`.  Nothing is deleted.

Usage:  python scripts/paper/repair_hash_rename.py [--apply]
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from csc.configs.serialize import config_hash, read_json

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
STALE = RUNS / "_stale_hash"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--apply", action="store_true")
  args = ap.parse_args()
  counts = {"rename": 0, "stale": 0, "stale_target": 0}
  for cfg in sorted((RUNS / "pilot_study").glob("*/*/*/seed*/*/config.json")):
    run = cfg.parent
    prefix, _, name_hash = run.name.rpartition("-")
    fixed = config_hash(read_json(cfg))
    if fixed == name_hash:
      continue
    target = run.parent / f"{prefix}-{fixed}"
    done = (run / "DONE").exists()
    target_done = (target / "DONE").exists()
    if done and not target_done:
      if target.exists():
        dest = STALE / target.relative_to(RUNS)
        print("STALE-TARGET", target.relative_to(RUNS))
        counts["stale_target"] += 1
        if args.apply:
          dest.parent.mkdir(parents=True, exist_ok=True)
          shutil.move(str(target), str(dest))
      print("RENAME", run.relative_to(RUNS), "->", target.name)
      counts["rename"] += 1
      if args.apply:
        run.rename(target)
        (target / "config_hash.txt").write_text(fixed + "\n")
        (target / "RENAMED_FROM.txt").write_text(
          f"{run.name}\nrenamed by scripts/paper/repair_hash_rename.py: hash fix for pilot_subset\n")
    else:
      dest = STALE / run.relative_to(RUNS)
      counts["stale"] += 1
      if args.apply:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(run), str(dest))
  print(counts, "(dry run)" if not args.apply else "(applied)")


if __name__ == "__main__":
  main()

