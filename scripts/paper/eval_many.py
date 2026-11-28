#!/usr/bin/env python3
"""Parallel multi-GPU wrapper for `csc-eval` across a glob of run directories.

Used by Experiment E2b (`--k 0..4 --name best_k{K}`) and Experiment E5
(`--shuffle-pilots --name best_shuffled`). Skips runs where
`<run>/eval/<name>/results.h5` already exists unless `--overwrite` is passed.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

from csc.launch.sweep import parse_devices
from csc.parallel.backends import LocalBackend
from csc.parallel.scheduler import GpuPool, Job, JobStatus, Scheduler

ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
  ap = argparse.ArgumentParser(description="Run csc-eval in parallel across multiple GPUs.")
  ap.add_argument(
    "--runs",
    nargs="+",
    required=True,
    help="run directories or glob patterns matching run directories containing config.json",
  )
  ap.add_argument(
    "--manifest",
    default=str(ROOT / "data" / "v2" / "study50_pilots_hrmix" / "manifest.json"),
    help="dataset manifest.json",
  )
  ap.add_argument("--checkpoint", default="best", help="checkpoint name ('best' or 'final')")
  ap.add_argument("--name", required=True, help="eval subdirectory name under <run>/eval/")
  ap.add_argument("--k", type=int, default=None, help="override eval K")
  ap.add_argument("--pilot-char", type=int, default=None, help="fixed pilot char override")
  ap.add_argument("--shuffle-pilots", action="store_true", help="enable shuffled-pilot null test")
  ap.add_argument("--shuffle-seed", type=int, default=0, help="RNG seed for --shuffle-pilots")
  ap.add_argument(
    "--register",
    default=str(ROOT / "configs" / "sweeps" / "pilot_hypothesis.py"),
    help="config/sweep file to replay for dataset registrations",
  )
  ap.add_argument("--gpus", default="0-15", help="GPU device specification, e.g. '0-15'")
  ap.add_argument("--jobs-per-gpu", type=int, default=2, help="concurrent eval jobs per GPU")
  ap.add_argument("--overwrite", action="store_true", help="re-run even if results.h5 exists")
  return ap


def resolve_runs(patterns: list[str]) -> list[Path]:
  found: list[Path] = []
  seen: set[Path] = set()
  for pat in patterns:
    matches = sorted(glob.glob(pat, recursive=True))
    if not matches and Path(pat).exists():
      matches = [pat]
    for m in matches:
      p = Path(m).resolve()
      if (p / "config.json").is_file() and (p / "DONE").is_file() and p not in seen:
        seen.add(p)
        found.append(p)
  return found


def main() -> int:
  args = build_parser().parse_args()
  runs = resolve_runs(args.runs)
  devices = parse_devices(args.gpus)
  pool = GpuPool(devices, jobs_per_gpu=args.jobs_per_gpu)

  jobs: list[Job] = []
  skipped = 0
  for run_dir in runs:
    out_h5 = run_dir / "eval" / args.name / "results.h5"
    if out_h5.is_file() and not args.overwrite:
      skipped += 1
      continue
    cmd = [
      sys.executable,
      "-m",
      "csc.launch.eval",
      "--run",
      str(run_dir),
      "--manifest",
      str(args.manifest),
      "--checkpoint",
      str(args.checkpoint),
      "--name",
      str(args.name),
      "--register",
      str(args.register),
      "--quiet",
    ]
    if args.k is not None:
      cmd += ["--k", str(args.k)]
    if args.pilot_char is not None:
      cmd += ["--pilot-char", str(args.pilot_char)]
    if args.shuffle_pilots:
      cmd += ["--shuffle-pilots", "--shuffle-seed", str(args.shuffle_seed)]
    jobs.append(Job(name=f"{run_dir.name}_{args.name}", command=cmd))

  print(
    f"eval_many [{args.name}]: {len(runs)} runs ({skipped} already done, {len(jobs)} to run) | "
    f"{len(devices)} GPUs x {args.jobs_per_gpu} = {len(pool)} slots",
    flush=True,
  )
  if not jobs:
    return 0

  done = 0

  def on_event(kind, job, result) -> None:
    nonlocal done
    if kind == "launched":
      return
    done += 1
    mark = "ok  " if result.status == JobStatus.DONE else f"FAIL({result.returncode})"
    print(
      f"[{done:>3}/{len(jobs)}] {mark} {job.name} ({result.seconds:.1f}s)",
      flush=True,
    )

  log_dir = ROOT / "runs" / "pilot_study" / "_eval_many_logs" / args.name
  backend = LocalBackend(log_dir, jobs_per_gpu=args.jobs_per_gpu)
  results = Scheduler(pool, backend, poll_interval=1.0, on_event=on_event).run(jobs)
  failures = [r for r in results if r.status != JobStatus.DONE]
  if failures:
    print(f"FAILED: {len(failures)}/{len(results)} eval jobs", file=sys.stderr)
    return 1
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

