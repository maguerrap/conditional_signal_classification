"""``csc-sweep-eval`` -- run evaluation across the GPU pool on this node.

Finds all completed runs in a workdir that have not yet been evaluated,
and distributes their evaluation across the available GPUs in parallel.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from csc.launch.sweep import parse_devices
from csc.parallel.backends import LocalBackend
from csc.parallel.scheduler import GpuPool, Job, JobResult, JobStatus, Scheduler

__all__ = ["build_eval_jobs", "main"]


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog="csc-sweep-eval",
    description="Run evaluation across completed runs in parallel across the GPU pool.",
  )
  parser.add_argument("--workdir", default="runs", help="root directory containing run directories")
  parser.add_argument("--manifest", required=True, help="dataset manifest.json")
  parser.add_argument("--gpus", default="0", help="devices: '0-15', '0,1', '0-3,8-11'")
  parser.add_argument(
    "--jobs-per-gpu",
    type=int,
    default=4,
    help="evaluation jobs per card; evaluation needs much less VRAM than training (default: 4)",
  )
  parser.add_argument("--checkpoint", default="best", help="checkpoint to score: 'best', 'final'")
  parser.add_argument(
    "--k",
    type=int,
    default=None,
    help="override number of reference samples during evaluation (default: model k_max)",
  )
  parser.add_argument(
    "--pilot-char",
    type=int,
    default=None,
    help="override pilot character during evaluation",
  )
  parser.add_argument(
    "--target-fed-oracle",
    action="store_true",
    help="oracle evaluation where pilot character and field match target symbol",
  )
  parser.add_argument(
    "--name",
    default=None,
    help="eval directory subname override",
  )
  parser.add_argument(
    "--register",
    action="append",
    default=None,
    metavar="PATH",
    help="config or data module to register datasets",
  )
  parser.add_argument("--python", default=None, help="python interpreter for child processes")
  parser.add_argument("--poll-interval", type=float, default=1.0)
  parser.add_argument(
    "--dry-run", action="store_true", help="print evaluation jobs that would run, and exit"
  )
  return parser


def find_completed_runs(
  workdir: Path,
  checkpoint: str = "best",
  k: int | None = None,
  name: str | None = None,
  pilot_char: int | None = None,
  target_fed_oracle: bool = False,
) -> list[Path]:
  """Find run directories that finished training and need evaluation."""
  if name is not None:
    subname = name
  elif target_fed_oracle:
    subname = f"{checkpoint}_target_oracle"
  elif pilot_char is not None:
    subname = f"{checkpoint}_char{pilot_char}"
  elif k is not None:
    subname = f"{checkpoint}_k{k}"
  else:
    subname = checkpoint

  runs: list[Path] = []
  for status_file in sorted(workdir.glob("**/STATUS")):
    try:
      import json

      if json.loads(status_file.read_text()).get("status") != "DONE":
        continue
    except Exception:
      continue
    run_dir = status_file.parent
    results_path = run_dir / "eval" / subname / "results.h5"
    if results_path.is_file():
      continue
    if (run_dir / "config.json").is_file():
      if k is not None or pilot_char is not None or target_fed_oracle:
        try:
          import json
          cfg = json.loads((run_dir / "config.json").read_text())
          cond_mech = cfg.get("model", {}).get("conditioning", {}).get("mechanism", "none")
          if cond_mech in ("none", "oracle_cn2", "bn_adapt"):
            continue
        except Exception:
          pass
      runs.append(run_dir)
  return runs


def build_eval_jobs(
  runs: list[Path],
  *,
  manifest: Path,
  checkpoint: str = "best",
  k: int | None = None,
  name: str | None = None,
  pilot_char: int | None = None,
  target_fed_oracle: bool = False,
  register: list[str] | None = None,
  python: str | None = None,
) -> list[Job]:
  """Turn a list of run directories into evaluation jobs."""
  jobs: list[Job] = []
  if name is not None:
    subname = name
  elif target_fed_oracle:
    subname = f"{checkpoint}_target_oracle"
  elif pilot_char is not None:
    subname = f"{checkpoint}_char{pilot_char}"
  elif k is not None:
    subname = f"{checkpoint}_k{k}"
  else:
    subname = checkpoint

  for run_dir in runs:
    job_name = f"eval_{run_dir.name}" if subname == "best" else f"eval_{run_dir.name}_{subname}"
    command = [
      python or sys.executable,
      "-m",
      "csc.launch.eval",
      "--run",
      str(run_dir),
      "--manifest",
      str(manifest),
      "--checkpoint",
      checkpoint,
      "--quiet",
    ]
    if k is not None:
      command.extend(["--k", str(k)])
    if pilot_char is not None:
      command.extend(["--pilot-char", str(pilot_char)])
    if target_fed_oracle:
      command.append("--target-fed-oracle")
    if name:
      command.extend(["--name", str(name)])
    if register:
      for r in register:
        command.extend(["--register", str(r)])
    jobs.append(Job(name=job_name, command=command, metadata={"run_dir": str(run_dir)}))
  return jobs


def main(argv: list[str] | None = None) -> int:
  args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)

  workdir = Path(args.workdir)
  manifest = Path(args.manifest)
  devices = parse_devices(args.gpus)

  unscored_runs = find_completed_runs(
    workdir,
    checkpoint=args.checkpoint,
    k=args.k,
    name=args.name,
    pilot_char=args.pilot_char,
    target_fed_oracle=args.target_fed_oracle,
  )
  print(
    f"Found {len(unscored_runs)} completed run(s) requiring evaluation in {workdir}",
    flush=True,
  )

  if not unscored_runs:
    print("All runs have already been evaluated.", flush=True)
    return 0

  jobs = build_eval_jobs(
    unscored_runs,
    manifest=manifest,
    checkpoint=args.checkpoint,
    k=args.k,
    name=args.name,
    pilot_char=args.pilot_char,
    target_fed_oracle=args.target_fed_oracle,
    register=args.register,
    python=args.python,
  )

  if args.dry_run:
    for job in jobs:
      print(f"  {job.name}: {' '.join(job.command)}")
    return 0

  pool = GpuPool(devices, jobs_per_gpu=args.jobs_per_gpu)
  log_dir = workdir / "sweep_eval_logs"
  # memory_headroom=0.60 gives mem_fraction = 0.60 / 4 = 0.15 (~6 GB per job on 40GB A100)
  backend = LocalBackend(log_dir, jobs_per_gpu=args.jobs_per_gpu, memory_headroom=0.60)

  print(
    f"Scheduling {len(jobs)} evaluation jobs over {len(devices)} device(s) "
    f"x {args.jobs_per_gpu} = {len(pool)} slots...",
    flush=True,
  )

  completed = 0

  def on_event(kind: str, job: Job, result: JobResult | None) -> None:
    nonlocal completed
    if kind == "launched":
      return
    completed += 1
    status_str = "ok  " if result and result.status == JobStatus.DONE else "FAIL"
    sec_str = f"{result.seconds:.1f}s" if result else "0.0s"
    gpu_str = ",".join(map(str, result.devices)) if result else "?"
    print(
      f"[{completed:>3}/{len(jobs)}] {status_str} {job.name} (gpu={gpu_str}, time={sec_str})",
      flush=True,
    )

  scheduler = Scheduler(pool, backend, poll_interval=args.poll_interval, on_event=on_event)
  results = scheduler.run(jobs)

  failures = [r for r in results if r.status != JobStatus.DONE]
  print(f"\nEvaluation summary: {len(results) - len(failures)}/{len(results)} succeeded.", flush=True)

  if failures:
    for f in failures:
      print(f"  FAILED {f.name} (exit code {f.returncode}) -- see {log_dir / (f.name + '.log')}")
    return 1

  return 0


if __name__ == "__main__":
  raise SystemExit(main())

