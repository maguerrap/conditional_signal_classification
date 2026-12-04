"""``csc-sweep`` -- run a sweep across the GPUs on this node.

One invocation owns the pool for the duration.  Progress lives in a SQLite file beside the runs, so
the normal way to invoke this is with ``--resume``: a sweep of three hundred runs outlives a login
session, and re-running the whole thing because a node rebooted is not a recovery strategy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

__all__ = ["main", "parse_devices"]


def parse_devices(text: str) -> list[int]:
  """``0-15``, ``0,1,2``, ``0-3,8-11`` -- the forms people actually type."""
  devices: list[int] = []
  for part in text.split(","):
    part = part.strip()
    if not part:
      continue
    if "-" in part:
      start, _, stop = part.partition("-")
      first, last = int(start), int(stop)
      if last < first:
        raise ValueError(f"device range {part!r} runs backwards")
      devices.extend(range(first, last + 1))
    else:
      devices.append(int(part))
  if not devices:
    raise ValueError("no devices were selected")
  if len(set(devices)) != len(devices):
    raise ValueError(f"device list {text!r} repeats a device; it would be over-booked")
  return devices


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog="csc-sweep",
    description="Run a sweep of experiments across the GPUs on this node.",
  )
  parser.add_argument("--sweep", required=True, help="python file exposing get_sweep()")
  parser.add_argument("--manifest", required=True, help="dataset manifest.json")
  parser.add_argument("--workdir", default="runs", help="root directory for run outputs")
  parser.add_argument("--gpus", default="0", help="devices: '0-15', '0,1', '0-3,8-11'")
  parser.add_argument(
    "--jobs-per-gpu", type=int, default=1, help="co-tenants per card; splits its memory"
  )
  parser.add_argument(
    "--devices-per-job", type=int, default=1, help="cards per job, allocated contiguously"
  )
  parser.add_argument("--resume", action="store_true", help="skip cells that already finished")
  parser.add_argument("--retry-failed", action="store_true", help="also re-queue failed cells")
  parser.add_argument(
    "--dry-run", action="store_true", help="print the jobs that would run, and stop"
  )
  parser.add_argument("--poll-interval", type=float, default=2.0)
  parser.add_argument(
    "--launch-delay",
    type=float,
    default=0.0,
    help="seconds to pause between launching jobs, staggering JAX JIT compilation",
  )
  parser.add_argument("--python", default=None, help="interpreter for the child jobs")
  parser.add_argument(
    "--backend",
    default="local",
    choices=("local", "slurm"),
    help="local subprocesses on this node, or sbatch submissions to a cluster",
  )
  parser.add_argument("--partition", default="gpu", help="slurm partition")
  parser.add_argument("--time-limit", default="12:00:00", help="slurm wall clock limit")
  parser.add_argument("--mem", default="64G", help="slurm memory per job")
  parser.add_argument("--cpus-per-task", type=int, default=8, help="slurm cpus per job")
  parser.add_argument("--account", default=None, help="slurm account")
  parser.add_argument(
    "--setup",
    action="append",
    default=None,
    metavar="LINE",
    help="shell line to run before each slurm job, e.g. 'module load cuda/12.2'",
  )
  return parser


def make_backend(args, workdir: Path):
  """The local pool or a SLURM controller.

  Both satisfy the same protocol, so the scheduler above is unchanged either way: the pool still
  bounds *concurrency*, and on SLURM that becomes a limit on how many jobs are queued at once
  rather than on how many cards are busy.
  """
  if args.backend == "slurm":
    from csc.parallel.slurm import SlurmBackend, SlurmConfig

    return SlurmBackend(
      SlurmConfig(
        partition=args.partition,
        gpus_per_job=args.devices_per_job,
        cpus_per_task=args.cpus_per_task,
        memory=args.mem,
        time_limit=args.time_limit,
        account=args.account,
        setup=tuple(args.setup or ()),
      ),
      script_dir=workdir / "slurm_scripts",
      log_dir=workdir / "slurm_logs",
    )

  from csc.parallel.backends import LocalBackend

  return LocalBackend(workdir / "sweep_logs", jobs_per_gpu=args.jobs_per_gpu, env=None)


def main(argv: list[str] | None = None) -> int:
  args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)

  from csc.configs.loader import load_sweep
  from csc.parallel.scheduler import GpuPool, JobStatus, Scheduler
  from csc.parallel.state import SweepState
  from csc.parallel.sweep import build_jobs

  devices = parse_devices(args.gpus)
  workdir = Path(args.workdir)

  configs = load_sweep(args.sweep)
  jobs = build_jobs(
    configs,
    workdir=workdir,
    manifest=Path(args.manifest),
    python=args.python,
    register=Path(args.sweep).resolve(),
  )

  pool = GpuPool(devices, jobs_per_gpu=args.jobs_per_gpu, devices_per_job=args.devices_per_job)
  print(
    f"{len(jobs)} cells | {len(devices)} devices x {args.jobs_per_gpu} = {len(pool)} slots",
    flush=True,
  )

  import os

  from csc.parallel.scheduler import JobResult

  retry_failed = args.retry_failed or (
    args.resume and os.environ.get("CSC_SWEEP_RETRY_FAILED", "1") == "1"
  )
  with SweepState(workdir / "sweep.db") as state:
    state.register(jobs)
    def _live_run_ids() -> set[str]:
      live: set[str] = set()
      proc = Path("/proc")
      if not proc.exists():
        return live
      for entry in proc.iterdir():
        if not entry.name.isdigit():
          continue
        try:
          cmd = (entry / "cmdline").read_bytes().decode("utf-8", errors="ignore").split("\0")
        except OSError:
          continue
        if "csc.launch.train" in cmd and "--run-id" in cmd:
          idx = cmd.index("--run-id")
          if idx + 1 < len(cmd):
            live.add(cmd[idx + 1])
      return live

    def _sync_completed() -> None:
      for job in jobs:
        exp = job.metadata.get("experiment", "")
        run_dir = workdir / exp / job.name if exp else None
        if (
          run_dir is not None
          and (run_dir / "eval" / "best" / "results.h5").exists()
          and (run_dir / "summary.json").exists()
        ):
          state.record(JobResult(job.name, JobStatus.DONE, 0, (), 0.0))

    _sync_completed()
    live_now = _live_run_ids()
    queued = [
      j
      for j in (
        state.pending(jobs, retry_failed=retry_failed)
        if args.resume or retry_failed
        else jobs
      )
      if j.name not in live_now
    ]
    if len(queued) != len(jobs):
      counts = state.summary()
      done = counts.get(JobStatus.DONE, 0)
      failed = counts.get(JobStatus.FAILED, 0)
      note = f"resuming: {done} done"
      if failed:
        note += (
          f", {failed} failed (--retry-failed to re-queue)"
          if not retry_failed
          else f", {failed} failed and re-queued"
        )
      print(f"{note}, {len(queued)} to run", flush=True)

    if args.dry_run:
      for job in queued:
        print(f"  {job.name}\n      {' '.join(job.command)}")
      return 0

    results = []
    if queued:
      backend = make_backend(args, workdir)
      log_dir = workdir / ("slurm_logs" if args.backend == "slurm" else "sweep_logs")
      completed = 0

      def on_event(kind, job, result) -> None:
        nonlocal completed
        if kind == "launched":
          state.mark_running(job.name)
          return
        state.record(result)
        completed += 1
        mark = "ok  " if result.status == JobStatus.DONE else f"FAIL({result.returncode})"
        print(
          f"[{completed:>4}/{len(queued)}] {mark} {job.name} "
          f"gpu={','.join(map(str, result.devices))} {result.seconds / 60:.1f} min",
          flush=True,
        )

      scheduler = Scheduler(
        pool,
        backend,
        poll_interval=args.poll_interval,
        launch_delay=args.launch_delay,
        on_event=on_event,
      )
      results = scheduler.run(queued)
    else:
      log_dir = workdir / ("slurm_logs" if args.backend == "slurm" else "sweep_logs")
      print("nothing new to launch", flush=True)

    import time

    job_names = {j.name for j in jobs}
    while job_names & _live_run_ids():
      time.sleep(args.poll_interval)
    _sync_completed()

    failures = [r for r in results if r.status != JobStatus.DONE]
    print(f"\n{len(results) - len(failures)}/{len(results)} succeeded", flush=True)
    for result in failures:
      print(
        f"  FAILED {result.name} (exit {result.returncode}) -- {log_dir / (result.name + '.log')}",
        flush=True,
      )
    return 1 if failures else 0


if __name__ == "__main__":  # pragma: no cover
  raise SystemExit(main())
