"""``csc-generate`` -- produce one or more v2 dataset shards.

One invocation writes one ``(split, Cn2)`` shard, so a full dataset is a loop in a shell script and
every shard is independently restartable.  That is deliberate: generation is the long pole, and a
scheme where one crash loses a day's work is not one anybody uses twice.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

#: The turbulence grid the study uses, weakest to strongest.  Defined in :mod:`csc.cn2` so the
#: generator, the dataset registry and the data configs cannot drift apart.
from csc.cn2 import CN2_GRID

__all__ = ["CN2_GRID", "main"]


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog="csc-generate",
    description="Generate one v2 dataset shard.",
  )
  parser.add_argument("--out", help="output .h5 path")
  parser.add_argument("--split", choices=("train", "val", "test"))
  parser.add_argument("--cn2", type=float, help="turbulence strength, m^-2/3")
  parser.add_argument("--realizations", type=int, help="how many realizations in this shard")
  parser.add_argument(
    "--seed-start",
    type=int,
    default=None,
    help="first medium seed of this shard; defaults to the block --shard-index selects",
  )
  parser.add_argument(
    "--shard-index",
    type=int,
    default=0,
    help="this shard's position in the dataset, which picks a disjoint seed block",
  )
  parser.add_argument("--preset", default="study", help="study, medium, small or smoke")
  parser.add_argument(
    "--alphabet",
    default="subsets",
    choices=("subsets", "single_mode"),
    help="what a class is: every non-empty subset of the modes (the default, and what the "
    "companion note describes), or one character per mode -- the classical mode-classification "
    "task, and the natural easy control for the superposition study",
  )
  parser.add_argument("--resolution", type=int, default=None, help="override the solver grid")
  parser.add_argument("--dx", type=float, default=None,
                      help="override the transverse grid spacing, metres (keep resolution*dx "
                           "and sensor_pool*dx fixed to keep the same aperture and detector pixel)")
  parser.add_argument("--pml-width", type=int, default=None,
                      help="override the absorbing-boundary width, pixels per side")
  parser.add_argument("--nz", type=int, default=None, help="override the number of z steps")
  parser.add_argument(
    "--dz",
    type=float,
    default=None,
    help="override the longitudinal step spacing, metres (keep nz*dz fixed for the same path length)",
  )
  parser.add_argument("--pilots", type=int, default=None, help="reference beams per sample")
  parser.add_argument("--sensor-pool", type=int, default=None, help="detector binning")
  parser.add_argument(
    "--pilot-rho",
    type=float,
    default=None,
    help="turbulence correlation rho in [0, 1] between symbol medium and pilot medium (E7)",
  )
  parser.add_argument(
    "--copy-symbol-from",
    type=str,
    default=None,
    help="existing reference shard to copy psi_symbol, seeds and coeffs from (only propagates pilots)",
  )
  parser.add_argument("--amp-sigma", type=float, default=None, help="transmitter amplitude jitter")
  parser.add_argument("--phase-sigma", type=float, default=None, help="transmitter phase jitter")
  parser.add_argument(
    "--compress",
    default="none",
    choices=("none", "gzip", "lzf"),
    help="HDF5 filter for the field arrays.  None by default: speckle is high-entropy, so gzip "
    "measures 1.08x while writing at 46 MB/s against 6 GB/s uncompressed -- 135x slower to save "
    "7%%, on the generator's critical path",
  )
  parser.add_argument(
    "--print-plan",
    action="store_true",
    help="print the whole dataset layout as TSV and exit; --train/--val/--test give the sizes",
  )
  parser.add_argument("--train", type=int, default=0, help="train realizations, for --print-plan")
  parser.add_argument("--val", type=int, default=0, help="val realizations, for --print-plan")
  parser.add_argument("--test", type=int, default=0, help="test realizations, for --print-plan")
  parser.add_argument(
    "--cn2-grid",
    nargs="*",
    type=float,
    default=None,
    help="turbulence levels for --print-plan; defaults to the study grid",
  )
  parser.add_argument(
    "--all",
    action="store_true",
    help="generate the whole dataset -- every (split, Cn2) shard -- instead of one, scheduling "
    "them across --gpus",
  )
  parser.add_argument("--out-dir", default=None, help="root directory for --all")
  parser.add_argument(
    "--gpus",
    default="0",
    help="devices for --all: '0-15', '0,1', '0-3,8-11'.  One shard per device at a time.",
  )
  parser.add_argument(
    "--jobs-per-gpu",
    type=int,
    default=1,
    help="shards per device.  One by default: a solve saturates a card, and two co-tenants mostly "
    "halve each other's throughput rather than doubling it",
  )
  parser.add_argument(
    "--estimate",
    action="store_true",
    help="print the size and workload of the dataset --train/--val/--test describe, and exit",
  )
  parser.add_argument("--quiet", action="store_true")
  return parser


def estimate(args) -> int:
  """Report how much disk and how many solves a dataset would cost.

  Worth running before committing a node to a week of generation.  ``--pilots`` is the largest
  single lever: each one is a full propagated field, so the default of zero is the difference
  between 117 GB and 585 GB at the study grid.

  Args:
    args: parsed arguments; needs the split counts and optionally ``--cn2-grid``.

  Returns:
    Process exit status.
  """
  import dataclasses as _dc

  from csc.generate.config import PRESETS

  counts = {"train": args.train, "val": args.val, "test": args.test}
  if not any(counts.values()):
    raise SystemExit("--estimate needs at least one of --train/--val/--test")

  base = PRESETS[args.preset]
  if args.pilots is not None:
    base = _dc.replace(base, n_pilots=args.pilots)
  grid = tuple(args.cn2_grid) if args.cn2_grid else CN2_GRID
  report = base.estimate(counts, len(grid))

  def gb(value: int) -> str:
    return f"{value / 1e9:,.1f} GB" if value < 1e12 else f"{value / 1e12:,.2f} TB"

  print(
    f"preset {args.preset}: {base.output_resolution}^2 x {base.nz} steps, "
    f"{base.n_pilots} pilots, {base.num_classes} classes"
  )
  print(
    f"grid   {len(grid)} Cn2 levels x "
    f"({args.train} train + {args.val} val + {args.test} test) realizations"
  )
  print()
  print(f"  shards           {report['shards']:>12,}")
  print(f"  samples          {report['samples']:>12,}")
  solves_note = "symbol + pilots" if base.n_pilots else "one per sample"
  print(f"  field solves     {report['field_solves']:>12,}   ({solves_note})")
  print(f"  raw arrays       {gb(report['bytes_raw']):>12}")
  print(f"  on disk          {gb(report['bytes_stored']):>12}   (uncompressed; gzip saves 7%)")
  print(
    f"  memmap pack      {gb(report['bytes_pack']):>12}   (float16 intensity, what training reads)"
  )
  print()
  print(f"  per shard        {gb(report['bytes_stored'] // max(report['shards'], 1)):>12}")
  print(f"  per sample       {base.bytes_per_sample() / 1e6:>9.1f} MB")

  # Pilots are the one knob worth quoting a counterfactual for, in whichever direction the caller
  # is standing: they are four fifths of the bytes and four fifths of the solves, and they buy
  # exactly one thing -- conditioning on the symbol's own channel.
  print()
  if base.n_pilots:
    without = _dc.replace(base, n_pilots=0).estimate(counts, len(grid))
    share = 1 - without["bytes_raw"] / report["bytes_raw"]
    print(
      f"  pilots are {share:.0%} of it; --pilots 0 gives {gb(without['bytes_stored'])} "
      "and still supports scope=same_cn2"
    )
  else:
    with_pilots = _dc.replace(base, n_pilots=4).estimate(counts, len(grid))
    print(
      f"  no pilots stored; --pilots 4 would cost {gb(with_pilots['bytes_stored'])} "
      f"and {with_pilots['field_solves']:,} solves, and is only needed for scope=same_realization"
    )
  return 0


def generate_dataset(args) -> int:
  """Generate every shard of a dataset, scheduled across the devices on this node.

  Generation is embarrassingly parallel: each shard is an independent set of solves writing its own
  file, so the only shared state is the seed layout -- and that is decided up front by
  ``plan_shards`` rather than negotiated between workers.  The same pool and scheduler that run a
  training sweep run this, so the concurrency bound, the per-job device assignment and the
  resumability all behave identically.

  Args:
    args: parsed command-line arguments; needs ``out_dir``, the split counts and ``gpus``.

  Returns:
    Process exit status: 0 when every shard was written.
  """
  import sys as _sys

  from csc.generate.config import PRESETS
  from csc.generate.run import plan_shards
  from csc.parallel.backends import LocalBackend
  from csc.parallel.scheduler import GpuPool, Job, JobStatus, Scheduler

  from .sweep import parse_devices

  if args.out_dir is None:
    raise SystemExit("--all needs --out-dir")
  counts = {"train": args.train, "val": args.val, "test": args.test}
  if not any(counts.values()):
    raise SystemExit("--all needs at least one of --train/--val/--test")

  config = PRESETS[args.preset]
  grid = tuple(args.cn2_grid) if args.cn2_grid else CN2_GRID
  plan = plan_shards(counts, grid, config.num_classes)

  out_dir = Path(args.out_dir)
  devices = parse_devices(args.gpus)
  pool = GpuPool(devices, jobs_per_gpu=args.jobs_per_gpu)

  jobs, skipped = [], 0
  for entry in plan:
    path = out_dir / entry["split"] / f"csc-v2_cn2-{entry['cn2']:.6e}_{entry['split']}.h5"
    if path.exists():
      # Shards are independent files, so a finished one is finished: re-running is the resume.
      skipped += 1
      continue
    command = [
      _sys.executable,
      "-m",
      "csc.launch.generate",
      "--out",
      str(path),
      "--preset",
      args.preset,
      "--split",
      entry["split"],
      "--cn2",
      repr(entry["cn2"]),
      "--realizations",
      str(entry["n_realizations"]),
      "--seed-start",
      str(entry["seeds"].start),
      "--alphabet",
      args.alphabet,
      "--quiet",
    ]
    # Every flag that shapes what a shard *contains* has to reach the child.  One that does not is
    # silently ignored, and the parallel path writes something different from the sequential one.
    for flag, value in (
      ("--resolution", args.resolution),
      ("--dx", args.dx),
      ("--pml-width", args.pml_width),
      ("--nz", args.nz),
      ("--dz", args.dz),
      ("--pilots", args.pilots),
      ("--sensor-pool", args.sensor_pool),
      ("--pilot-rho", args.pilot_rho),
      ("--amp-sigma", args.amp_sigma),
      ("--phase-sigma", args.phase_sigma),
      ("--compress", args.compress),
    ):
      if value is not None:
        command += [flag, str(value)]
    jobs.append(
      Job(
        name=f"{entry['split']}_cn2-{entry['cn2']:.1e}",
        command=command,
        metadata={"split": entry["split"], "cn2": entry["cn2"]},
      )
    )

  print(
    f"{len(plan)} shards ({skipped} already written) | {len(devices)} devices "
    f"x {args.jobs_per_gpu} = {len(pool)} slots",
    flush=True,
  )
  if not jobs:
    print("nothing to do", flush=True)
    return 0

  done = 0

  def on_event(kind, job, result) -> None:
    nonlocal done
    if kind == "launched":
      return
    done += 1
    mark = "ok  " if result.status == JobStatus.DONE else f"FAIL({result.returncode})"
    print(
      f"[{done:>3}/{len(jobs)}] {mark} {job.name} gpu={','.join(map(str, result.devices))} "
      f"{result.seconds / 60:.1f} min",
      flush=True,
    )

  backend = LocalBackend(out_dir / "logs", jobs_per_gpu=args.jobs_per_gpu)
  results = Scheduler(pool, backend, poll_interval=2.0, on_event=on_event).run(jobs)

  failures = [r for r in results if r.status != JobStatus.DONE]
  print(f"\n{len(results) - len(failures)}/{len(results)} shards written", flush=True)
  for result in failures:
    print(f"  FAILED {result.name} -- {out_dir / 'logs' / (result.name + '.log')}", flush=True)
  return 1 if failures else 0


def print_plan(args) -> int:
  """Emit the dataset layout as TSV: one line per shard, with its disjoint seed block.

  A shell script consumes this rather than recomputing the arithmetic, because the offsets are a
  cumulative sum over shards of differing size and duplicating that in bash is how two splits end
  up sharing a medium.
  """
  from csc.generate.config import PRESETS
  from csc.generate.run import plan_shards

  num_classes = PRESETS[args.preset].num_classes
  grid = tuple(args.cn2_grid) if args.cn2_grid else CN2_GRID
  counts = {"train": args.train, "val": args.val, "test": args.test}
  if not any(counts.values()):
    raise SystemExit("--print-plan needs at least one of --train/--val/--test")

  print("index\tsplit\tcn2\trealizations\tseed_start")
  for entry in plan_shards(counts, grid, num_classes):
    print(
      f"{entry['shard_index']}\t{entry['split']}\t{entry['cn2']:.6e}\t"
      f"{entry['n_realizations']}\t{entry['seeds'].start}"
    )
  return 0


def main(argv: list[str] | None = None) -> int:
  args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)

  if args.print_plan:
    return print_plan(args)
  if args.estimate:
    return estimate(args)
  if args.all:
    return generate_dataset(args)

  from csc.generate.config import PRESETS
  from csc.generate.run import generate_shard, report_progress

  missing = [n for n in ("out", "split", "cn2", "realizations") if getattr(args, n) is None]
  if missing:
    raise SystemExit("missing required arguments: " + ", ".join("--" + m for m in missing))

  if args.preset not in PRESETS:
    raise SystemExit(f"unknown preset {args.preset!r}; choose from {sorted(PRESETS)}")
  config = PRESETS[args.preset]

  if args.alphabet == "single_mode":
    from csc.alphabet import single_mode_alphabet

    # The alphabet is the *only* thing that changes: same beams, same channel, same grid.  The
    # gap between this and the subset code is the cost of separating overlapping modes rather
    # than recognising one.
    overrides_alphabet = {"alphabet": single_mode_alphabet(config.modes)}
  else:
    overrides_alphabet = {}

  overrides = {
    "resolution": args.resolution,
    "dx": args.dx,
    "pml_width": args.pml_width,
    "nz": args.nz,
    "dz": args.dz,
    "n_pilots": args.pilots,
    "sensor_pool": args.sensor_pool,
    "pilot_rho": args.pilot_rho,
    "coeff_amp_sigma": args.amp_sigma,
    "coeff_phase_sigma": args.phase_sigma,
  }
  config = dataclasses.replace(
    config,
    **{k: v for k, v in overrides.items() if v is not None},
    **overrides_alphabet,
  )

  num_classes = config.num_classes
  # Uniform-size fallback only.  When splits differ in size the blocks differ in length, and
  # multiplying an index by a size overlaps -- so the shell scripts read the layout from
  # ``--print-plan`` and pass an explicit --seed-start.
  seed_start = (
    args.seed_start
    if args.seed_start is not None
    else args.shard_index * args.realizations * num_classes
  )

  out = Path(args.out)
  if not args.quiet:
    n_seeds = args.realizations * num_classes
    print(
      f"{out.name}: {args.split} cn2={args.cn2:.2e} "
      f"{args.realizations} realizations x {num_classes} {config.symbols.kind} classes, "
      f"seeds [{seed_start}, {seed_start + n_seeds}) | "
      f"grid {config.resolution}^2 x {config.nz} -> {config.output_resolution}^2, "
      f"{config.n_pilots} pilots (rho={config.pilot_rho:g})",
      flush=True,
    )

  path = generate_shard(
    out,
    config,
    split=args.split,
    cn2=args.cn2,
    n_realizations=args.realizations,
    seed_start=seed_start,
    progress=None if args.quiet else report_progress(out.stem),
    compression=None if args.compress == "none" else args.compress,
    copy_symbol_from=args.copy_symbol_from,
  )
  size_mb = path.stat().st_size / 1e6
  print(f"wrote {path} ({size_mb:.1f} MB)", flush=True)
  return 0


if __name__ == "__main__":  # pragma: no cover
  raise SystemExit(main())
