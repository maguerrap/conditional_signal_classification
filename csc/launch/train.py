"""``csc-train`` -- the single training entrypoint.

One command trains any model in the zoo, conditional or not, because the config decides everything
and the loop decides nothing.  This replaces four near-identical scripts that differed in about
nine lines each.

**Device selection happens here and nowhere else.**  ``CUDA_VISIBLE_DEVICES`` is read from the
environment the launcher was given, before JAX is imported, which is the only point at which it has
any effect.  The library itself never touches it -- six modules in the legacy codebase set it at
import time, which is what made a 16-GPU host unusable.
"""

from __future__ import annotations

import argparse
import sys

__all__ = ["main"]


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog="csc-train",
    description="Train one experiment from a python config file.",
    epilog=(
      "Any config field can be overridden as --cfg.path.to.field=value, typed against the "
      "dataclass it targets; an unknown path is an error rather than a silent no-op."
    ),
  )
  parser.add_argument("--config", required=True, help="python config file exposing get_config()")
  parser.add_argument("--manifest", required=True, help="dataset manifest.json")
  parser.add_argument(
    "--register",
    action="append",
    default=None,
    metavar="PATH",
    help="config or sweep file to execute first for the dataset names it registers; needed "
    "when --config is a resolved .json, which carries values but no side effects",
  )
  parser.add_argument("--workdir", default="runs", help="root directory for run outputs")
  parser.add_argument("--run-id", default=None, help="run directory name (default: timestamp-hash)")
  parser.add_argument("--resume", action="store_true", help="continue an existing run directory")
  parser.add_argument("--seed", type=int, default=None, help="shorthand for --cfg.train.seed")
  parser.add_argument("--quiet", action="store_true", help="suppress per-interval stdout")
  parser.add_argument(
    "--dry-run",
    action="store_true",
    help="build everything, report the plan, and exit without training",
  )
  return parser


def main(argv: list[str] | None = None) -> int:
  # Overrides are stripped before argparse sees them: argparse would reject `--cfg.optim.lr=3e-4`
  # as an unrecognised flag, and adding every config field to the parser would defeat the point.
  from csc.configs.loader import load_config, parse_override_args

  argv = list(sys.argv[1:] if argv is None else argv)
  overrides, remaining = parse_override_args(argv)
  args = build_parser().parse_args(remaining)

  if args.seed is not None:
    overrides.setdefault("train.seed", str(args.seed))

  config = load_config(args.config, overrides)

  if args.register:
    from csc.configs.loader import replay_for_side_effects

    problems = replay_for_side_effects(args.register)
    for problem in problems:
      print(f"warning: could not replay {problem}", file=sys.stderr)

  # Imported after the config resolves, so a config error costs no accelerator initialisation.
  from csc.data.manifest import DatasetManifest
  from csc.train.trainer import Trainer
  from csc.train.workdir import create_run_directory

  manifest = DatasetManifest.load(args.manifest)

  run = create_run_directory(
    config,
    workdir_root=args.workdir,
    config_source=args.config,
    overrides=overrides,
    run_id=args.run_id,
    resume=args.resume,
  )
  print(f"run directory: {run.root}", flush=True)

  try:
    trainer = Trainer(config, manifest=manifest, run=run, stdout=not args.quiet)
    print((run.artifacts / "model_summary.txt").read_text(), flush=True)

    if args.dry_run:
      run.set_status("DRY_RUN")
      return 0

    result = trainer.train(resume=args.resume)
    run.mark_done(result.to_dict())
    print(
      f"done: {result.steps} steps in {result.wall_time_s}s; "
      f"best {result.best_metric}={result.best_value} at step {result.best_step}",
      flush=True,
    )
  except Exception as exc:
    run.mark_failed(f"{type(exc).__name__}: {exc}")
    raise

  return 0


if __name__ == "__main__":  # pragma: no cover
  raise SystemExit(main())
