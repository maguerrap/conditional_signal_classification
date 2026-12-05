"""``csc-eval`` -- score a trained checkpoint and write ``results.h5``.

Reads the run's own ``config.json``, so the model it evaluates is by construction the model that
was trained.  There is no second description of the architecture to keep in step with the first.

The same evaluation protocol is applied to every run, so numbers are comparable across the study
rather than only within a run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

__all__ = ["main"]


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog="csc-eval",
    description="Evaluate a trained checkpoint and write results.h5.",
  )
  parser.add_argument("--run", required=True, help="a run directory produced by csc-train")
  parser.add_argument("--manifest", required=True, help="dataset manifest.json")
  parser.add_argument(
    "--checkpoint",
    default="best",
    help="'best', 'final', or a step number",
  )
  parser.add_argument(
    "--datasets",
    nargs="*",
    default=None,
    help="override the datasets in the run's eval config",
  )
  parser.add_argument("--name", default=None, help="subdirectory under <run>/eval/")
  parser.add_argument(
    "--save-predictions",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="store per-sample logits so metrics can be recomputed offline",
  )
  parser.add_argument(
    "--k",
    type=int,
    default=None,
    help="override the number of reference samples K evaluated for conditional models",
  )
  parser.add_argument(
    "--pilot-char",
    type=int,
    default=None,
    help="evaluate with a specific fixed pilot character index",
  )
  parser.add_argument(
    "--target-fed-oracle",
    action="store_true",
    help="oracle evaluation where pilot character and field match target symbol",
  )
  parser.add_argument(
    "--shuffle-pilots",
    action="store_true",
    help="randomly permute pilot tensors across samples within each batch (derangement on realization_id)",
  )
  parser.add_argument(
    "--shuffle-seed",
    type=int,
    default=0,
    help="RNG seed for --shuffle-pilots derangement",
  )
  parser.add_argument(
    "--photons",
    type=float,
    default=None,
    help="evaluate with Poisson shot noise at this photon count per frame (E8)",
  )
  parser.add_argument(
    "--read-sigma",
    type=float,
    default=0.02,
    help="Gaussian read noise sigma when --photons is specified (default: 0.02)",
  )
  parser.add_argument(
    "--register",
    action="append",
    default=None,
    metavar="PATH",
    help="config or sweep file to execute first for the dataset names it registers; needed "
    "for runs launched by csc-sweep, whose config was passed as resolved JSON and so carries "
    "no side effects",
  )
  parser.add_argument("--quiet", action="store_true")
  return parser


def _replay_config_side_effects(
  run_root: Path, *, metadata_path: Path, extra: list[str] | None = None
) -> None:
  """Re-run the config file for the dataset names it registers.

  The original source is preferred over the run's copy because a config that imports a sibling
  (``configs/data/...``) resolves only from its own directory; the copy is the fallback for when
  the checkout has moved on.  See :func:`csc.configs.loader.replay_for_side_effects` for why
  importing is not enough.
  """
  from csc.configs.loader import replay_for_side_effects

  # An explicit --register wins: a run launched by csc-sweep was given resolved JSON, so its
  # directory holds no python config to replay and only the caller knows where the names came
  # from.
  if extra:
    problems = replay_for_side_effects([Path(p) for p in extra])
    for problem in problems:
      print(f"warning: could not replay {problem}", file=sys.stderr)
    if not problems:
      return

  candidates: list[Path] = []
  if metadata_path.is_file():
    source = json.loads(metadata_path.read_text()).get("config_source")
    if source and Path(source).is_file():
      candidates.append(Path(source))
  copy = run_root / "config.py"
  if copy.is_file():
    candidates.append(copy)

  problems: list[str] = []
  for candidate in candidates:
    found = replay_for_side_effects([candidate])
    if not found:
      return
    problems.extend(found)

  if problems:
    print(
      "warning: could not replay the config for its dataset registrations:\n  "
      + "\n  ".join(problems)
      + "\nAny datasets it registered will be unavailable.",
      file=sys.stderr,
    )


def main(argv: list[str] | None = None) -> int:
  args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)

  run_root = Path(args.run)
  config_path = run_root / "config.json"
  if not config_path.is_file():
    raise FileNotFoundError(
      f"{config_path} not found. --run should point at a run directory created by "
      "csc-train, not at a checkpoint."
    )

  from csc.configs.serialize import read_json

  config = read_json(config_path)

  _replay_config_side_effects(
    run_root, metadata_path=run_root / "metadata.json", extra=args.register
  )

  import jax

  cache_dir = Path.home() / ".cache" / "jax_nv_cache"
  try:
    cache_dir.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(cache_dir))
  except Exception:
    pass

  from flax import nnx

  from csc.data.manifest import DatasetManifest
  from csc.eval.evaluator import evaluate_checkpoint
  from csc.models.build import build_model, parameter_count
  from csc.train.checkpoint import CheckpointManager

  if args.k is not None or args.pilot_char is not None or args.target_fed_oracle:
    if not config.model.requires_conditioning:
      print(
        "warning: conditioning override passed for unconditional model; ignoring", file=sys.stderr
      )
    else:
      import dataclasses

      cond_kwargs = {}
      if args.k is not None:
        cond_kwargs["k_eval"] = args.k
        cond_kwargs["k_max"] = max(config.model.conditioning.k_max, args.k)
      if args.pilot_char is not None:
        cond_kwargs["fixed_pilot_char"] = args.pilot_char
        cond_kwargs["k_eval"] = 1
      if args.target_fed_oracle:
        cond_kwargs["target_fed_oracle"] = True
        cond_kwargs["include_target_in_pilots"] = True
        cond_kwargs["k_eval"] = 1
      config = dataclasses.replace(
        config,
        model=dataclasses.replace(
          config.model,
          conditioning=dataclasses.replace(config.model.conditioning, **cond_kwargs),
        ),
      )

  if args.photons is not None:
    import dataclasses

    config = dataclasses.replace(
      config,
      data=dataclasses.replace(
        config.data,
        eval_detector_noise=True,
        augment=dataclasses.replace(
          config.data.augment,
          roll_deg=(0.0, 0.0),
          rotate_deg=None,
          shift_px=(0.0, 0.0),
          crop_frac=None,
          shot_noise_photons=float(args.photons),
          read_sigma=float(args.read_sigma),
        ),
      ),
    )

  manifest = DatasetManifest.load(args.manifest)

  # The architecture comes from the run's own recorded config, so it cannot disagree with what
  # was trained.
  model = build_model(config.model, rngs=nnx.Rngs(config.train.seed))
  manager = CheckpointManager(run_root / "checkpoints")

  if args.checkpoint in ("best", "final"):
    record = manager.restore_named(model, args.checkpoint)
    step = record.get("step", -1)
  else:
    record = manager.restore(model, int(args.checkpoint))
    step = record.get("step", int(args.checkpoint))
  model.eval()

  metadata = {}
  metadata_path = run_root / "metadata.json"
  if metadata_path.is_file():
    metadata = json.loads(metadata_path.read_text())

  default_subname = args.checkpoint
  if args.k is not None:
    default_subname = f"{args.checkpoint}_k{args.k}"
  if args.pilot_char is not None:
    default_subname = f"{args.checkpoint}_char{args.pilot_char}"
  if args.target_fed_oracle:
    default_subname = f"{args.checkpoint}_target_oracle"
  if args.shuffle_pilots:
    default_subname = f"{args.checkpoint}_shuffled"
  subname = args.name or default_subname
  output_dir = run_root / "eval" / subname
  output_dir.mkdir(parents=True, exist_ok=True)

  eval_k = (
    args.k
    if (config.model.requires_conditioning and args.k is not None)
    else (config.model.conditioning.k_max if config.model.requires_conditioning else 0)
  )

  from csc.data.stats import NormalisationStats

  stats = None
  stats_path = run_root / "artifacts" / "norm_stats.json"
  if stats_path.is_file():
    stats = NormalisationStats.from_dict(json.loads(stats_path.read_text()))

  result = evaluate_checkpoint(
    config,
    model,
    manifest=manifest,
    output_dir=output_dir,
    datasets=tuple(args.datasets) if args.datasets else None,
    stats=stats,
    save_predictions=args.save_predictions,
    shuffle_pilots=args.shuffle_pilots,
    shuffle_seed=args.shuffle_seed,
    attrs={
      "run_id": metadata.get("run_id", run_root.name),
      "experiment": config.name,
      "config_hash": config.config_hash,
      "model": config.model.name,
      "head": config.model.head.kind,
      "conditioning": config.model.conditioning.mechanism,
      "scope": config.model.conditioning.scope
      if config.model.conditioning.needs_reference_images
      else "-",
      "k_max": config.model.conditioning.k_max
      if config.model.conditioning.needs_reference_images
      else 0,
      "eval_k": eval_k,
      "shuffle_pilots": int(args.shuffle_pilots),
      "seed": config.train.seed,
      # Recorded here rather than recomputed in analysis: a Pareto plot needs the size of
      # the model that produced the numbers, and rebuilding it offline would need JAX.
      "n_params": parameter_count(model),
      "checkpoint": str(args.checkpoint),
      "checkpoint_step": int(step),
      "git_sha": metadata.get("git", {}).get("sha", ""),
    },
  )

  if not args.quiet:
    print(result.summary(), flush=True)
    if result.aggregate:
      print()
      for key, value in result.aggregate.items():
        print(f"{key:28s} {value:.6g}", flush=True)
  print(f"\nwrote {result.results_path}", flush=True)
  if result.predictions_path:
    print(f"wrote {result.predictions_path}", flush=True)
  return 0


if __name__ == "__main__":  # pragma: no cover
  raise SystemExit(main())
