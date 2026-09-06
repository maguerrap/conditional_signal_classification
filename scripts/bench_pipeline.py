#!/usr/bin/env python
"""Measure how fast the input pipeline can feed a model, and where the time goes.

A training step can only run as often as a batch arrives, so when a run is slow the first question
is whether the loader or the model is the bottleneck.  This answers it, and then answers the
follow-up -- *which* part of the loader -- by rebuilding the pipeline with one stage removed at a
time and reporting what each one costs.

    python scripts/bench_pipeline.py --config configs/experiments/study_cnn.py \\
        --manifest data/v2/study/manifest.json

    python scripts/bench_pipeline.py --config configs/experiments/study_cnn.py \\
        --manifest data/v2/study/manifest.json --sweep-workers 0,4,8,16

The number to compare against is the model's own step rate: at batch 64 a CNN on one A100 wants a
few thousand samples per second, so a pipeline delivering less than that is the thing to fix.

**The largest single lever is usually the resolution the frames are *read* at.**  Reading a 500px
complex frame and area-averaging it to 100px costs about 0.8 ms per sample; reading a packed 100px
float16 frame costs 0.001 ms.  If ``--variants`` shows ``resize`` dominating, pack the observable at
the training resolution once (``scripts/pack_memmap.py --resolution``) and point
``data.memmap_dir`` at it, rather than paying the reduction on every sample of every epoch.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time


def measure(spec, *, batches: int, warmup: int = 5) -> tuple[float, tuple[int, ...]]:
  """Samples per second in steady state, and the per-sample image shape.

  The first batches pay for worker startup, file opens and a cold page cache, none of which
  recur over an epoch, so they are pulled and discarded.  Two passes are timed and the faster is
  reported: the slower one is still warming, and a benchmark that reports it makes every
  configuration measured first look worse than the ones measured after it.

  Args:
    spec: a built :class:`~csc.data.pipeline.PipelineSpec`.
    batches: batches to time in each pass.
    warmup: batches to discard before timing.

  Returns:
    Throughput in samples per second, and the image shape a model would receive.
  """
  iterator = iter(spec.dataset)
  batch = None
  for _ in range(max(warmup, 1)):
    batch = next(iterator)

  best = 0.0
  for _ in range(2):
    start = time.perf_counter()
    samples = 0
    for _ in range(batches):
      batch = next(iterator)
      samples += int(batch.x.shape[0])
    best = max(best, samples / (time.perf_counter() - start))
  return best, tuple(int(d) for d in batch.x.shape[1:])


def variants(config) -> list[tuple[str, object]]:
  """One config per stage worth removing, each labelled by what it drops.

  Removing a stage is not a proposal to ship without it -- augmentation and normalisation change
  what the model learns.  It is a measurement: the gap between two rows is what that stage costs.

  Args:
    config: the baseline data config.

  Returns:
    ``(label, config)`` pairs, baseline first.
  """
  identity_augment = dataclasses.replace(
    config.augment,
    roll_deg=(0.0, 0.0),
    shift_px=(0.0, 0.0),
    rotate_deg=None,
    crop_frac=None,
    flip_horizontal=False,
    flip_vertical=False,
    shot_noise_photons=None,
    read_sigma=0.0,
    dark_offset=0.0,
    gain_sigma=0.0,
    hot_pixel_rate=0.0,
    psf_sigma_px=0.0,
    mixup_alpha=0.0,
    cutmix_alpha=0.0,
    random_erasing_p=0.0,
  )
  no_normalise = dataclasses.replace(config.normalise, kind="none")

  rows: list[tuple[str, object]] = [("baseline", config)]
  if not config.augment.is_identity:
    rows.append(("without augmentation", dataclasses.replace(config, augment=identity_augment)))
  if config.normalise.kind != "none":
    rows.append(("without normalisation", dataclasses.replace(config, normalise=no_normalise)))
  if config.array_resolution is not None and config.memmap_dir is None:
    rows.append(
      (
        "without resize (native resolution)",
        dataclasses.replace(config, array_resolution=None),
      )
    )
  rows.append(
    (
      "source read only",
      dataclasses.replace(config, augment=identity_augment, normalise=no_normalise, shuffle=False),
    )
  )
  return rows


def main(argv: list[str] | None = None) -> int:
  """Run the benchmark.

  Args:
    argv: command-line arguments; defaults to ``sys.argv``.

  Returns:
    Process exit status.
  """
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--config", required=True, help="an experiment config, for its data section")
  parser.add_argument("--manifest", required=True, help="dataset manifest.json")
  parser.add_argument("--split", default="train", choices=("train", "val"))
  parser.add_argument("--batches", type=int, default=20, help="batches to time")
  parser.add_argument("--batch-size", type=int, default=None, help="override the config's")
  parser.add_argument("--workers", type=int, default=None, help="override data.workers")
  parser.add_argument(
    "--memmap-dir",
    default=None,
    help="override data.memmap_dir: read this pack instead of the shards",
  )
  parser.add_argument("--resolution", type=int, default=None, help="override data.array_resolution")
  parser.add_argument(
    "--sweep-workers",
    default=None,
    metavar="N,N,...",
    help="measure the baseline at each worker count and stop",
  )
  parser.add_argument(
    "--variants",
    action="store_true",
    help="also measure with one stage removed at a time, to attribute the cost",
  )
  parser.add_argument("--register", action="append", default=None)
  args = parser.parse_args(sys.argv[1:] if argv is None else argv)

  from csc.configs.loader import load_config, replay_for_side_effects
  from csc.data.manifest import DatasetManifest
  from csc.data.pipeline import build_pipeline
  from csc.data.registry import resolve_dataset

  if args.register:
    for problem in replay_for_side_effects(args.register):
      print(f"warning: could not replay {problem}", file=sys.stderr)

  experiment = load_config(args.config)
  data = experiment.data
  if args.memmap_dir is not None:
    data = dataclasses.replace(data, memmap_dir=args.memmap_dir)
  if args.resolution is not None:
    data = dataclasses.replace(data, array_resolution=args.resolution)
  if args.workers is not None:
    data = dataclasses.replace(data, workers=args.workers)
  manifest = DatasetManifest.load(args.manifest)
  batch_size = args.batch_size or experiment.train.batch_size
  conditioning = experiment.model.conditioning
  conditioning = conditioning if conditioning.enabled else None

  name = data.dataset if args.split == "train" else (data.val_dataset or data.dataset)
  shards = resolve_dataset(name, manifest)

  print(f"config     {args.config}")
  print(f"dataset    {name}  ({len(shards)} shards)")
  print(f"shards at  {shards[0].resolution}px")
  print(f"network    {data.array_resolution or shards[0].resolution}px, batch {batch_size}")
  print(f"memmap     {data.memmap_dir or '(reading shards)'}")
  print(f"observable {data.observable}, normalise {data.normalise.kind}")
  print()

  # Computed once and handed to every variant.  Normalisation statistics are a one-off cost at
  # build time, so a variant that turns normalisation off would otherwise appear to save the
  # 2048-frame scan as well -- which is not a per-batch cost and not what is being measured.
  stats = None
  if data.normalise.needs_dataset_statistics and data.normalise.mean is None:
    from csc.data.pipeline import build_source
    from csc.data.stats import compute_stats

    print("computing normalisation statistics once, outside the timed section ...", flush=True)
    probe = build_source(manifest, list(shards), memmap_dir=data.memmap_dir)
    stats = compute_stats(
      probe,
      observable=data.observable,
      resolution=data.array_resolution or shards[0].resolution,
      seed=0,
    )
    print(f"  mean {stats.mean:.4g}, std {stats.std:.4g}\n")

  def run(config, label: str) -> float:
    spec = build_pipeline(
      config,
      manifest=manifest,
      shards=tuple(shards),
      conditioning=conditioning,
      training=args.split == "train",
      num_epochs=None,
      seed=0,
      batch_size=batch_size,
      stats=stats,
      compute_stats_if_missing=False,
    )
    rate, shape = measure(spec, batches=args.batches)
    print(f"  {label:38} {rate:9.0f} samples/s   {rate / batch_size:7.1f} batches/s   {shape}")
    return rate

  if args.sweep_workers:
    print("workers:")
    for count in (int(w) for w in args.sweep_workers.split(",")):
      run(dataclasses.replace(data, workers=count), f"workers={count}")
    return 0

  if args.workers is not None:
    data = dataclasses.replace(data, workers=args.workers)

  print("throughput:")
  baseline = run(data, "baseline")

  if args.variants:
    print()
    print("with one stage removed (the gap is what that stage costs):")
    for label, variant in variants(data)[1:]:
      rate = run(variant, label)
      if rate > baseline:
        share = 1.0 - baseline / rate
        print(f"  {'':38} -> that stage is {share:5.1%} of the time")

  print()
  print(f"a training step consumes {batch_size} samples; the loop runs at min(model, loader) rate.")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
