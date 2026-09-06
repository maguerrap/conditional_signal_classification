#!/usr/bin/env python
"""Pack a dataset into a shared memory-mapped array for concurrent jobs.

**Why this exists.**  Sixteen training jobs each reading the shards independently means sixteen
copies of the data in RAM -- at 500x500 that is far more than the host has.  A
memmap is backed by one file, so the page cache holds one copy however many jobs read it: sixteen
concurrent runs over a 40 GB pack cost 40 GB of cache rather than 640 GB of anonymous memory, and
every job after the first starts warm.

Run it once before a sweep:

    python scripts/pack_memmap.py --manifest data/v2/study/manifest.json \
        --dataset lg15/res500_bin1/train/all_cn2 --resolution 100 \
        --out data/packs/study_train_100

``--resolution`` is the second reason to run it.  Reading a 500px complex frame and area-averaging
it to 100px costs about 0.8 ms per sample; reading a packed 100px float16 frame costs 0.001 ms.
Packing does that reduction once, so a coarse run reads coarse data without regenerating anything
and the full-resolution shards keep their phase.

The pack is a cache, not a source of truth: it stores the observable rather than the complex field,
and `--verify` re-hashes the shards so a stale pack is caught instead of silently trained on.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def describe(pack, directory) -> None:
  """Print what a pack holds, so its geometry is never something to infer from a directory name.

  Args:
    pack: an open :class:`~csc.data.memmap.MemmapPack`.
    directory: where it lives, for the heading.
  """
  header = pack.header
  size = (Path(directory) / "data.npy").stat().st_size
  per_sample = size / max(len(pack), 1)
  print(f"{directory}")
  print(
    f"  {len(pack):,} samples at {header.resolution}x{header.resolution}, "
    f"{header.dtype}, {header.observable}, from {len(header.shards)} shards"
  )
  print(f"  {size / 1e9:.2f} GB  ({per_sample / 1e3:.1f} KB/sample)")


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--manifest", required=True)
  parser.add_argument("--dataset", required=True, help="a registered dataset name")
  parser.add_argument("--out", default=None, help="output directory for the pack")
  parser.add_argument(
    "--pack-root",
    default=None,
    help="write to <root>/<resolution>/<dataset> instead of --out, which is the layout "
    "evaluation derives its packs from",
  )
  parser.add_argument("--observable", default="intensity")
  parser.add_argument(
    "--resolution",
    type=int,
    default=None,
    help="pack at this side length instead of the shards' own; must divide it. This is where a "
    "coarse training run stops paying for the full-resolution read -- the area average happens "
    "once here rather than per sample on every epoch",
  )
  parser.add_argument("--dtype", default="float16")
  parser.add_argument(
    "--workers",
    type=int,
    default=None,
    help="processes to pack with; one per core by default, capped at the shard count. Shards "
    "occupy disjoint row ranges, so they pack independently",
  )
  parser.add_argument(
    "--register", action="append", default=None, help="config file registering the dataset"
  )
  parser.add_argument("--verify", action="store_true", help="check an existing pack and exit")
  args = parser.parse_args(sys.argv[1:] if argv is None else argv)

  from csc.data.manifest import DatasetManifest
  from csc.data.memmap import MemmapPack, pack_dataset
  from csc.data.registry import resolve_dataset

  if args.register:
    from csc.configs.loader import replay_for_side_effects

    for problem in replay_for_side_effects(args.register):
      print(f"warning: could not replay {problem}", file=sys.stderr)

  manifest = DatasetManifest.load(args.manifest)

  shards_for_geometry = resolve_dataset(args.dataset, manifest)
  out = args.out
  if out is None:
    if args.pack_root is None:
      raise SystemExit("pass --out, or --pack-root to use the conventional layout")
    from csc.data.memmap import pack_directory

    resolution = args.resolution or shards_for_geometry[0].resolution
    out = str(pack_directory(args.pack_root, resolution, args.dataset))
  args.out = out

  if args.verify:
    pack = MemmapPack(args.out)
    describe(pack, args.out)
    stale = pack.verify(manifest.root)
    for line in stale:
      print(f"STALE {line}")
    print("pack is current" if not stale else f"{len(stale)} shards changed since packing")
    return 1 if stale else 0

  shards = shards_for_geometry
  native = shards[0].resolution
  target = args.resolution if args.resolution is not None else native
  reduction = "" if target == native else f" (area average, {native // target}:1)"
  from csc.data.memmap import _worker_count

  count = _worker_count(args.workers, len(shards))
  print(f"packing {len(shards)} shards of {args.dataset} -> {args.out}", flush=True)
  print(
    f"  {native}px shards -> {target}px pack{reduction}, {args.observable}, {args.dtype}",
    flush=True,
  )
  print(f"  {count} worker{'' if count == 1 else 's'}", flush=True)

  def progress(done: int, total: int) -> None:
    print(f"  {done}/{total} shards", flush=True)

  out = pack_dataset(
    shards,
    manifest.root,
    args.out,
    observable=args.observable,
    dtype=args.dtype,
    resolution=args.resolution,
    workers=args.workers,
    dataset=args.dataset,
    progress=progress,
  )
  describe(MemmapPack(out), out)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
