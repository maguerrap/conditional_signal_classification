"""Tests for packing a dataset into a shared memmap.

The pack is a *cache*: the HDF5 shards stay the source of truth.  So the two things worth pinning
are that the cache is faithful -- every packed row equals what the reader would have produced from
the shard -- and that a stale one is detected rather than silently trained on.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from csc.data.manifest import build_manifest
from csc.data.memmap import PACK_VERSION, MemmapPack, pack_dataset
from csc.data.transforms import to_observable


@pytest.fixture
def packed(tmp_path: Path, v2_dataset: list[Path]) -> tuple[MemmapPack, Path, list]:
  root = v2_dataset[0].parent.parent
  manifest = build_manifest(root)
  shards = [s for s in manifest.shards if s.split == "train"]
  pack_dataset(shards, manifest.root, tmp_path / "pack")
  return MemmapPack(tmp_path / "pack"), Path(manifest.root), shards


# --------------------------------------------------------------------------- fidelity


def test_the_pack_holds_every_sample(packed) -> None:
  pack, _, shards = packed
  expected = sum(s.n_realizations * s.num_classes for s in shards)
  assert len(pack) == expected


def test_every_row_matches_the_hdf5_it_came_from(packed) -> None:
  """**The property that makes the cache safe to use.**

  Checked against the real reader rather than against the packer's own arithmetic, so a row-order
  mistake shows up as a mismatch rather than as two copies of the same bug agreeing.
  """
  pack, root, shards = packed

  for shard_index, shard in enumerate(shards):
    with h5py.File(root / shard.path, "r") as handle:
      symbols = handle["psi_symbol"][:]
    for realization in range(shard.n_realizations):
      for class_index in range(shard.num_classes):
        row = pack.row_of(shard_index, realization, class_index)
        expected = to_observable(symbols[realization, class_index], "intensity")
        np.testing.assert_allclose(
          np.asarray(pack[row], dtype=np.float32),
          expected.astype(np.float16).astype(np.float32),
          rtol=0,
          atol=0,
        )


def test_rows_are_laid_out_shard_then_realization_then_class(packed) -> None:
  pack, _, shards = packed
  assert pack.row_of(0, 0, 0) == 0
  assert pack.row_of(0, 1, 0) == shards[0].num_classes
  first_shard_rows = shards[0].n_realizations * shards[0].num_classes
  assert pack.row_of(1, 0, 0) == first_shard_rows


def test_the_pack_stores_the_observable_not_the_field(packed) -> None:
  """Real, and half the size.  Anything wanting phase reads the shards."""
  pack, _, _ = packed
  assert pack.array.dtype == np.float16
  assert pack.array.shape[-1] == 1
  assert (np.asarray(pack[0]) >= 0).all(), "intensity is non-negative"


def test_opening_a_pack_costs_no_memory(packed) -> None:
  """A memmap, not a read: this is the entire reason the pack exists."""
  pack, _, _ = packed
  assert isinstance(pack.array, np.memmap)


def test_the_header_records_the_sources(packed) -> None:
  pack, _, shards = packed
  assert len(pack.header.shards) == len(shards)
  assert {entry["split"] for entry in pack.header.shards} == {"train"}
  assert all(entry["sha256"] for entry in pack.header.shards)


# --------------------------------------------------------------------------- staleness


def test_a_current_pack_verifies_clean(packed) -> None:
  pack, root, _ = packed
  assert pack.verify(root) == []


def test_a_changed_shard_is_detected(packed) -> None:
  """**The failure this guards against is silent.**

  A stale pack produces a run that completes with plausible numbers describing data that no
  longer exists.  Re-hashing is cheap next to a training run.
  """
  pack, root, shards = packed
  with h5py.File(root / shards[0].path, "r+") as handle:
    handle["psi_symbol"][0, 0, 0, 0] += 1.0

  stale = pack.verify(root)
  assert len(stale) == 1
  assert "changed since packing" in stale[0]


def test_a_deleted_shard_is_detected(packed) -> None:
  pack, root, shards = packed
  (root / shards[0].path).unlink()
  assert "missing" in pack.verify(root)[0]


def test_an_old_pack_version_is_refused(packed, tmp_path: Path) -> None:
  """Rejecting it beats misreading a layout that changed."""
  import json

  pack, _, _ = packed
  header = json.loads((pack.directory / "header.json").read_text())
  header["version"] = PACK_VERSION + 1
  (pack.directory / "header.json").write_text(json.dumps(header))

  with pytest.raises(ValueError, match="repack it"):
    MemmapPack(pack.directory)


# --------------------------------------------------------------------------- refusals


def test_mixing_geometries_in_one_pack_is_refused(tmp_path: Path) -> None:
  """A pack is one array, so it holds one geometry; the alternative is a silent reshape."""
  from csc.testing.fixtures import SyntheticSpec, make_v2_shard

  root = tmp_path / "mixed"
  for i, resolution in enumerate((16, 32)):
    make_v2_shard(
      root / "train" / f"csc-v2_cn2-4.4e-0{i + 8}_train.h5",
      SyntheticSpec(n_realizations=2, resolution=resolution, split="train", seed_start=i * 30),
    )
  manifest = build_manifest(root)

  with pytest.raises(ValueError, match="one geometry"):
    pack_dataset(manifest.shards, manifest.root, tmp_path / "pack")


def test_a_pack_can_be_coarser_than_its_shards(tmp_path: Path, v2_dataset: list[Path]) -> None:
  """Packing at a target resolution moves the area average off the per-sample path.

  Reading a full-resolution complex frame and coarsening it costs orders of magnitude more than
  reading a packed frame at the resolution the model wants, and that cost is paid on every sample
  of every epoch of every concurrent job.
  """
  from csc.data.manifest import build_manifest
  from csc.data.memmap import MemmapPack, pack_dataset

  manifest = build_manifest(v2_dataset[0].parent.parent)
  native = manifest.shards[0].resolution
  target = native // 2

  pack_dataset(manifest.shards, manifest.root, tmp_path / "coarse", resolution=target)
  pack = MemmapPack(tmp_path / "coarse")

  assert pack.header.resolution == target
  assert pack.array.shape[1:] == (target, target, 1)


def test_a_pack_refuses_a_resolution_that_does_not_divide(
  tmp_path: Path, v2_dataset: list[Path]
) -> None:
  """An area average needs an integral ratio; anything else would need interpolation."""
  from csc.data.manifest import build_manifest
  from csc.data.memmap import pack_dataset

  manifest = build_manifest(v2_dataset[0].parent.parent)
  with pytest.raises(ValueError, match="integral ratio"):
    pack_dataset(manifest.shards, manifest.root, tmp_path / "bad", resolution=7)


def test_the_packed_pipeline_sees_the_same_pixels_as_the_shards(
  tmp_path: Path, v2_dataset: list[Path]
) -> None:
  """A pack is a cache, so reading it must not change what the model receives.

  The two paths differ only in *when* the observable is derived and the frame coarsened -- once
  at packing time, or per sample at load time -- so they must agree to the pack's storage
  precision.
  """
  import dataclasses

  import numpy as np

  from csc.configs.data import DataConfig, NormaliseConfig
  from csc.data.manifest import build_manifest
  from csc.data.memmap import pack_dataset
  from csc.data.pipeline import build_pipeline
  from csc.data.stats import NormalisationStats

  manifest = build_manifest(v2_dataset[0].parent.parent)
  shards = tuple(manifest.shards)
  target = shards[0].resolution // 2
  pack_dataset(shards, manifest.root, tmp_path / "pack", resolution=target)

  config = DataConfig(
    dataset="unused",
    array_resolution=target,
    workers=0,
    shuffle=False,
    sampling="all_classes",
    normalise=NormaliseConfig(kind="none"),
  )
  stats = NormalisationStats(
    mean=0.0, std=1.0, n_samples=0, observable="intensity", resolution=target
  )

  def first_batch(data: DataConfig) -> np.ndarray:
    spec = build_pipeline(
      data,
      manifest=manifest,
      shards=shards,
      training=False,
      num_epochs=1,
      seed=0,
      batch_size=4,
      stats=stats,
      compute_stats_if_missing=False,
    )
    return np.asarray(next(iter(spec.dataset)).x)

  from_shards = first_batch(config)
  from_pack = first_batch(dataclasses.replace(config, memmap_dir=str(tmp_path / "pack")))

  assert from_shards.shape == from_pack.shape == (4, target, target, 1)
  relative = np.abs(from_shards - from_pack).max() / np.abs(from_shards).max()
  assert relative < 2e-3, f"packed and coarsened paths disagree by {relative:.2e}"


def test_a_pack_is_refused_where_pilot_beams_are_needed(
  tmp_path: Path, v2_dataset: list[Path]
) -> None:
  """``scope='same_realization'`` reads pilot beams, which a pack does not store."""
  from csc.configs.model import ConditioningConfig
  from csc.data.manifest import build_manifest
  from csc.data.memmap import pack_dataset
  from csc.data.pipeline import build_source

  manifest = build_manifest(v2_dataset[0].parent.parent)
  pack_dataset(manifest.shards, manifest.root, tmp_path / "pack")

  conditioning = ConditioningConfig(mechanism="film", scope="same_realization", k_max=2)
  with pytest.raises(ValueError, match="does not store"):
    build_source(
      manifest,
      list(manifest.shards),
      conditioning=conditioning,
      memmap_dir=str(tmp_path / "pack"),
    )


def test_a_pack_refuses_a_different_shard_selection(tmp_path: Path, v2_dataset: list[Path]) -> None:
  """A pack is keyed on its shard list; reading it against another would mislabel every sample."""
  from csc.data.manifest import build_manifest
  from csc.data.memmap import MemmapPack, pack_dataset
  from csc.data.sources import MemmapShardSource

  manifest = build_manifest(v2_dataset[0].parent.parent)
  pack_dataset(manifest.shards, manifest.root, tmp_path / "pack")

  with pytest.raises(ValueError, match="cache of one shard list"):
    MemmapShardSource(tuple(manifest.shards[:1]), MemmapPack(tmp_path / "pack"), root=manifest.root)


def test_a_pack_and_array_resolution_must_agree(tmp_path: Path, v2_dataset: list[Path]) -> None:
  """A pack fixes the geometry, so ``array_resolution`` cannot also decide it.

  Unchecked, the trainer builds the model for ``array_resolution`` and the loader hands it the
  pack's frames -- and a globally-pooled convnet accepts the wrong size without complaint.
  """
  from csc.configs.data import DataConfig
  from csc.data.manifest import build_manifest
  from csc.data.memmap import pack_dataset
  from csc.data.pipeline import build_pipeline

  manifest = build_manifest(v2_dataset[0].parent.parent)
  native = manifest.shards[0].resolution
  pack_dataset(manifest.shards, manifest.root, tmp_path / "pack", resolution=native // 2)

  config = DataConfig(
    dataset="unused",
    array_resolution=native // 4,
    memmap_dir=str(tmp_path / "pack"),
    workers=0,
  )
  with pytest.raises(ValueError, match="a pack is not resized on load"):
    build_pipeline(
      config,
      manifest=manifest,
      shards=tuple(manifest.shards),
      training=False,
      num_epochs=1,
      batch_size=2,
      compute_stats_if_missing=False,
    )


def test_packing_in_parallel_gives_the_same_bytes(tmp_path: Path, v2_dataset: list[Path]) -> None:
  """Shards occupy disjoint row ranges, so the worker count must not change the result.

  Each worker writes its own slice of the memmap and hashes its own shard, so nothing is shared
  and nothing is ordered -- but a row written at the wrong offset would produce a pack that reads
  cleanly and mislabels every sample after the first shard.
  """
  import json

  import numpy as np

  from csc.data.manifest import build_manifest
  from csc.data.memmap import pack_dataset

  manifest = build_manifest(v2_dataset[0].parent.parent)
  assert len(manifest.shards) > 1, "one shard would not exercise the offsets"

  pack_dataset(manifest.shards, manifest.root, tmp_path / "serial", workers=1)
  pack_dataset(manifest.shards, manifest.root, tmp_path / "parallel", workers=4)

  serial = np.load(tmp_path / "serial" / "data.npy", mmap_mode="r")
  parallel = np.load(tmp_path / "parallel" / "data.npy", mmap_mode="r")
  assert np.array_equal(np.asarray(serial), np.asarray(parallel))

  headers = [
    json.loads((tmp_path / name / "header.json").read_text()) for name in ("serial", "parallel")
  ]
  assert headers[0] == headers[1]
  assert all(entry["sha256"] for entry in headers[1]["shards"]), "every shard must be hashed"


def test_the_worker_count_never_exceeds_the_shard_count() -> None:
  """Parallelism is per shard, so more processes than shards would only add startup cost."""
  from csc.data.memmap import _worker_count

  assert _worker_count(16, 3) == 3
  assert _worker_count(1, 100) == 1
  assert _worker_count(None, 2) <= 2
  assert _worker_count(0, 5) == 1
