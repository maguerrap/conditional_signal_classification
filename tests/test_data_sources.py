"""Tests for the HDF5 shard source, including the fork-safety property."""

from __future__ import annotations

import multiprocessing as mp
import pickle
from pathlib import Path

import grain
import numpy as np
import pytest

from csc.data.manifest import ShardSpec, build_manifest
from csc.data.sources import HDF5ShardSource, ShardIndex
from csc.testing.fixtures import NUM_CLASSES, SyntheticSpec, make_v2_shard


@pytest.fixture
def train_source(v2_dataset: list[Path], tmp_path: Path) -> HDF5ShardSource:
  manifest = build_manifest(tmp_path / "v2" / "res016_bin1")
  return HDF5ShardSource.from_manifest(manifest, manifest.filter(split="train"))


def _spec(path: str, n: int, classes: int = NUM_CLASSES) -> ShardSpec:
  return ShardSpec(
    path=path, split="train", cn2=1e-9, resolution=16, n_realizations=n, num_classes=classes
  )


# --------------------------------------------------------------------------- index arithmetic


def test_index_totals() -> None:
  index = ShardIndex([_spec("a.h5", 4), _spec("b.h5", 2)])
  assert len(index) == (4 + 2) * NUM_CLASSES
  assert index.shard_slice(0) == (0, 4 * NUM_CLASSES)
  assert index.shard_slice(1) == (4 * NUM_CLASSES, 6 * NUM_CLASSES)


def test_index_locate_and_flatten_are_inverses() -> None:
  """An off-by-one here would mislabel every sample in a shard without raising anything."""
  index = ShardIndex([_spec("a.h5", 3), _spec("b.h5", 5)])
  for flat in range(len(index)):
    assert index.flatten(*index.locate(flat)) == flat


def test_index_boundaries() -> None:
  index = ShardIndex([_spec("a.h5", 2), _spec("b.h5", 2)])
  assert index.locate(0) == (0, 0, 0)
  assert index.locate(NUM_CLASSES - 1) == (0, 0, NUM_CLASSES - 1)
  assert index.locate(NUM_CLASSES) == (0, 1, 0)
  assert index.locate(2 * NUM_CLASSES) == (1, 0, 0), "the next shard starts here"
  assert index.locate(len(index) - 1) == (1, 1, NUM_CLASSES - 1)


@pytest.mark.parametrize("bad", [-1, 10_000])
def test_index_rejects_out_of_range(bad: int) -> None:
  with pytest.raises(IndexError, match="out of range"):
    ShardIndex([_spec("a.h5", 2)]).locate(bad)


def test_realization_ids_are_globally_unique() -> None:
  """A leakage check compares a target to its references across shards, not just within one."""
  index = ShardIndex([_spec("a.h5", 3), _spec("b.h5", 4)])
  ids = {
    index.global_realization(shard, realization)
    for shard, count in enumerate((3, 4))
    for realization in range(count)
  }
  assert len(ids) == 7


def test_index_needs_at_least_one_shard() -> None:
  with pytest.raises(ValueError, match="at least one shard"):
    ShardIndex([])


# --------------------------------------------------------------------------- reads


def test_source_length(train_source: HDF5ShardSource) -> None:
  assert len(train_source) == 3 * 8 * NUM_CLASSES  # 3 shards, 8 realizations, 15 classes


def test_record_contents(train_source: HDF5ShardSource) -> None:
  record = train_source[0]
  assert record.field.shape == (16, 16)
  assert np.iscomplexobj(record.field), "the reader must not collapse the field to intensity"
  assert record.label == 0
  assert record.class_index == 0
  assert record.resolution == 16
  assert -10 < record.log_cn2 < -6, "log10 of the turbulence grid"
  assert record.seed >= 0
  assert record.pilots is None, "pilots are only read when asked for"


def test_labels_cycle_through_the_classes(train_source: HDF5ShardSource) -> None:
  labels = [train_source[i].label for i in range(2 * NUM_CLASSES)]
  assert labels == list(range(NUM_CLASSES)) * 2


def test_every_index_reads(train_source: HDF5ShardSource) -> None:
  for index in range(0, len(train_source), 7):
    record = train_source[index]
    assert np.isfinite(record.field).all()


def test_seeds_are_unique_across_the_source(train_source: HDF5ShardSource) -> None:
  """One turbulence realization per (realization, class) -- the design the redesign turns on."""
  seeds = [train_source[i].seed for i in range(len(train_source))]
  assert len(set(seeds)) == len(seeds)


def test_shard_ids_partition_the_index(train_source: HDF5ShardSource) -> None:
  by_shard: dict[int, int] = {}
  for index in range(len(train_source)):
    shard_id = train_source[index].shard_id
    by_shard[shard_id] = by_shard.get(shard_id, 0) + 1
  assert set(by_shard) == {0, 1, 2}
  assert set(by_shard.values()) == {8 * NUM_CLASSES}


def test_pilots_are_loaded_on_request(v2_dataset: list[Path], tmp_path: Path) -> None:
  manifest = build_manifest(tmp_path / "v2" / "res016_bin1")
  source = HDF5ShardSource.from_manifest(manifest, manifest.filter(split="train"), load_pilots=True)
  record = source[3]
  assert record.pilots is not None
  assert record.pilots.shape == (4, 16, 16)
  assert np.iscomplexobj(record.pilots)


def test_requesting_pilots_from_a_shard_without_them_fails_loudly(tmp_path: Path) -> None:
  """They cannot be recovered after the fact: a pilot has to be propagated through the symbol's
  own medium at generation time."""
  root = tmp_path / "nopilots"
  make_v2_shard(root / "train.h5", SyntheticSpec(n_realizations=2), with_pilots=False)
  manifest = build_manifest(root)
  with pytest.raises(ValueError, match="cannot be recovered afterwards"):
    HDF5ShardSource.from_manifest(manifest, manifest.shards, load_pilots=True)


def test_read_field_matches_the_record(train_source: HDF5ShardSource) -> None:
  record = train_source[17]
  shard_id, realization, class_index = train_source.index.locate(17)
  np.testing.assert_array_equal(
    train_source.read_field(shard_id, realization, class_index), record.field
  )


def test_mixed_resolutions_are_rejected() -> None:
  """Batching needs one shape; silently letting this through would fail deep in the pipeline."""
  with pytest.raises(ValueError, match="mix resolutions"):
    HDF5ShardSource(
      [
        _spec("a.h5", 2),
        ShardSpec(
          path="b.h5",
          split="train",
          cn2=1e-9,
          resolution=32,
          n_realizations=2,
          num_classes=NUM_CLASSES,
        ),
      ]
    )


def test_mixed_class_counts_are_rejected() -> None:
  with pytest.raises(ValueError, match="mix class counts"):
    HDF5ShardSource([_spec("a.h5", 2), _spec("b.h5", 2, classes=7)])


# --------------------------------------------------------------------------- grain integration


def test_satisfies_the_grain_source_protocol(train_source: HDF5ShardSource) -> None:
  assert isinstance(train_source, grain.sources.RandomAccessDataSource)


def test_repr_is_stable_and_descriptive(train_source: HDF5ShardSource) -> None:
  """Grain folds `repr` into its checkpoint identity, so it must not contain an address."""
  text = repr(train_source)
  assert "0x" not in text
  assert "shards=3" in text and "resolution=16" in text
  assert text == repr(train_source)


def test_grain_can_iterate_the_source(train_source: HDF5ShardSource) -> None:
  dataset = grain.MapDataset.source(train_source)
  assert len(dataset) == len(train_source)
  assert dataset[5].label == 5


# --------------------------------------------------------------------------- process safety


def test_source_pickles_without_its_handles(train_source: HDF5ShardSource) -> None:
  train_source[0]  # force a handle open
  assert train_source._handles, "a handle should be cached after a read"

  revived = pickle.loads(pickle.dumps(train_source))
  assert revived._handles == {}, "handles must not travel to a worker"
  assert len(revived) == len(train_source)
  np.testing.assert_array_equal(revived[0].field, train_source[0].field)


def _read_in_child(source: HDF5ShardSource, indices: list[int], queue) -> None:
  try:
    queue.put([float(np.abs(source[i].field).sum()) for i in indices])
  except Exception as exc:  # pragma: no cover - only on failure
    queue.put(f"error: {exc!r}")


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
def test_reads_are_correct_in_worker_processes(
  train_source: HDF5ShardSource, start_method: str
) -> None:
  """**The h5py trap this source exists to avoid.**

  An HDF5 handle opened in the parent and inherited across a fork shares file-descriptor offsets
  and libhdf5's cache, so reads return corrupt data intermittently under load.  Grain runs the
  source in worker processes, so this has to hold for both start methods.

  The parent deliberately reads first, populating its handle cache, because that is the situation
  that goes wrong: without the pid check the child would inherit and use the parent's handle.
  """
  if start_method == "fork" and not hasattr(__import__("os"), "fork"):  # pragma: no cover
    pytest.skip("no fork on this platform")

  indices = [0, 17, 42]
  expected = [float(np.abs(train_source[i].field).sum()) for i in indices]

  context = mp.get_context(start_method)
  queue = context.Queue()
  process = context.Process(target=_read_in_child, args=(train_source, indices, queue))
  process.start()
  result = queue.get(timeout=120)
  process.join(timeout=120)

  assert not isinstance(result, str), result
  np.testing.assert_allclose(result, expected, rtol=1e-6)


def test_handles_are_reopened_after_a_simulated_fork(train_source: HDF5ShardSource) -> None:
  """The pid check is what discards an inherited cache; pretend the pid changed."""
  train_source[0]
  assert train_source._handles

  train_source._owner_pid = -1  # as if this object had been inherited from another process
  record = train_source[0]
  assert train_source._owner_pid != -1, "the cache must be rebuilt for the current process"
  assert np.isfinite(record.field).all()


def test_close_releases_handles(train_source: HDF5ShardSource) -> None:
  train_source[0]
  train_source.close()
  assert train_source._handles == {}
  assert train_source[0].label == 0, "reopening after close must work"
