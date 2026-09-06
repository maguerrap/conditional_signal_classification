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
