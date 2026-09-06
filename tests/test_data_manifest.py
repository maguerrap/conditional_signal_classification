"""Tests for the shard format reader and the dataset manifest."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from csc.data.format import (
  LEGACY_CN2_BY_STEM,
  SCHEMA_VERSION,
  infer_legacy_cn2,
  read_shard_info,
  validate_shard,
)
from csc.data.manifest import (
  DatasetManifest,
  ShardSpec,
  build_manifest,
  check_seed_disjointness,
)
from csc.testing.fixtures import SyntheticSpec, make_v1_shard, make_v2_shard

# --------------------------------------------------------------------------- v2 format


def test_reads_v2_metadata(v2_shard: Path, spec: SyntheticSpec) -> None:
  info = read_shard_info(v2_shard)
  assert info.schema_version == SCHEMA_VERSION
  assert info.is_legacy is False
  assert info.n_realizations == spec.n_realizations
  assert info.num_classes == 15
  assert info.resolution == spec.resolution
  assert info.cn2 == pytest.approx(spec.cn2)
  assert info.split == "train"
  assert info.n_pilots == spec.n_pilots
  assert info.has_pilots is True
  assert info.num_modes == 4
  assert info.seed_range == (spec.seed_start, spec.seed_end)
  assert info.missing_metadata() == []


def test_v2_sample_count(v2_shard: Path, spec: SyntheticSpec) -> None:
  assert read_shard_info(v2_shard).num_samples == spec.n_realizations * 15


def test_v2_without_pilots(tmp_path: Path) -> None:
  info = read_shard_info(make_v2_shard(tmp_path / "no_pilot.h5", with_pilots=False))
  assert info.has_pilots is False
  assert info.n_pilots == 0


# --------------------------------------------------------------------------- v1 format


def test_reads_v1_shape_but_not_its_provenance(v1_shard: Path) -> None:
  """A legacy shard records nothing, and the reader must say so rather than invent it."""
  info = read_shard_info(v1_shard)
  assert info.is_legacy is True
  assert info.schema_version == 1
  assert info.num_classes == 15
  assert info.n_pilots == 0
  assert info.seed_range is None
  assert "seed_range" in info.missing_metadata()


def test_legacy_filename_inference() -> None:
  """The only surviving record of which legacy file holds which turbulence strength."""
  split, cn2 = infer_legacy_cn2("laguerre_gaussian_data_test_v-hard_1.h5")
  assert split == "test"
  assert cn2 == pytest.approx(8e-8)

  split, cn2 = infer_legacy_cn2("laguerre_gaussian_data_train_easy.h5")
  assert split == "train"
  assert cn2 == pytest.approx(4.4e-10)


def test_legacy_inference_declines_unknown_names() -> None:
  assert infer_legacy_cn2("something_else.h5") == (None, None)
  assert infer_legacy_cn2("laguerre_gaussian_data_train_unknown.h5") == ("train", None)


def test_legacy_cn2_table_spans_the_published_grid() -> None:
  """13 levels from 4.4e-10 to 8e-8, matching the study's turbulence range."""
  values = sorted(LEGACY_CN2_BY_STEM.values())
  assert len(LEGACY_CN2_BY_STEM) == 13
  assert values[0] == pytest.approx(4.4e-10)
  assert values[-1] == pytest.approx(8e-8)
  assert len(set(values)) == 13, "each level must be distinct"


def test_legacy_named_shard_gets_its_cn2_from_the_filename(tmp_path: Path) -> None:
  path = make_v1_shard(tmp_path / "laguerre_gaussian_data_train_medium.h5")
  info = read_shard_info(path)
  assert info.split == "train"
  assert info.cn2 == pytest.approx(4.4e-9)


# --------------------------------------------------------------------------- validation


def test_missing_file(tmp_path: Path) -> None:
  with pytest.raises(FileNotFoundError, match="shard not found"):
    read_shard_info(tmp_path / "absent.h5")


def test_unrecognised_layout(tmp_path: Path) -> None:
  path = tmp_path / "wrong.h5"
  with h5py.File(path, "w") as f:
    f.create_dataset("something", data=np.zeros((2, 2)))
  with pytest.raises(ValueError, match="neither"):
    read_shard_info(path)


def test_real_valued_data_is_rejected(tmp_path: Path) -> None:
  """The stored field carries phase; the observable is chosen at load time, not at write time."""
  path = tmp_path / "real.h5"
  with h5py.File(path, "w") as f:
    f.create_dataset("psi_finals", data=np.zeros((2, 15, 8, 8), dtype=np.float32))
  with pytest.raises(ValueError, match="expected complex"):
    validate_shard(path)


def test_class_count_must_match_the_alphabet(tmp_path: Path) -> None:
  path = tmp_path / "wrong_classes.h5"
  with h5py.File(path, "w") as f:
    f.create_dataset("psi_finals", data=np.zeros((2, 9, 8, 8), dtype=np.complex64))
  # A v1 shard records no alphabet, so it is taken to be the subset code -- the only thing the
  # legacy generator could write -- and nine classes over four modes contradicts that.
  with pytest.raises(ValueError, match="its alphabet is"):
    validate_shard(path)


def test_non_square_frames_are_rejected(tmp_path: Path) -> None:
  path = tmp_path / "oblong.h5"
  with h5py.File(path, "w") as f:
    f.create_dataset("psi_finals", data=np.zeros((2, 15, 8, 16), dtype=np.complex64))
  with pytest.raises(ValueError, match="square frames"):
    validate_shard(path)


def test_seed_range_must_cover_every_sample(tmp_path: Path) -> None:
  """One seed per (realization, class): a shorter range means media were shared."""
  from csc.utils.hdf5 import write_attrs

  path = tmp_path / "short_seeds.h5"
  with h5py.File(path, "w") as f:
    f.create_dataset("psi_symbol", data=np.zeros((4, 15, 8, 8), dtype=np.complex64))
    write_attrs(
      f, {"schema_version": 2, "cn2": 1e-9, "split": "train", "seed_start": 0, "seed_end": 4}
    )
  with pytest.raises(ValueError, match="its own turbulence realization"):
    validate_shard(path)


def test_pilots_must_belong_to_a_symbol(tmp_path: Path) -> None:
  from csc.utils.hdf5 import write_attrs

  path = tmp_path / "orphan_pilots.h5"
  with h5py.File(path, "w") as f:
    f.create_dataset("psi_symbol", data=np.zeros((4, 15, 8, 8), dtype=np.complex64))
    f.create_dataset("psi_pilot", data=np.zeros((3, 15, 2, 8, 8), dtype=np.complex64))
    write_attrs(f, {"schema_version": 2, "cn2": 1e-9, "split": "train"})
  with pytest.raises(ValueError, match="every pilot must belong to a symbol"):
    validate_shard(path)


# --------------------------------------------------------------------------- seed disjointness


def _spec(split: str, seeds: tuple[int, int] | None, cn2: float = 1e-9, **kw) -> ShardSpec:
  return ShardSpec(
    path=f"{split}_{seeds}.h5",
    split=split,
    cn2=cn2,
    resolution=16,
    n_realizations=2,
    num_classes=15,
    seed_start=None if seeds is None else seeds[0],
    seed_end=None if seeds is None else seeds[1],
    **kw,
  )


def test_disjoint_splits_pass() -> None:
  check_seed_disjointness([_spec("train", (0, 100)), _spec("test", (100, 200))])


def test_overlapping_splits_are_rejected() -> None:
  """**Regression test for bug B3.**

  Two splits drawing on the same seeds share turbulence realizations, which is train/test leakage
  that inflates the result without ever looking wrong.  The legacy generator made this
  unfalsifiable by recording no seeds at all.
  """
  with pytest.raises(ValueError, match="train/test leakage"):
    check_seed_disjointness([_spec("train", (0, 150)), _spec("test", (100, 200))])


def test_touching_ranges_do_not_overlap() -> None:
  """The interval is half-open, so [0, 100) and [100, 200) are adjacent, not overlapping."""
  check_seed_disjointness([_spec("train", (0, 100)), _spec("test", (100, 200))])


def test_overlap_within_one_split_is_allowed() -> None:
  """Two train shards may legitimately be regenerations of the same seeds."""
  check_seed_disjointness([_spec("train", (0, 100)), _spec("train", (50, 150))])


def test_shards_without_seeds_are_skipped() -> None:
  check_seed_disjointness([_spec("train", None), _spec("test", None)])


# --------------------------------------------------------------------------- manifest


def test_build_manifest_over_a_v2_tree(v2_dataset: list[Path], tmp_path: Path) -> None:
  manifest = build_manifest(tmp_path / "v2" / "res016_bin1", require_seed_ranges=True)
  assert len(manifest) == len(v2_dataset)
  assert {s.split for s in manifest} == {"train", "val", "test"}
  assert len(manifest.cn2_values()) == 3


def test_manifest_filters(v2_dataset: list[Path], tmp_path: Path) -> None:
  manifest = build_manifest(tmp_path / "v2" / "res016_bin1")
  train = manifest.filter(split="train")
  assert len(train) == 3
  assert all(s.split == "train" for s in train)
  assert manifest.filter(split="train", resolution=999) == ()
  assert len(manifest.filter(require_pilots=True)) == len(manifest)


def test_filter_orders_by_turbulence_then_path(v2_dataset: list[Path], tmp_path: Path) -> None:
  """A weight vector is indexed against this order, so it must not follow filesystem iteration."""
  values = [s.cn2 for s in build_manifest(tmp_path / "v2" / "res016_bin1").filter(split="train")]
  assert values == sorted(values)


def test_filter_by_cn2_tolerates_float_round_trips(v2_dataset: list[Path], tmp_path: Path) -> None:
  manifest = build_manifest(tmp_path / "v2" / "res016_bin1")
  target = manifest.cn2_values()[0]
  assert len(manifest.filter(split="train", cn2=[target])) == 1
  assert len(manifest.filter(split="train", exclude_cn2=[target])) == 2


def test_manifest_roundtrips_through_json(v2_dataset: list[Path], tmp_path: Path) -> None:
  manifest = build_manifest(tmp_path / "v2" / "res016_bin1")
  path = manifest.save(tmp_path / "manifest.json")
  restored = DatasetManifest.load(path)
  assert restored.shards == manifest.shards
  assert len(restored.filter(split="test")) == 3


def test_manifest_resolves_relative_paths(v2_dataset: list[Path], tmp_path: Path) -> None:
  manifest = build_manifest(tmp_path / "v2" / "res016_bin1")
  for shard in manifest:
    assert not Path(shard.path).is_absolute(), "stored paths stay portable"
    assert manifest.resolve(shard).is_file()


def test_build_manifest_rejects_overlapping_splits(tmp_path: Path) -> None:
  root = tmp_path / "leaky"
  make_v2_shard(root / "train.h5", SyntheticSpec(split="train", n_realizations=4, seed_start=0))
  make_v2_shard(root / "test.h5", SyntheticSpec(split="test", n_realizations=4, seed_start=30))
  with pytest.raises(ValueError, match="train/test leakage"):
    build_manifest(root)


def test_build_manifest_needs_metadata_for_legacy_shards(tmp_path: Path) -> None:
  root = tmp_path / "legacy"
  make_v1_shard(root / "unnamed.h5")
  with pytest.raises(ValueError, match="does not record"):
    build_manifest(root)


def test_legacy_shards_can_be_adopted_with_overrides(tmp_path: Path) -> None:
  """The path back for the data that already exists: supply what the files never recorded."""
  root = tmp_path / "legacy"
  make_v1_shard(root / "unnamed.h5")
  with pytest.warns(UserWarning, match="leakage cannot be verified"):
    manifest = build_manifest(root, overrides={"unnamed.h5": {"split": "train", "cn2": 4.4e-9}})
  (shard,) = manifest.shards
  assert shard.split == "train"
  assert shard.cn2 == pytest.approx(4.4e-9)
  assert shard.schema_version == 1


def test_require_seed_ranges_refuses_unverifiable_shards(tmp_path: Path) -> None:
  root = tmp_path / "legacy"
  make_v1_shard(root / "laguerre_gaussian_data_train_easy.h5")
  with pytest.raises(ValueError, match="leakage is unverifiable"):
    build_manifest(root, require_seed_ranges=True)


def test_empty_root_is_an_error(tmp_path: Path) -> None:
  (tmp_path / "empty").mkdir()
  with pytest.raises(ValueError, match="no shards matched"):
    build_manifest(tmp_path / "empty")


def test_checksums_are_recorded_when_requested(v2_dataset: list[Path], tmp_path: Path) -> None:
  manifest = build_manifest(tmp_path / "v2" / "res016_bin1", checksum=True)
  for shard in manifest:
    assert shard.sha256 is not None and len(shard.sha256) == 64


def test_shard_spec_validation() -> None:
  with pytest.raises(ValueError, match="cn2 must be positive"):
    _spec("train", (0, 10), cn2=0.0)
  with pytest.raises(ValueError, match="empty seed range"):
    ShardSpec(
      path="x.h5",
      split="train",
      cn2=1e-9,
      resolution=16,
      n_realizations=1,
      num_classes=15,
      seed_start=10,
      seed_end=10,
    )
  with pytest.raises(ValueError, match="both seed bounds or neither"):
    ShardSpec(
      path="x.h5",
      split="train",
      cn2=1e-9,
      resolution=16,
      n_realizations=1,
      num_classes=15,
      seed_start=10,
    )


def test_log_cn2_is_the_natural_scale() -> None:
  assert _spec("train", (0, 10), cn2=1e-9).log_cn2 == pytest.approx(-9.0)


def test_a_saved_manifest_round_trips_from_anywhere(tmp_path: Path, v2_dataset: list[Path]) -> None:
  """**Regression test.**

  ``save`` used to write ``root`` in the caller's frame while ``load`` read it relative to the
  manifest file.  Those agree only when the manifest is written from the directory above the
  dataset, so it looked fine in tests and doubled the path in real use --
  ``data/v2/smoke/data/v2/smoke/train/...`` -- the first time anyone pointed csc-train at a
  manifest stored inside its own dataset directory.
  """
  root = v2_dataset[0].parent.parent
  manifest = build_manifest(root)

  inside = DatasetManifest.load(manifest.save(root / "manifest.json"))
  beside = DatasetManifest.load(manifest.save(root.parent / "manifest.json"))
  far = DatasetManifest.load(manifest.save(tmp_path / "elsewhere" / "manifest.json"))

  for restored in (inside, beside, far):
    assert len(restored.shards) == len(manifest.shards)
    for shard in restored.shards:
      assert (Path(restored.root) / shard.path).is_file(), (
        f"{shard.path} does not resolve under {restored.root}"
      )


def test_a_manifest_survives_the_dataset_moving(tmp_path: Path, v2_dataset: list[Path]) -> None:
  """Portability is the point of a relative root: the pair moves together."""
  import shutil

  root = v2_dataset[0].parent.parent
  build_manifest(root).save(root / "manifest.json")

  moved = tmp_path / "relocated"
  shutil.copytree(root, moved)
  restored = DatasetManifest.load(moved / "manifest.json")
  for shard in restored.shards:
    assert (Path(restored.root) / shard.path).is_file()
