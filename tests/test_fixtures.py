"""Tests for the synthetic fixtures themselves.

The fixtures are load-bearing: dozens of later tests trust their shapes, their seeds and the
linearity invariant they encode.  A silent change here would weaken those tests without failing
anything, so the fixtures get their own tests.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from csc.testing.fixtures import (
  CLASS_BITS,
  MODES,
  NUM_CLASSES,
  SyntheticSpec,
  class_bits,
  make_v2_shard,
  synthetic_mode_fields,
)
from csc.utils.hdf5 import read_attrs

# ------------------------------------------------------------------ class encoding


def test_class_bits_cover_every_nonzero_combination() -> None:
  """All 15 codes must be distinct and none may be the empty transmission."""
  codes = {class_bits(c) for c in range(NUM_CLASSES)}
  assert len(codes) == NUM_CLASSES
  assert (0, 0, 0, 0) not in codes


def test_class_bits_match_the_generation_loop_order() -> None:
  """The mapping must reproduce data_generation.py exactly, or every stored label shifts."""
  import itertools

  expected = [
    (a1, a2, a3, a4)
    for a4, a3, a2, a1 in itertools.product(range(2), repeat=4)
    if any((a1, a2, a3, a4))
  ]
  assert [class_bits(c) for c in range(NUM_CLASSES)] == expected


def test_class_bits_endpoints() -> None:
  assert class_bits(0) == (1, 0, 0, 0), "class 0 is mode 1 alone"
  assert class_bits(14) == (1, 1, 1, 1), "class 14 is all four modes"


@pytest.mark.parametrize("bad", [-1, NUM_CLASSES, 100])
def test_class_bits_rejects_out_of_range(bad: int) -> None:
  with pytest.raises(ValueError, match="class index must be"):
    class_bits(bad)


def test_class_bits_array_shape() -> None:
  assert CLASS_BITS.shape == (NUM_CLASSES, len(MODES))
  assert CLASS_BITS.sum(axis=1).min() == 1, "every class transmits at least one mode"


# ------------------------------------------------------------------ synthetic fields


def test_mode_fields_shape_and_dtype() -> None:
  fields = synthetic_mode_fields(seed=0, resolution=16)
  assert fields.shape == (len(MODES), 16, 16)
  assert fields.dtype == np.complex64
  assert np.isfinite(fields).all()


def test_mode_fields_are_deterministic_in_the_seed() -> None:
  np.testing.assert_array_equal(synthetic_mode_fields(7), synthetic_mode_fields(7))
  assert not np.array_equal(synthetic_mode_fields(7), synthetic_mode_fields(8))


def test_mode_fields_differ_between_modes() -> None:
  """If the modes were identical, every class would look the same and tests would pass vacuously."""
  fields = synthetic_mode_fields(seed=3)
  for i in range(len(MODES)):
    for j in range(i + 1, len(MODES)):
      assert not np.allclose(fields[i], fields[j])


# ------------------------------------------------------------------ v1 shard


def test_v1_shard_layout(v1_shard: Path, spec: SyntheticSpec) -> None:
  with h5py.File(v1_shard, "r") as f:
    assert list(f.keys()) == ["psi_finals"]
    data = f["psi_finals"]
    assert data.shape == (spec.n_realizations, NUM_CLASSES, spec.resolution, spec.resolution)
    assert data.dtype == np.complex64
    assert dict(f.attrs) == {}, "the legacy format carries no metadata at all"


def test_v1_shard_reproduces_the_shared_medium_defect(v1_shard: Path) -> None:
  """All 15 classes of a realization must be linear combinations of ONE mode basis.

  This is the legacy behaviour (E2 in the audit).  The fixture must reproduce it so that
  ``test_seed_derivation`` has a meaningful "before" to contrast with.
  """
  with h5py.File(v1_shard, "r") as f:
    data = f["psi_finals"][0]  # (15, H, W)

  # Class 0 is mode 1; class 1 is mode 2; class 2 is modes 1+2.  Under a shared medium the
  # third is exactly the sum of the first two.
  assert class_bits(0) == (1, 0, 0, 0)
  assert class_bits(1) == (0, 1, 0, 0)
  assert class_bits(2) == (1, 1, 0, 0)
  np.testing.assert_allclose(data[2], data[0] + data[1], rtol=1e-5, atol=1e-6)


# ------------------------------------------------------------------ v2 shard


def test_v2_shard_layout(v2_shard: Path, spec: SyntheticSpec) -> None:
  n, res, p = spec.n_realizations, spec.resolution, spec.n_pilots
  with h5py.File(v2_shard, "r") as f:
    assert f["psi_symbol"].shape == (n, NUM_CLASSES, res, res)
    assert f["psi_pilot"].shape == (n, NUM_CLASSES, p, res, res)
    assert f["seeds"].shape == (n, NUM_CLASSES)
    assert f["coeffs"].shape == (n, NUM_CLASSES, len(MODES))
    assert f["psi_symbol"].dtype == np.complex64


def test_v2_shard_metadata_is_complete(v2_shard: Path, spec: SyntheticSpec) -> None:
  with h5py.File(v2_shard, "r") as f:
    attrs = read_attrs(f)
  assert attrs["schema_version"] == 2
  assert attrs["cn2"] == pytest.approx(spec.cn2)
  assert attrs["split"] == "train"
  assert attrs["resolution"] == spec.resolution
  assert attrs["modes"] == [list(m) for m in MODES]
  assert attrs["seed_start"] == spec.seed_start
  assert attrs["seed_end"] == spec.seed_end


def test_v2_seeds_are_unique_per_realization_and_class(v2_shard: Path) -> None:
  """The whole point of the redesign: every sample gets its own turbulence realization."""
  with h5py.File(v2_shard, "r") as f:
    seeds = f["seeds"][:]
  assert len(np.unique(seeds)) == seeds.size
  # And in particular, two classes at the same realization must NOT share a medium.
  assert seeds[0, 0] != seeds[0, 1]


def test_v2_classes_at_one_index_are_not_linear_combinations(v2_shard: Path) -> None:
  """The contrast with v1: independent media break cross-class linearity.

  ``psi[2]`` is modes 1+2 through medium C; ``psi[0] + psi[1]`` is mode 1 through medium A plus
  mode 2 through medium B.  Those are different fields, and if they were not, the fixture would
  not be exercising the property the redesign is about.
  """
  with h5py.File(v2_shard, "r") as f:
    data = f["psi_symbol"][0]
  assert not np.allclose(data[2], data[0] + data[1], rtol=1e-3, atol=1e-4)


def test_v2_symbol_equals_the_weighted_sum_of_its_own_pilots(v2_shard: Path) -> None:
  """Linearity *within* one medium -- the invariant the real generator must also satisfy.

  This is the synthetic counterpart of ``test_symbol_pilot_consistency`` at step 69.
  """
  with h5py.File(v2_shard, "r") as f:
    symbols = f["psi_symbol"][:]
    pilots = f["psi_pilot"][:]
    coeffs = f["coeffs"][:]

  for i in (0, 3):
    for c in (0, 7, 14):
      reconstructed = np.tensordot(coeffs[i, c], pilots[i, c], axes=(0, 0))
      np.testing.assert_allclose(symbols[i, c], reconstructed, rtol=1e-4, atol=1e-6)


def test_v2_coefficients_are_the_class_bits_when_jitter_is_off(v2_shard: Path) -> None:
  with h5py.File(v2_shard, "r") as f:
    coeffs = f["coeffs"][:]
  np.testing.assert_allclose(coeffs[0].real, CLASS_BITS.astype(np.float32), atol=1e-6)
  np.testing.assert_allclose(coeffs[0].imag, 0.0, atol=1e-6)


def test_v2_coefficient_jitter_perturbs_but_preserves_support(tmp_path: Path) -> None:
  """Jitter may change amplitudes and phases, but never which modes are present."""
  jittered = make_v2_shard(
    tmp_path / "jittered.h5",
    SyntheticSpec(coeff_amp_sigma=0.05, coeff_phase_sigma=0.1),
  )
  with h5py.File(jittered, "r") as f:
    coeffs = f["coeffs"][:]

  support = (np.abs(coeffs) > 0).astype(np.int8)
  for i in range(support.shape[0]):
    np.testing.assert_array_equal(support[i], CLASS_BITS)
  assert not np.allclose(np.abs(coeffs[0, 14]), 1.0), "amplitude jitter must actually apply"


def test_v2_shard_without_pilots(tmp_path: Path) -> None:
  path = make_v2_shard(tmp_path / "nopilot.h5", with_pilots=False)
  with h5py.File(path, "r") as f:
    assert "psi_pilot" not in f
    assert read_attrs(f)["n_pilots"] == 0


# ------------------------------------------------------------------ multi-shard dataset


def test_v2_dataset_fixture_has_disjoint_seed_ranges(v2_dataset: list[Path]) -> None:
  """Overlapping seeds between splits would be train/test leakage (bug B3)."""
  per_split: dict[str, list[np.ndarray]] = {}
  for path in v2_dataset:
    with h5py.File(path, "r") as f:
      per_split.setdefault(read_attrs(f)["split"], []).append(f["seeds"][:].ravel())

  seed_sets = {split: set(np.concatenate(chunks).tolist()) for split, chunks in per_split.items()}
  assert set(seed_sets) == {"train", "val", "test"}
  for a in seed_sets:
    for b in seed_sets:
      if a < b:
        assert not seed_sets[a] & seed_sets[b], f"{a} and {b} share medium seeds"


def test_v2_dataset_fixture_spans_the_cn2_grid(v2_dataset: list[Path]) -> None:
  cn2_by_split: dict[str, set[float]] = {}
  for path in v2_dataset:
    with h5py.File(path, "r") as f:
      attrs = read_attrs(f)
    cn2_by_split.setdefault(attrs["split"], set()).add(attrs["cn2"])
  assert all(len(values) == 3 for values in cn2_by_split.values())
