"""Tests for the observable, normalisation, resize and conditioning transforms."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from csc.configs.data import NormaliseConfig
from csc.configs.model import ConditioningConfig
from csc.data.conditioning import SampleConditioning, attach_conditioning
from csc.data.manifest import build_manifest
from csc.data.sources import HDF5ShardSource
from csc.data.transforms import (
  Normalise,
  Resize,
  ToArrays,
  ToObservable,
  resize_area,
  to_observable,
)
from csc.testing.fixtures import CLASS_BITS, NUM_CLASSES


@pytest.fixture
def train_source(v2_dataset: list[Path], tmp_path: Path) -> HDF5ShardSource:
  manifest = build_manifest(tmp_path / "v2" / "res016_bin1")
  return HDF5ShardSource.from_manifest(manifest, manifest.filter(split="train"))


@pytest.fixture
def pilot_source(v2_dataset: list[Path], tmp_path: Path) -> HDF5ShardSource:
  manifest = build_manifest(tmp_path / "v2" / "res016_bin1")
  return HDF5ShardSource.from_manifest(manifest, manifest.filter(split="train"), load_pilots=True)


# --------------------------------------------------------------------------- observable


@pytest.mark.parametrize(
  ("observable", "channels"),
  [("intensity", 1), ("amplitude", 1), ("log_intensity", 1), ("complex_2ch", 2)],
)
def test_observable_shapes(observable: str, channels: int) -> None:
  field = np.ones((8, 8), dtype=np.complex64) * (3 + 4j)
  image = to_observable(field, observable)
  assert image.shape == (8, 8, channels)
  assert image.dtype == np.float32


def test_observable_values() -> None:
  field = np.array([[3 + 4j]], dtype=np.complex64)  # modulus 5
  assert to_observable(field, "amplitude")[0, 0, 0] == pytest.approx(5.0)
  assert to_observable(field, "intensity")[0, 0, 0] == pytest.approx(25.0)
  assert to_observable(field, "log_intensity")[0, 0, 0] == pytest.approx(np.log1p(25.0))
  np.testing.assert_allclose(to_observable(field, "complex_2ch")[0, 0], [3.0, 4.0])


def test_complex_channel_preserves_phase() -> None:
  """The one observable a coherent receiver could actually use."""
  a = to_observable(np.array([[1 + 0j]], dtype=np.complex64), "complex_2ch")
  b = to_observable(np.array([[0 + 1j]], dtype=np.complex64), "complex_2ch")
  assert not np.allclose(a, b)
  # The magnitude observables cannot tell them apart, which is the trade-off.
  np.testing.assert_allclose(
    to_observable(np.array([[1 + 0j]], dtype=np.complex64), "intensity"),
    to_observable(np.array([[0 + 1j]], dtype=np.complex64), "intensity"),
  )


def test_observable_handles_a_stack_of_references() -> None:
  fields = np.ones((3, 8, 8), dtype=np.complex64)
  assert to_observable(fields, "intensity").shape == (3, 8, 8, 1)


def test_unknown_observable() -> None:
  with pytest.raises(ValueError, match="unknown observable"):
    to_observable(np.ones((4, 4), dtype=np.complex64), "phase")


# --------------------------------------------------------------------------- resize


def test_resize_averages_its_window() -> None:
  """Area averaging, because a coarser sensor integrates rather than subsamples."""
  image = np.arange(16, dtype=np.float32).reshape(1, 4, 4, 1).squeeze(0)
  reduced = resize_area(image, 2)
  assert reduced.shape == (2, 2, 1)
  assert reduced[0, 0, 0] == pytest.approx(np.mean([0, 1, 4, 5]))
  assert reduced[1, 1, 0] == pytest.approx(np.mean([10, 11, 14, 15]))


def test_resize_is_a_noop_at_the_same_size() -> None:
  image = np.ones((8, 8, 1), dtype=np.float32)
  assert resize_area(image, 8) is image


def test_resize_preserves_the_mean() -> None:
  """Averaging conserves total signal, which subsampling would not."""
  rng = np.random.default_rng(0)
  image = rng.random((16, 16, 1)).astype(np.float32)
  assert resize_area(image, 4).mean() == pytest.approx(image.mean(), rel=1e-5)


def test_resize_handles_a_leading_reference_axis() -> None:
  assert resize_area(np.ones((3, 8, 8, 1), dtype=np.float32), 4).shape == (3, 4, 4, 1)


def test_resize_refuses_to_upsample() -> None:
  with pytest.raises(ValueError, match="invented detail"):
    resize_area(np.ones((4, 4, 1), dtype=np.float32), 8)


def test_resize_refuses_a_non_integral_ratio() -> None:
  """Interpolating would model a sensor geometry nothing in the experiment has."""
  with pytest.raises(ValueError, match="needs interpolation"):
    resize_area(np.ones((10, 10, 1), dtype=np.float32), 3)


# --------------------------------------------------------------------------- normalisation


def test_dataset_zscore_uses_the_supplied_statistics() -> None:
  normalise = Normalise(NormaliseConfig(kind="dataset_zscore"), mean=2.0, std=4.0)
  out = normalise._apply(np.array([[[6.0]]], dtype=np.float32))
  assert out[0, 0, 0] == pytest.approx(1.0, rel=1e-4)


def test_per_image_max_scales_to_unit_peak() -> None:
  normalise = Normalise(NormaliseConfig(kind="per_image_max"))
  image = np.array([[[1.0], [4.0]]], dtype=np.float32)
  assert normalise._apply(image).max() == pytest.approx(1.0, rel=1e-5)


def test_per_image_max_destroys_absolute_scale() -> None:
  """The reason it is not the default: scintillation-based Cn2 estimation needs absolute level."""
  normalise = Normalise(NormaliseConfig(kind="per_image_max"))
  faint = np.array([[[0.1], [0.2]]], dtype=np.float32)
  bright = faint * 1000.0
  np.testing.assert_allclose(normalise._apply(faint), normalise._apply(bright), rtol=1e-5)


def test_dataset_zscore_preserves_relative_brightness() -> None:
  """The contrast with per-image scaling: a brighter frame stays brighter."""
  normalise = Normalise(NormaliseConfig(kind="dataset_zscore"), mean=0.0, std=1.0)
  faint = np.array([[[0.1], [0.2]]], dtype=np.float32)
  assert normalise._apply(faint * 10).mean() > normalise._apply(faint).mean()


def test_none_is_the_identity() -> None:
  image = np.array([[[3.0]]], dtype=np.float32)
  np.testing.assert_array_equal(Normalise(NormaliseConfig(kind="none"))._apply(image), image)


def test_per_image_zscore_centres_and_scales() -> None:
  rng = np.random.default_rng(0)
  image = (rng.random((8, 8, 1)) * 5 + 3).astype(np.float32)
  out = Normalise(NormaliseConfig(kind="per_image_zscore"))._apply(image)
  assert out.mean() == pytest.approx(0.0, abs=1e-5)
  assert out.std() == pytest.approx(1.0, rel=1e-3)


def test_references_are_normalised_identically_to_the_symbol(train_source) -> None:
  """They are measurements of the same channel by the same detector; a different mapping would
  make the conditioning code a function of the normalisation."""
  from csc.data.transforms import Example

  normalise = Normalise(NormaliseConfig(kind="dataset_zscore"), mean=1.0, std=2.0)
  image = np.full((4, 4, 1), 5.0, dtype=np.float32)
  example = Example(
    image=image.copy(),
    label=0,
    log_cn2=-9.0,
    shard_id=0,
    realization_id=0,
    class_index=0,
    cond=np.full((2, 4, 4, 1), 5.0, dtype=np.float32),
  )
  normalise(example)
  np.testing.assert_allclose(example.cond[0], example.image, rtol=1e-6)


# --------------------------------------------------------------------------- assembly


def test_to_arrays_emits_the_batch_fields(train_source: HDF5ShardSource) -> None:
  example = ToObservable("intensity")(train_source[3])
  arrays = ToArrays()(Resize(8)(example))

  assert arrays["x"].shape == (8, 8, 1)
  assert arrays["x"].dtype == np.float32
  assert arrays["y"] == 3
  assert arrays["y_modes"].shape == (4,)
  np.testing.assert_array_equal(arrays["y_modes"], CLASS_BITS[3])
  assert arrays["log_cn2"].dtype == np.float32
  assert "cond" not in arrays


def test_mode_bits_are_always_present(train_source: HDF5ShardSource) -> None:
  """Per-mode bit error rate is a headline metric, so it must be computable from any run."""
  for index in range(NUM_CLASSES):
    arrays = ToArrays()(ToObservable()(train_source[index]))
    np.testing.assert_array_equal(arrays["y_modes"], CLASS_BITS[arrays["y"]])


def test_to_arrays_demands_conditioning_when_configured(train_source: HDF5ShardSource) -> None:
  example = ToObservable()(train_source[0])
  with pytest.raises(ValueError, match="SampleConditioning must run before"):
    ToArrays(include_conditioning=True, k_max=2)(example)


# --------------------------------------------------------------------------- conditioning


def _sampler(source, scope: str, k_max: int = 4, **kw) -> SampleConditioning:
  return SampleConditioning(
    source=source,
    config=ConditioningConfig(mechanism="film", scope=scope, k_max=k_max, encoder="cnn_mean", **kw),
  )


def test_same_realization_uses_the_symbols_own_pilots(pilot_source: HDF5ShardSource) -> None:
  """The physically meaningful setting: a reference through the identical medium."""
  sampler = _sampler(pilot_source, "same_realization", k_max=4)
  record = pilot_source[5]
  _, cond, mask, ids = sampler(record, np.random.default_rng(0))

  assert cond.shape == (4, 16, 16, 1)
  assert mask.dtype == np.bool_
  valid = ids[mask]
  assert (valid == record.realization_id).all(), "every pilot belongs to the symbol's own medium"


def test_same_cn2_draws_from_the_same_shard(train_source: HDF5ShardSource) -> None:
  """Same turbulence strength, different realization: the references the study conditions on."""
  sampler = _sampler(train_source, "same_cn2", k_max=3)
  record = train_source[20]
  _, _, mask, ids = sampler(record, np.random.default_rng(0))

  shard_start, shard_end = train_source.index.shard_slice(record.shard_id)
  lo = train_source.index.global_realization(record.shard_id, 0)
  hi = lo + train_source.index.shards[record.shard_id].n_realizations
  assert all(lo <= int(i) < hi for i in ids[mask])
  assert shard_end > shard_start


@pytest.mark.parametrize("scope", ["same_cn2", "global"])
def test_the_target_never_appears_in_its_own_references(
  train_source: HDF5ShardSource, scope: str
) -> None:
  """**The data-leakage regression test.**

  Drawing the target's own realization would put the symbol's exact channel -- and for the same
  class, very nearly the symbol itself -- into the model's input.
  """
  sampler = _sampler(train_source, scope, k_max=4)
  for index in range(0, len(train_source), 13):
    record = train_source[index]
    _, _, mask, ids = sampler(record, np.random.default_rng(index))
    assert record.realization_id not in set(ids[mask].tolist())


def test_references_are_distinct_realizations(train_source: HDF5ShardSource) -> None:
  """A repeated reference conveys nothing new through a static medium."""
  sampler = _sampler(train_source, "same_cn2", k_max=4, k_train="fixed")
  _, _, mask, ids = sampler(train_source[0], np.random.default_rng(0))
  valid = ids[mask].tolist()
  assert len(set(valid)) == len(valid)


def test_sampling_is_deterministic_in_the_seed(train_source: HDF5ShardSource) -> None:
  """Draws are a function of the seed, not of process-global RNG state that every worker would
  inherit identically."""
  sampler = _sampler(train_source, "same_cn2")
  record = train_source[7]
  a = sampler(record, np.random.default_rng(11))[1]
  b = sampler(record, np.random.default_rng(11))[1]
  c = sampler(record, np.random.default_rng(12))[1]
  np.testing.assert_array_equal(a, b)
  assert not np.array_equal(a, c)


def test_uniform_k_varies_but_stays_within_k_max(train_source: HDF5ShardSource) -> None:
  """One model covers every K, so an accuracy-vs-K curve needs one training run."""
  sampler = _sampler(train_source, "same_cn2", k_max=4)
  counts = {
    int(sampler(train_source[0], np.random.default_rng(seed))[2].sum()) for seed in range(40)
  }
  assert counts <= {1, 2, 3, 4}
  assert len(counts) > 1, "uniform K must actually vary"


def test_fixed_k_always_fills_every_slot(train_source: HDF5ShardSource) -> None:
  sampler = _sampler(train_source, "same_cn2", k_max=3, k_train="fixed")
  for seed in range(5):
    assert int(sampler(train_source[0], np.random.default_rng(seed))[2].sum()) == 3


def test_evaluation_mode_always_uses_k_max(train_source: HDF5ShardSource) -> None:
  """Comparable results need every example scored with the same number of references."""
  sampler = _sampler(train_source, "same_cn2", k_max=3)
  sampler.training = False
  for seed in range(5):
    assert int(sampler(train_source[0], np.random.default_rng(seed))[2].sum()) == 3


def test_padding_is_zero_and_masked(train_source: HDF5ShardSource) -> None:
  sampler = _sampler(train_source, "same_cn2", k_max=4)
  _, cond, mask, ids = sampler(train_source[0], np.random.default_rng(3))
  padded = ~mask
  if padded.any():
    assert np.all(cond[padded] == 0.0)
    assert np.all(ids[padded] == -1)


def test_same_realization_without_pilots_is_refused(train_source: HDF5ShardSource) -> None:
  with pytest.raises(ValueError, match="needs pilot beams"):
    _sampler(train_source, "same_realization")


def test_shuffled_scope_is_not_a_sampling_strategy(train_source: HDF5ShardSource) -> None:
  with pytest.raises(ValueError, match="null test"):
    _sampler(train_source, "shuffled")


def test_mechanism_without_references_is_refused(train_source: HDF5ShardSource) -> None:
  with pytest.raises(ValueError, match="takes no reference images"):
    SampleConditioning(source=train_source, config=ConditioningConfig(mechanism="oracle_cn2"))


def test_attach_conditioning_produces_a_complete_example(pilot_source: HDF5ShardSource) -> None:
  transform = attach_conditioning(_sampler(pilot_source, "same_realization", k_max=2))
  example = transform(pilot_source[9], np.random.default_rng(0))
  assert example.image.shape == (16, 16, 1)
  assert example.cond is not None and example.cond.shape == (2, 16, 16, 1)
  assert example.cond_mask is not None and example.cond_mask.shape == (2,)

  arrays = ToArrays(include_conditioning=True, k_max=2)(example)
  assert arrays["cond"].shape == (2, 16, 16, 1)
  assert arrays["cond_mask"].dtype == np.bool_


def test_k_eval_zero_masks_all_pilots(pilot_source: HDF5ShardSource) -> None:
  """k_eval=0 is used at evaluation time to test variable-K models with zero active pilots."""
  sampler = _sampler(pilot_source, "same_realization", k_max=4, k_eval=0)
  sampler.training = False
  _, cond, mask, ids = sampler(pilot_source[0], np.random.default_rng(0))
  assert cond.shape == (4, 16, 16, 1)
  assert np.all(cond == 0.0)
  assert not np.any(mask)
  assert np.all(ids == -1)


def test_pilot_subset_restricts_selected_pilot_indices(pilot_source: HDF5ShardSource) -> None:
  """pilot_subset=(2,) restricts single-pilot sampling to pilot index 2."""
  sampler = _sampler(pilot_source, "same_realization", k_max=1, k_train="fixed", pilot_subset=(2,))
  transform = attach_conditioning(sampler)
  example = transform(pilot_source[0], np.random.default_rng(0))
  assert example.cond_mask is not None and bool(example.cond_mask[0]) is True
  assert example.cond_chars is not None and int(example.cond_chars[0]) == 2


def test_derangement_never_preserves_realization_id() -> None:
  """_derangement guarantees that shuffled pilots come from a different realization."""
  from csc.eval.predict import _derangement

  rng = np.random.default_rng(42)
  real_ids = np.repeat(np.arange(8), 2)
  perm = _derangement(len(real_ids), real_ids, rng)
  assert perm.shape == real_ids.shape
  assert np.all(real_ids[perm] != real_ids)


