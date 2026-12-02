"""Tests for the assembled grain pipeline, its statistics, augmentation and registry."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from csc.configs.data import AugmentConfig, DataConfig, MixtureConfig, NormaliseConfig
from csc.configs.model import ConditioningConfig
from csc.data.augment import apply_detector_noise, apply_frame_transform
from csc.data.manifest import DatasetManifest, build_manifest
from csc.data.pipeline import build_pipeline
from csc.data.registry import CN2_GRID, HELDOUT_INTERP, DatasetSpec, resolve_dataset
from csc.data.sources import HDF5ShardSource
from csc.data.stats import compute_stats, stats_key
from csc.testing.fixtures import NUM_CLASSES, SyntheticSpec, make_v2_shard

RES = 16


@pytest.fixture
def manifest(tmp_path: Path) -> DatasetManifest:
  """Three turbulence levels across train and val, with disjoint seeds."""
  seed = 0
  for split, n in (("train", 8), ("val", 4)):
    for cn2 in (4.4e-10, 4.4e-9, 4.4e-8):
      spec = SyntheticSpec(n_realizations=n, cn2=cn2, split=split, seed_start=seed, resolution=RES)
      make_v2_shard(tmp_path / split / f"cn2-{cn2:.1e}.h5", spec)
      seed = spec.seed_end
  return build_manifest(tmp_path, require_seed_ranges=True)


def data_config(**overrides) -> DataConfig:
  base = dict(
    dataset="test",
    array_resolution=8,
    workers=0,
    augment=AugmentConfig.none(),
    normalise=NormaliseConfig(kind="dataset_zscore", mean=0.0, std=1.0),
  )
  return DataConfig(**{**base, **overrides})


def pipeline(manifest: DatasetManifest, *, split: str = "train", **kwargs):
  kwargs.setdefault("seed", 0)
  kwargs.setdefault("batch_size", 4)
  kwargs.setdefault("training", True)
  kwargs.setdefault("num_epochs", 1)
  config = kwargs.pop("config", data_config())
  return build_pipeline(config, manifest=manifest, shards=manifest.filter(split=split), **kwargs)


# --------------------------------------------------------------------------- shapes


def test_batch_shapes(manifest: DatasetManifest) -> None:
  spec = pipeline(manifest)
  batch = next(iter(spec))
  assert batch.x.shape == (4, 8, 8, 1)
  assert batch.x.dtype == np.float32
  assert batch.y.shape == (4,)
  assert batch.y_modes.shape == (4, 4)
  assert batch.log_cn2.shape == (4,)
  assert batch.cond is None


def test_reported_facts_match_the_data(manifest: DatasetManifest) -> None:
  """The trainer needs these before pulling a batch: the LR schedule spans the step count and the
  model validates itself against the resolution it will receive."""
  spec = pipeline(manifest)
  assert spec.num_samples == 3 * 8 * NUM_CLASSES
  assert spec.steps_per_epoch == spec.num_samples // 4
  assert spec.resolution == 8
  assert spec.num_classes == NUM_CLASSES
  assert spec.input_channels == 1
  assert len(spec.cn2_values) == 3


def test_labels_cover_every_class(manifest: DatasetManifest) -> None:
  spec = pipeline(manifest, batch_size=32)
  seen = set()
  for batch in spec:
    seen.update(np.asarray(batch.y).tolist())
  assert seen == set(range(NUM_CLASSES))


def test_mode_bits_agree_with_the_label(manifest: DatasetManifest) -> None:
  from csc.testing.fixtures import CLASS_BITS

  batch = next(iter(pipeline(manifest, batch_size=16)))
  for label, bits in zip(batch.y, batch.y_modes, strict=True):
    np.testing.assert_array_equal(bits, CLASS_BITS[label])


def test_two_channel_observable(manifest: DatasetManifest) -> None:
  spec = pipeline(manifest, config=data_config(observable="complex_2ch"))
  assert next(iter(spec)).x.shape == (4, 8, 8, 2)
  assert spec.input_channels == 2


def test_epoch_length(manifest: DatasetManifest) -> None:
  spec = pipeline(manifest, batch_size=5, num_epochs=1)
  assert sum(1 for _ in spec) == spec.steps_per_epoch


# --------------------------------------------------------------------------- determinism


def test_same_seed_gives_the_same_stream(manifest: DatasetManifest) -> None:
  """The whole point of a seeded pipeline: a run is reproducible from its config alone."""
  first = [b.y.copy() for b in pipeline(manifest, seed=7)]
  second = [b.y.copy() for b in pipeline(manifest, seed=7)]
  assert len(first) == len(second)
  for a, b in zip(first, second, strict=True):
    np.testing.assert_array_equal(a, b)


def test_different_seeds_give_different_streams(manifest: DatasetManifest) -> None:
  a = np.concatenate([b.y for b in pipeline(manifest, seed=7)])
  b = np.concatenate([b.y for b in pipeline(manifest, seed=8)])
  assert not np.array_equal(a, b)


def test_augmentation_is_deterministic_in_the_seed(manifest: DatasetManifest) -> None:
  config = data_config(augment=AugmentConfig(roll_deg=(-10, 10), read_sigma=0.05))
  a = next(iter(pipeline(manifest, config=config, seed=3))).x
  b = next(iter(pipeline(manifest, config=config, seed=3))).x
  np.testing.assert_array_equal(a, b)


def test_iterator_resumes_from_a_checkpoint(manifest: DatasetManifest) -> None:
  """**The property that makes "resume" mean what it says.**

  Training 200 steps and training 100, checkpointing, resuming and training 100 more must produce
  the same model -- which requires the data stream to continue, not restart.
  """
  uninterrupted = [b.y.copy() for b in pipeline(manifest, seed=5)]

  resumable = iter(pipeline(manifest, seed=5))
  prefix = [next(resumable).y.copy() for _ in range(5)]
  state = resumable.get_state()

  revived = iter(pipeline(manifest, seed=5))
  revived.set_state(state)
  suffix = [batch.y.copy() for batch in revived]

  for expected, got in zip(uninterrupted, prefix + suffix, strict=True):
    np.testing.assert_array_equal(expected, got)


# --------------------------------------------------------------------------- mixing


def test_concat_sees_every_sample_once(manifest: DatasetManifest) -> None:
  spec = pipeline(manifest, batch_size=1, num_epochs=1)
  ids = [(int(b.shard_id[0]), int(b.realization_id[0]), int(b.y[0])) for b in spec]
  assert len(ids) == spec.num_samples
  assert len(set(ids)) == spec.num_samples, "concat must not duplicate or drop samples"


def test_weighted_mixing_follows_the_configured_weights(manifest: DatasetManifest) -> None:
  """How a study over-samples the strong-turbulence regimes where the models actually differ."""
  config = data_config(mixture=MixtureConfig(kind="weighted", weights=(8.0, 1.0, 1.0)))
  spec = build_pipeline(
    config,
    manifest=manifest,
    shards=manifest.filter(split="train"),
    seed=0,
    batch_size=64,
    training=True,
  )
  iterator = iter(spec)
  shards = np.concatenate([np.asarray(next(iterator).shard_id) for _ in range(12)])
  fractions = [float((shards == i).mean()) for i in range(3)]
  assert fractions[0] == pytest.approx(0.8, abs=0.05)
  assert fractions[1] == pytest.approx(0.1, abs=0.05)
  assert fractions[2] == pytest.approx(0.1, abs=0.05)


def test_weight_count_must_match_the_shard_count(manifest: DatasetManifest) -> None:
  config = data_config(mixture=MixtureConfig(kind="weighted", weights=(1.0, 1.0)))
  with pytest.raises(ValueError, match="3 shards"):
    build_pipeline(config, manifest=manifest, shards=manifest.filter(split="train"), batch_size=4)


def test_empty_shard_list_is_refused(manifest: DatasetManifest) -> None:
  with pytest.raises(ValueError, match="filter matched nothing"):
    build_pipeline(data_config(), manifest=manifest, shards=(), batch_size=4)


# --------------------------------------------------------------------------- conditioning


def conditional(manifest: DatasetManifest, scope: str, k_max: int = 4, **kwargs):
  return pipeline(
    manifest,
    conditioning=ConditioningConfig(mechanism="film", scope=scope, k_max=k_max, encoder="cnn_mean"),
    **kwargs,
  )


@pytest.mark.parametrize("scope", ["same_realization", "same_cn2", "global"])
def test_conditional_batch_shapes(manifest: DatasetManifest, scope: str) -> None:
  spec = conditional(manifest, scope)
  batch = next(iter(spec))
  assert batch.cond.shape == (4, 4, 8, 8, 1)
  assert batch.cond_mask.shape == (4, 4)
  assert batch.cond_mask.dtype == np.bool_
  assert spec.has_conditioning and spec.k_max == 4


def test_same_realization_references_share_the_symbols_medium(
  manifest: DatasetManifest,
) -> None:
  """The only scope whose references travelled the symbol's own medium."""
  batch = next(iter(conditional(manifest, "same_realization")))
  for row, mask in zip(batch.cond_realization_ids, batch.cond_mask, strict=True):
    valid = row[mask]
    assert len(set(valid.tolist())) == 1, "all pilots belong to one realization"
  np.testing.assert_array_equal(batch.cond_realization_ids[:, 0], batch.realization_id)


@pytest.mark.parametrize("scope", ["same_cn2", "global"])
def test_no_target_leaks_into_its_own_references(manifest: DatasetManifest, scope: str) -> None:
  """**Data-leakage regression test, at the pipeline level.**"""
  for batch in conditional(manifest, scope, batch_size=16):
    for target, refs, mask in zip(
      batch.realization_id, batch.cond_realization_ids, batch.cond_mask, strict=True
    ):
      assert int(target) not in set(refs[mask].tolist())


def test_variable_k_is_masked_not_resized(manifest: DatasetManifest) -> None:
  """Fixed shapes are what let one model serve every K without retracing."""
  counts = set()
  for batch in conditional(manifest, "same_cn2", batch_size=16):
    assert batch.cond.shape[1] == 4, "the slot count never changes"
    counts.update(batch.cond_mask.sum(axis=1).tolist())
  assert counts <= {1, 2, 3, 4}
  assert len(counts) > 1, "training must vary K"


def test_evaluation_fills_every_slot(manifest: DatasetManifest) -> None:
  spec = conditional(manifest, "same_cn2", training=False, num_epochs=1)
  for batch in spec:
    assert (batch.cond_mask.sum(axis=1) == 4).all()


def test_padded_reference_slots_are_zero(manifest: DatasetManifest) -> None:
  batch = next(iter(conditional(manifest, "same_cn2", batch_size=16)))
  padded = ~batch.cond_mask
  if padded.any():
    assert np.all(batch.cond[padded] == 0.0)


def test_same_realization_needs_pilots(tmp_path: Path) -> None:
  make_v2_shard(
    tmp_path / "train.h5", SyntheticSpec(n_realizations=4, resolution=RES), with_pilots=False
  )
  manifest = build_manifest(tmp_path)
  with pytest.raises(ValueError, match="cannot be recovered afterwards"):
    build_pipeline(
      data_config(),
      manifest=manifest,
      shards=manifest.shards,
      conditioning=ConditioningConfig(
        mechanism="film", scope="same_realization", k_max=2, encoder="cnn_mean"
      ),
      batch_size=2,
    )


# --------------------------------------------------------------------------- statistics


def test_statistics_are_computed_when_missing(manifest: DatasetManifest) -> None:
  spec = pipeline(manifest, config=data_config(normalise=NormaliseConfig()))
  assert spec.stats is not None
  assert spec.stats.std > 0
  assert spec.stats.resolution == 8, "measured at the resolution the normaliser is applied at"


def test_statistics_normalise_the_stream(manifest: DatasetManifest) -> None:
  """A z-scored stream should be roughly centred; otherwise the mapping is not being applied."""
  spec = pipeline(manifest, config=data_config(normalise=NormaliseConfig()), batch_size=32)
  values = np.concatenate([np.asarray(b.x).ravel() for b in spec])
  assert abs(values.mean()) < 0.15
  assert 0.7 < values.std() < 1.4


def test_explicit_statistics_win(manifest: DatasetManifest) -> None:
  spec = pipeline(manifest, config=data_config(normalise=NormaliseConfig(mean=2.0, std=3.0)))
  assert spec.stats is not None
  assert spec.stats.mean == pytest.approx(2.0)


def test_statistics_depend_on_resolution(manifest: DatasetManifest) -> None:
  """Area-averaging reduces variance, so full-resolution statistics would overstate the spread."""
  source = HDF5ShardSource.from_manifest(manifest, manifest.filter(split="train"))
  full = compute_stats(source, observable="intensity", resolution=RES, seed=0)
  reduced = compute_stats(source, observable="intensity", resolution=4, seed=0)
  assert reduced.std < full.std
  assert reduced.mean == pytest.approx(full.mean, rel=1e-3), "averaging preserves the mean"


def test_statistics_are_reproducible(manifest: DatasetManifest) -> None:
  source = HDF5ShardSource.from_manifest(manifest, manifest.filter(split="train"))
  a = compute_stats(source, max_samples=32, seed=1)
  b = compute_stats(source, max_samples=32, seed=1)
  assert (a.mean, a.std) == (b.mean, b.std)


def test_stats_key_separates_incompatible_statistics() -> None:
  assert stats_key("d", "intensity", 100) != stats_key("d", "amplitude", 100)
  assert stats_key("d", "intensity", 100) != stats_key("d", "intensity", 50)


def test_constant_data_is_reported_rather_than_silently_normalised(tmp_path: Path) -> None:
  import h5py

  from csc.utils.hdf5 import write_attrs

  path = tmp_path / "flat" / "train.h5"
  path.parent.mkdir(parents=True)
  with h5py.File(path, "w") as f:
    f.create_dataset("psi_symbol", data=np.ones((2, 15, 8, 8), dtype=np.complex64))
    write_attrs(
      f,
      {"schema_version": 2, "cn2": 1e-9, "split": "train", "seed_start": 0, "seed_end": 30},
    )
  manifest = build_manifest(tmp_path / "flat")
  source = HDF5ShardSource.from_manifest(manifest, manifest.shards)
  with pytest.raises(ValueError, match="zero variance"):
    compute_stats(source)


# --------------------------------------------------------------------------- augmentation


def test_frame_transform_is_a_noop_when_disabled() -> None:
  image = np.random.default_rng(0).random((8, 8, 1)).astype(np.float32)
  out = apply_frame_transform(image, np.random.default_rng(0), AugmentConfig.none())
  np.testing.assert_array_equal(out, image)


def test_frame_transform_preserves_shape_and_dtype() -> None:
  image = np.random.default_rng(0).random((8, 8, 1)).astype(np.float32)
  out = apply_frame_transform(
    image, np.random.default_rng(0), AugmentConfig(roll_deg=(-15, 15), shift_px=(-2, 2))
  )
  assert out.shape == image.shape and out.dtype == np.float32
  assert not np.allclose(out, image)


def test_frame_transform_moves_symbol_and_references_together() -> None:
  """One camera, one pointing: a different frame per reference would be physically incoherent."""
  rng = np.random.default_rng(0)
  frame = rng.random((8, 8, 1)).astype(np.float32)
  stacked = np.stack([frame, frame, frame])
  out = apply_frame_transform(
    stacked, np.random.default_rng(1), AugmentConfig(roll_deg=(20, 20), shift_px=(0, 0))
  )
  np.testing.assert_allclose(out[0], out[1])
  np.testing.assert_allclose(out[0], out[2])


def test_shot_noise_is_signal_dependent() -> None:
  """The character of shot noise: bright pixels are relatively cleaner than faint ones."""
  config = AugmentConfig(roll_deg=(0, 0), shift_px=(0, 0), shot_noise_photons=1e4, read_sigma=0.0)
  rng = np.random.default_rng(0)
  faint = np.full((64, 64, 1), 0.01, dtype=np.float32)
  bright = np.full((64, 64, 1), 1.0, dtype=np.float32)

  faint_rel = (apply_detector_noise(faint, rng, config) / 0.01).std()
  bright_rel = (apply_detector_noise(bright, rng, config) / 1.0).std()
  assert faint_rel > bright_rel


def test_read_noise_is_additive_and_signal_independent() -> None:
  config = AugmentConfig(roll_deg=(0, 0), shift_px=(0, 0), shot_noise_photons=None, read_sigma=0.1)
  rng = np.random.default_rng(0)
  image = np.zeros((128, 128, 1), dtype=np.float32)
  assert apply_detector_noise(image, rng, config).std() == pytest.approx(0.1, rel=0.1)


def test_saturation_clips_at_the_full_well() -> None:
  config = AugmentConfig(
    roll_deg=(0, 0), shift_px=(0, 0), shot_noise_photons=None, read_sigma=0.0, full_well=0.5
  )
  out = apply_detector_noise(
    np.full((4, 4, 1), 2.0, dtype=np.float32), np.random.default_rng(0), config
  )
  assert out.max() == pytest.approx(0.5)


def test_quantisation_produces_discrete_levels() -> None:
  config = AugmentConfig(
    roll_deg=(0, 0), shift_px=(0, 0), shot_noise_photons=None, read_sigma=0.0, adc_bits=3
  )
  image = np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8, 1)
  out = apply_detector_noise(image, np.random.default_rng(0), config)
  assert len(np.unique(out)) <= 2**3


def test_augmentation_preserves_the_label(manifest: DatasetManifest) -> None:
  """Every default augmentation is label-preserving; that is the criterion for shipping it on."""
  plain = next(iter(pipeline(manifest, config=data_config(), seed=4)))
  augmented = next(
    iter(
      pipeline(
        manifest,
        config=data_config(
          augment=AugmentConfig(roll_deg=(-5, 5), shift_px=(-1, 1), read_sigma=0.02)
        ),
        seed=4,
      )
    )
  )
  np.testing.assert_array_equal(plain.y, augmented.y)
  np.testing.assert_array_equal(plain.y_modes, augmented.y_modes)
  assert not np.allclose(plain.x, augmented.x)


def test_evaluation_is_never_augmented(manifest: DatasetManifest) -> None:
  """Two evaluations of one checkpoint must agree exactly."""
  config = data_config(augment=AugmentConfig(roll_deg=(-30, 30), read_sigma=0.5))
  a = next(iter(pipeline(manifest, config=config, training=False, num_epochs=1))).x
  b = next(iter(pipeline(manifest, config=config, training=False, num_epochs=1))).x
  np.testing.assert_array_equal(a, b)


# --------------------------------------------------------------------------- registry


def test_registry_names_follow_the_convention() -> None:
  from csc.registry import DATASETS

  names = DATASETS.names()
  assert "lg15/res100_bin5/train/all_cn2" in names
  assert "lg15/res100_bin5/test/cn2_grid" in names
  assert "lg15/res500_bin1/train/all_cn2" in names


def test_every_registered_dataset_is_well_formed() -> None:
  from csc.registry import DATASETS

  for name in DATASETS.names():
    spec = DATASETS.get(name)
    assert isinstance(spec, DatasetSpec)
    assert spec.name == name
    assert spec.split in ("train", "val", "test")
    assert spec.description, f"{name} needs a description"


def test_heldout_split_is_the_complement_of_the_training_view() -> None:
  """Training on the complement of the held-out levels, so the two views cannot overlap."""
  from csc.data.registry import heldout_sets
  from csc.registry import DATASETS

  interpolation, _ = heldout_sets()
  train = DATASETS.get("lg15/res100_bin5/train/cn2_interp_holdout")
  test = DATASETS.get("lg15/res100_bin5/test/cn2_interp_only")
  # Against the *resolved* set rather than the raw constant: the interpolation study gives up any
  # level it would otherwise share with the extrapolation study, so the two report different
  # claims rather than overlapping ones.
  assert set(train.exclude_cn2) == set(test.only_cn2) == set(interpolation)
  assert set(HELDOUT_INTERP) < set(CN2_GRID), "the held-out levels must be interior to the grid"


def test_resolve_selects_the_right_shards(manifest: DatasetManifest) -> None:
  spec = DatasetSpec(name="tmp/train", split="train", resolution=RES, sensor_pool=1)
  assert len(spec.resolve(manifest)) == 3


def test_resolve_filters_by_turbulence(manifest: DatasetManifest) -> None:
  spec = DatasetSpec(
    name="tmp/one", split="train", resolution=RES, sensor_pool=1, only_cn2=(4.4e-9,)
  )
  (shard,) = spec.resolve(manifest)
  assert shard.cn2 == pytest.approx(4.4e-9)


def test_resolve_reports_what_the_manifest_actually_holds(manifest: DatasetManifest) -> None:
  """An empty dataset would otherwise surface much later as a confusing zero-length pipeline."""
  spec = DatasetSpec(name="tmp/missing", split="train", resolution=999)
  with pytest.raises(ValueError, match="matched no shards"):
    spec.resolve(manifest)


def test_resolve_dataset_uses_the_global_registry(manifest: DatasetManifest) -> None:
  from csc.data.registry import register_dataset

  register_dataset(
    DatasetSpec(name="unit-test/train", split="train", resolution=RES, description="fixture")
  )
  assert len(resolve_dataset("unit-test/train", manifest)) == 3


# --------------------------------------------------------------------------- prefetch


@pytest.mark.slow
def test_worker_count_does_not_change_the_stream(manifest: DatasetManifest) -> None:
  """Prefetch workers are a throughput knob, not an experimental variable.

  If the number of workers changed the sample order or the augmentation draws, then tuning the
  input pipeline for speed would silently change the model.  Every draw is a function of the
  example's index and the pipeline seed, never of process-global ``np.random`` state, which each
  worker would inherit identically.
  """
  single = [b.y.copy() for b in pipeline(manifest, seed=11)]
  multi = [b.y.copy() for b in pipeline(manifest, seed=11, config=data_config(workers=2))]
  assert len(single) == len(multi)
  for a, b in zip(single, multi, strict=True):
    np.testing.assert_array_equal(a, b)


@pytest.mark.slow
def test_conditional_stream_is_also_worker_independent(manifest: DatasetManifest) -> None:
  """Conditioning selection derives from a per-record seed, so it must survive sharding too."""
  conditioning = ConditioningConfig(mechanism="film", scope="same_cn2", k_max=4, encoder="cnn_mean")
  single = next(iter(pipeline(manifest, conditioning=conditioning, seed=3, batch_size=8)))
  multi = next(
    iter(
      pipeline(
        manifest,
        conditioning=conditioning,
        seed=3,
        batch_size=8,
        config=data_config(workers=2),
      )
    )
  )
  np.testing.assert_array_equal(single.cond_mask, multi.cond_mask)
  np.testing.assert_array_equal(single.cond_realization_ids, multi.cond_realization_ids)


def test_grain_can_read_its_flags_without_an_absl_main() -> None:
  """Grain's absl flags must be parsed before a worker process starts.

  Grain reads ``--grain_enable_multiprocess_worker_profiling`` when it spawns workers, and absl
  refuses to hand over any flag before a command line has been parsed.  The entrypoints here use
  argparse, so something has to parse absl's flags on their behalf, or every ``--workers`` above
  zero fails at the first batch with an error naming a profiling flag nobody set.
  """
  result = subprocess.run(
    [
      sys.executable,
      "-c",
      textwrap.dedent(
        """
                from absl import flags
                import grain  # noqa: F401
                from csc.data.pipeline import _ensure_absl_flags_parsed

                assert not flags.FLAGS.is_parsed(), "nothing should have parsed them yet"
                _ensure_absl_flags_parsed()
                print(flags.FLAGS.grain_enable_multiprocess_worker_profiling)
                """
      ),
    ],
    capture_output=True,
    text=True,
    check=False,
  )
  assert result.returncode == 0, result.stderr
  assert result.stdout.strip() in ("True", "False")
