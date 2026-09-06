"""Tests for :mod:`csc.configs.data`."""

from __future__ import annotations

import dataclasses

import pytest

from csc.configs.data import (
  OBSERVABLES,
  AugmentConfig,
  DataConfig,
  MixtureConfig,
  NormaliseConfig,
)

# --------------------------------------------------------------------------- normalisation


def test_normalise_defaults_need_dataset_statistics() -> None:
  config = NormaliseConfig()
  assert config.kind == "dataset_zscore"
  assert config.needs_dataset_statistics is True


def test_explicit_statistics_short_circuit_the_manifest_lookup() -> None:
  config = NormaliseConfig(mean=0.5, std=0.25)
  assert config.needs_dataset_statistics is False


def test_per_image_normalisation_needs_no_statistics() -> None:
  assert NormaliseConfig(kind="per_image_max").needs_dataset_statistics is False
  assert NormaliseConfig(kind="none").needs_dataset_statistics is False


def test_mean_and_std_must_be_set_together() -> None:
  with pytest.raises(ValueError, match="both mean and std"):
    NormaliseConfig(mean=0.5)
  with pytest.raises(ValueError, match="both mean and std"):
    NormaliseConfig(std=0.5)


def test_explicit_statistics_are_rejected_for_other_kinds() -> None:
  """Silently ignoring a mean/std the user set would be worse than refusing it."""
  with pytest.raises(ValueError, match="only apply to dataset_zscore"):
    NormaliseConfig(kind="per_image_max", mean=0.0, std=1.0)


@pytest.mark.parametrize(
  ("kwargs", "match"), [({"eps": 0.0}, "eps"), ({"mean": 0.0, "std": 0.0}, "std")]
)
def test_normalise_validation(kwargs: dict, match: str) -> None:
  with pytest.raises(ValueError, match=match):
    NormaliseConfig(**kwargs)


# --------------------------------------------------------------------------- mixture


def test_concat_resolves_to_no_weights() -> None:
  assert MixtureConfig().resolve_weights(n_shards=13) is None


def test_weighted_defaults_to_uniform_per_shard() -> None:
  weights = MixtureConfig(kind="weighted").resolve_weights(n_shards=4)
  assert weights == pytest.approx((0.25, 0.25, 0.25, 0.25))


def test_explicit_weights_are_normalised() -> None:
  weights = MixtureConfig(kind="weighted", weights=(1.0, 3.0)).resolve_weights(n_shards=2)
  assert weights == pytest.approx((0.25, 0.75))


def test_weight_count_must_match_the_shard_count() -> None:
  """A silently truncated or padded weight vector would skew the whole training distribution."""
  config = MixtureConfig(kind="weighted", weights=(1.0, 2.0))
  with pytest.raises(ValueError, match="3 shards"):
    config.resolve_weights(n_shards=3)


def test_weights_are_rejected_for_concat() -> None:
  with pytest.raises(ValueError, match="only apply to mixture kind"):
    MixtureConfig(kind="concat", weights=(1.0,))


@pytest.mark.parametrize(
  "weights", [(), (-1.0, 2.0), (0.0, 0.0)], ids=["empty", "negative", "all-zero"]
)
def test_bad_weights_rejected(weights: tuple[float, ...]) -> None:
  with pytest.raises(ValueError, match="weights"):
    MixtureConfig(kind="weighted", weights=weights)


# --------------------------------------------------------------------------- augmentation


def test_augment_defaults_are_physical() -> None:
  """The defaults must be label-preserving: roll and pointing jitter plus detector noise."""
  config = AugmentConfig()
  assert config.uses_nonphysical_augmentation is False
  assert config.roll_deg == (-5.0, 5.0), "small mount tolerance is on by default"
  assert config.rotate_deg is None, "free rotation discards orientation as a cue; off by default"
  assert config.flip_horizontal is False
  assert config.shot_noise_photons is not None
  assert config.read_sigma > 0


@pytest.mark.parametrize(
  "kwargs",
  [{"mixup_alpha": 0.2}, {"cutmix_alpha": 1.0}, {"random_erasing_p": 0.25}],
  ids=["mixup", "cutmix", "erasing"],
)
def test_group_d_flags_the_run_as_nonphysical(kwargs: dict) -> None:
  """Intensities do not superpose; enabling these must be recorded, not silent."""
  assert AugmentConfig(**kwargs).uses_nonphysical_augmentation is True


def test_none_disables_everything() -> None:
  config = AugmentConfig.none()
  assert config.is_identity is True
  assert config.roll_deg == (0.0, 0.0)
  assert config.shift_px == (0.0, 0.0)
  assert config.shot_noise_photons is None
  assert config.read_sigma == 0.0
  assert config.uses_nonphysical_augmentation is False


def test_default_config_is_not_the_identity() -> None:
  assert AugmentConfig().is_identity is False


@pytest.mark.parametrize(
  ("kwargs", "match"),
  [
    ({"roll_deg": (5.0, -5.0)}, "ordered"),
    ({"shift_px": (3.0, -3.0)}, "ordered"),
    ({"crop_frac": (0.5, 1.5)}, "crop_frac"),
    ({"crop_frac": (0.0, 0.5)}, "crop_frac"),
    ({"shot_noise_photons": 0.0}, "shot_noise_photons"),
    ({"read_sigma": -0.1}, "read_sigma"),
    ({"hot_pixel_rate": 1.5}, "hot_pixel_rate"),
    ({"random_erasing_p": 2.0}, "random_erasing_p"),
    ({"adc_bits": 0}, "adc_bits"),
    ({"adc_bits": 64}, "adc_bits"),
  ],
)
def test_augment_validation(kwargs: dict, match: str) -> None:
  with pytest.raises(ValueError, match=match):
    AugmentConfig(**kwargs)


# --------------------------------------------------------------------------- data


def test_data_requires_a_dataset_name() -> None:
  with pytest.raises(ValueError, match="non-empty registry name"):
    DataConfig(dataset="")


@pytest.mark.parametrize("observable", OBSERVABLES)
def test_every_declared_observable_constructs(observable: str) -> None:
  config = DataConfig(dataset="d", observable=observable)
  assert config.input_channels == (2 if observable == "complex_2ch" else 1)


def test_unknown_observable_is_rejected() -> None:
  with pytest.raises(ValueError, match="unknown observable"):
    DataConfig(dataset="d", observable="phase")


@pytest.mark.parametrize(
  ("kwargs", "match"),
  [
    ({"array_resolution": 0}, "array_resolution"),
    ({"shuffle_buffer": 0}, "shuffle_buffer"),
    ({"workers": -1}, "workers"),
    ({"prefetch": -1}, "prefetch"),
  ],
)
def test_data_validation(kwargs: dict, match: str) -> None:
  with pytest.raises(ValueError, match=match):
    DataConfig(dataset="d", **kwargs)


def test_for_eval_makes_the_pipeline_deterministic() -> None:
  """Two evaluations of one checkpoint must agree exactly, so nothing may be random."""
  train = DataConfig(
    dataset="lg15/train",
    val_dataset="lg15/val",
    augment=AugmentConfig(mixup_alpha=0.2),
    sampling="uniform_class",
  )
  evaluation = train.for_eval("lg15/test")

  assert evaluation.dataset == "lg15/test"
  assert evaluation.val_dataset is None
  assert evaluation.shuffle is False
  assert evaluation.drop_remainder is False, "dropping the tail would silently shrink the test set"
  assert evaluation.sampling == "all_classes", "the eval set must be exactly enumerable"
  assert evaluation.augment.is_identity is True
  assert evaluation.augment.uses_nonphysical_augmentation is False


def test_for_eval_preserves_the_input_mapping() -> None:
  """Observable, normalisation and resolution define the model's input; changing them between
  training and evaluation would silently measure a different model."""
  train = DataConfig(
    dataset="lg15/train",
    observable="log_intensity",
    array_resolution=100,
    normalise=NormaliseConfig(kind="per_image_max"),
  )
  evaluation = train.for_eval("lg15/test")
  assert evaluation.observable == "log_intensity"
  assert evaluation.array_resolution == 100
  assert evaluation.normalise == train.normalise


def test_for_eval_does_not_mutate_the_original() -> None:
  train = DataConfig(dataset="lg15/train", shuffle=True)
  train.for_eval("lg15/test")
  assert train.shuffle is True


def test_configs_are_frozen_and_hashable() -> None:
  config = DataConfig(dataset="d")
  with pytest.raises(dataclasses.FrozenInstanceError):
    config.dataset = "other"  # type: ignore[misc]
  assert hash(config) == hash(DataConfig(dataset="d"))
  assert config != DataConfig(dataset="other")
