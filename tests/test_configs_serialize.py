"""Tests for :mod:`csc.configs.serialize`."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from csc.configs.base import (
  ConstantSchedule,
  CosineSchedule,
  ExponentialSchedule,
  OptimConfig,
  TrainConfig,
)
from csc.configs.data import AugmentConfig, DataConfig, MixtureConfig, NormaliseConfig
from csc.configs.model import ConditioningConfig, HeadConfig
from csc.configs.serialize import (
  TYPE_KEY,
  canonical_json,
  config_hash,
  from_dict,
  from_json,
  read_json,
  to_dict,
  to_json,
  write_json,
)

ROUNDTRIP_CASES = [
  pytest.param(TrainConfig(), id="train-defaults"),
  pytest.param(TrainConfig(num_epochs=None, num_steps=5000, seed=7), id="train-steps"),
  pytest.param(OptimConfig(), id="optim-defaults"),
  pytest.param(OptimConfig(name="lion", ema_decay=0.999), id="optim-lion-ema"),
  pytest.param(CosineSchedule(peak=3e-4, warmup_steps=500), id="cosine"),
  pytest.param(ConstantSchedule(), id="constant"),
  pytest.param(ExponentialSchedule(decay_rate=0.9), id="exponential"),
  pytest.param(NormaliseConfig(mean=0.5, std=0.25), id="normalise"),
  pytest.param(MixtureConfig(kind="weighted", weights=(1.0, 2.0, 3.0)), id="mixture"),
  pytest.param(AugmentConfig(), id="augment-defaults"),
  pytest.param(AugmentConfig.none(), id="augment-none"),
  pytest.param(AugmentConfig(crop_frac=(0.9, 1.0), adc_bits=12), id="augment-optionals"),
  pytest.param(ConditioningConfig(mechanism="film", stages=(0, 2)), id="conditioning"),
  pytest.param(HeadConfig(label_smoothing=0.1), id="head"),
  pytest.param(DataConfig(dataset="lg15/train"), id="data-defaults"),
]


@pytest.mark.parametrize("config", ROUNDTRIP_CASES)
def test_roundtrip_equality(config: object) -> None:
  assert from_dict(to_dict(config)) == config


@pytest.mark.parametrize("config", ROUNDTRIP_CASES)
def test_roundtrip_preserves_hashability(config: object) -> None:
  """Configs are dict keys and set members; a list where a tuple belongs breaks both."""
  restored = from_dict(to_dict(config))
  assert hash(restored) == hash(config)


@pytest.mark.parametrize("config", ROUNDTRIP_CASES)
def test_json_roundtrip(config: object) -> None:
  assert from_json(to_json(config)) == config


def test_tuples_survive_the_roundtrip_as_tuples() -> None:
  """JSON has no tuples; a list read back would be unhashable and compare unequal."""
  config = MixtureConfig(kind="weighted", weights=(1.0, 2.0))
  assert to_dict(config)["weights"] == [1.0, 2.0], "written as a plain array, for readability"
  assert from_dict(to_dict(config)).weights == (1.0, 2.0)
  assert isinstance(from_dict(to_dict(config)).weights, tuple)


def test_optional_tuple_roundtrips_both_ways() -> None:
  """`tuple[float, float] | None` must restore a tuple when set and None when not."""
  assert from_dict(to_dict(AugmentConfig(crop_frac=(0.8, 1.0)))).crop_frac == (0.8, 1.0)
  assert from_dict(to_dict(AugmentConfig(crop_frac=None))).crop_frac is None


def test_optional_scalars_roundtrip() -> None:
  assert from_dict(to_dict(TrainConfig(early_stopping_patience=20))).early_stopping_patience == 20
  assert from_dict(to_dict(TrainConfig())).early_stopping_patience is None
  assert from_dict(to_dict(OptimConfig(grad_clip_norm=None))).grad_clip_norm is None


def test_nested_configs_roundtrip() -> None:
  config = OptimConfig(name="sgd", schedule=CosineSchedule(peak=5e-4, warmup_steps=100))
  restored = from_dict(to_dict(config))
  assert restored == config
  assert isinstance(restored.schedule, CosineSchedule)


def test_polymorphic_fields_rebuild_the_concrete_subclass() -> None:
  """The field is declared as the abstract base, so ``__type__`` is what carries the truth."""
  for schedule_cls in (ConstantSchedule, CosineSchedule, ExponentialSchedule):
    restored = from_dict(to_dict(OptimConfig(schedule=schedule_cls())))
    assert type(restored.schedule) is schedule_cls


def test_polymorphic_head_rebuilds() -> None:
  payload = to_dict(HeadConfig(label_smoothing=0.2))
  assert payload[TYPE_KEY].endswith("HeadConfig")
  assert type(from_dict(payload)) is HeadConfig


def test_explicit_type_wins_over_the_cls_argument() -> None:
  """`cls` may be the abstract base a field was declared with; ``__type__`` is more specific."""
  from csc.configs.base import ScheduleConfig

  restored = from_dict(to_dict(CosineSchedule(peak=1e-4)), ScheduleConfig)
  assert type(restored) is CosineSchedule


def test_cls_is_used_when_no_type_key_is_present() -> None:
  payload = to_dict(TrainConfig(seed=3), include_types=False)
  assert TYPE_KEY not in payload
  assert from_dict(payload, TrainConfig).seed == 3


def test_missing_type_and_missing_cls_is_an_error() -> None:
  with pytest.raises(ValueError, match="no __type__ in the payload"):
    from_dict({"seed": 1})


def test_unknown_field_is_rejected_loudly() -> None:
  """A typo in a hand-edited config.json must fail, not be silently dropped."""
  payload = to_dict(TrainConfig())
  payload["btach_size"] = 64
  with pytest.raises(ValueError, match="unknown field"):
    from_dict(payload)


def test_unknown_field_error_lists_the_real_names() -> None:
  payload = to_dict(TrainConfig())
  payload["lr"] = 1e-3
  with pytest.raises(ValueError) as excinfo:
    from_dict(payload)
  assert "batch_size" in str(excinfo.value)


def test_validation_still_runs_on_reconstruction() -> None:
  """Reconstruction goes through ``__init__``, so ``__post_init__`` checks are not bypassed."""
  payload = to_dict(TrainConfig())
  payload["num_steps"] = 100  # now both epochs and steps are set
  with pytest.raises(ValueError, match="exactly one"):
    from_dict(payload)


def test_unresolvable_type_key_is_reported() -> None:
  with pytest.raises(ValueError, match="cannot import module"):
    from_dict({TYPE_KEY: "csc.does_not_exist.Thing"})


def test_non_dataclass_type_key_is_rejected() -> None:
  with pytest.raises(ValueError, match="not a class"):
    from_dict({TYPE_KEY: "json.dumps"})


def test_unserialisable_value_is_reported() -> None:
  @dataclasses.dataclass(frozen=True)
  class Bad:
    value: object = object()

  with pytest.raises(TypeError, match="cannot serialise"):
    to_dict(Bad())


# --------------------------------------------------------------------------- hashing


def test_hash_is_stable_across_identical_configs() -> None:
  assert config_hash(TrainConfig()) == config_hash(TrainConfig())


def test_hash_changes_when_any_value_changes() -> None:
  base = config_hash(TrainConfig(seed=0))
  assert config_hash(TrainConfig(seed=1)) != base
  assert config_hash(TrainConfig(batch_size=128)) != base
  assert config_hash(OptimConfig(schedule=CosineSchedule(peak=1e-3))) != config_hash(
    OptimConfig(schedule=CosineSchedule(peak=1.0000001e-3))
  )


def test_hash_is_invariant_to_key_order() -> None:
  """Dict insertion order must not change a run's identity."""
  forward = to_dict(TrainConfig())
  reordered = dict(reversed(list(forward.items())))
  assert config_hash(from_dict(forward)) == config_hash(from_dict(reordered))
  assert canonical_json(from_dict(forward)) == canonical_json(from_dict(reordered))


def test_hash_survives_a_roundtrip() -> None:
  config = OptimConfig(name="lion", schedule=ExponentialSchedule(peak=2e-4))
  assert config_hash(from_dict(to_dict(config))) == config_hash(config)


def test_hash_length_is_configurable_and_hex() -> None:
  digest = config_hash(TrainConfig())
  assert len(digest) == 8
  assert all(c in "0123456789abcdef" for c in digest)
  assert len(config_hash(TrainConfig(), length=16)) == 16


def test_canonical_json_is_compact_and_sorted() -> None:
  text = canonical_json(TrainConfig())
  assert " " not in text
  keys = list(json.loads(text))
  assert keys == sorted(keys)


# --------------------------------------------------------------------------- files


def test_write_and_read_json(tmp_path: Path) -> None:
  config = OptimConfig(name="adamw", schedule=CosineSchedule(peak=3e-4, warmup_steps=200))
  path = write_json(config, tmp_path / "nested" / "config.json")
  assert path.exists(), "parent directories must be created"
  assert read_json(path) == config


def test_written_json_is_human_readable(tmp_path: Path) -> None:
  """`config.json` is the first thing anyone opens; it must not be a wall of tagged objects."""
  path = write_json(TrainConfig(batch_size=256), tmp_path / "config.json")
  text = path.read_text()
  assert '"batch_size": 256' in text
  assert text.endswith("\n")
  assert text.count(TYPE_KEY) == 1, "only the root node is tagged for a flat config"
