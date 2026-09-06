"""Tests for :mod:`csc.configs.experiment` -- the cross-field checks.

Every test here corresponds to a failure that, in the previous codebase, surfaced only after a job
had been queued and run.
"""

from __future__ import annotations

import dataclasses

import pytest

from csc.configs.base import TrainConfig
from csc.configs.data import DataConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.model import ConditioningConfig, ModelConfig
from csc.configs.serialize import from_dict, to_dict


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ToyModelConfig(ModelConfig):
  """A backbone with a 16x total downsampling factor, like the legacy 4-pool CNN."""

  downsample: int = 16

  @property
  def name(self) -> str:
    return "toy"

  @property
  def supports(self) -> frozenset[str]:
    return super().supports | {"film"}

  def build(self, *, rngs):
    raise NotImplementedError

  def validate_for_input(self, height: int, width: int) -> None:
    super().validate_for_input(height, width)
    if min(height, width) // self.downsample < 4:
      raise ValueError(
        f"toy needs >= {4 * self.downsample}px; {height}x{width} leaves a "
        f"{min(height, width) // self.downsample}px feature map"
      )


def make(**overrides) -> ExperimentConfig:
  """A valid baseline experiment, with targeted overrides."""
  defaults = dict(
    name="toy_baseline",
    model=_ToyModelConfig(),
    data=DataConfig(dataset="lg15/train", val_dataset="lg15/val", array_resolution=100),
    train=TrainConfig(num_epochs=1),
  )
  return ExperimentConfig(**{**defaults, **overrides})


# --------------------------------------------------------------------------- basics


def test_baseline_is_valid() -> None:
  config = make()
  assert config.name == "toy_baseline"
  assert config.model.requires_conditioning is False
  assert len(config.config_hash) == 8


@pytest.mark.parametrize("bad", ["", " ", "my experiment", "a\\b", "trailing "])
def test_name_must_be_filesystem_safe(bad: str) -> None:
  """The name becomes a directory; spaces and backslashes make every downstream path fragile."""
  with pytest.raises(ValueError, match="name must be"):
    make(name=bad)


def test_slashes_are_allowed_for_grouping() -> None:
  """Sweeps use names like 'cond_ablation/film/seed0' to group runs into subdirectories."""
  assert make(name="cond_ablation/film/seed0").name == "cond_ablation/film/seed0"


# --------------------------------------------------------------------------- resolution


def test_degenerate_resolution_is_rejected_at_load() -> None:
  """A 16x downsample on a 50px input leaves a 3px feature map -- catch it before training."""
  with pytest.raises(ValueError, match="leaves a 3px feature map"):
    make(data=DataConfig(dataset="d", val_dataset="v", array_resolution=50))


def test_adequate_resolution_passes() -> None:
  make(data=DataConfig(dataset="d", val_dataset="v", array_resolution=100))


def test_resolution_check_is_deferred_when_unpinned() -> None:
  """With array_resolution=None the resolution comes from the manifest, so defer the check."""
  config = make(data=DataConfig(dataset="d", val_dataset="v", array_resolution=None))
  with pytest.raises(ValueError, match="leaves a 3px feature map"):
    config.validate_against_dataset(resolution=50, num_classes=15, has_pilots=True)


def test_validate_against_dataset_accepts_a_good_dataset() -> None:
  make().validate_against_dataset(resolution=100, num_classes=15, has_pilots=True)


def test_class_count_mismatch_is_caught_against_the_dataset() -> None:
  with pytest.raises(ValueError, match="has 7 classes but"):
    make().validate_against_dataset(resolution=100, num_classes=7, has_pilots=True)


def test_same_realization_without_pilots_is_caught() -> None:
  """The dataset must actually carry reference beams through each symbol's own medium."""
  config = make(
    model=_ToyModelConfig(
      conditioning=ConditioningConfig(mechanism="film", scope="same_realization")
    )
  )
  with pytest.raises(ValueError, match="carries no pilots"):
    config.validate_against_dataset(resolution=100, num_classes=15, has_pilots=False)


def test_same_cn2_does_not_require_pilots() -> None:
  config = make(
    model=_ToyModelConfig(conditioning=ConditioningConfig(mechanism="film", scope="same_cn2"))
  )
  config.validate_against_dataset(resolution=100, num_classes=15, has_pilots=False)


# --------------------------------------------------------------------------- conditioning


def test_shared_pool_is_rejected_for_same_realization() -> None:
  """Each example's references are its own pilots; there is no pool shared across the batch."""
  with pytest.raises(ValueError, match="no pool shared across the batch"):
    make(
      model=_ToyModelConfig(
        conditioning=ConditioningConfig(
          mechanism="film", scope="same_realization", share_pool_within_batch=True
        )
      )
    )


def test_shared_pool_is_allowed_for_same_cn2() -> None:
  make(
    model=_ToyModelConfig(
      conditioning=ConditioningConfig(
        mechanism="film", scope="same_cn2", share_pool_within_batch=True
      )
    )
  )


def test_shuffled_scope_is_rejected_for_training() -> None:
  """Shuffled references are the null test; training on them would be training on noise."""
  with pytest.raises(ValueError, match="evaluation-time null test"):
    make(model=_ToyModelConfig(conditioning=ConditioningConfig(mechanism="film", scope="shuffled")))


def test_k_max_on_an_unconditional_model_is_rejected() -> None:
  """Setting k_max here means someone expected it to do something; say so rather than ignore it."""
  with pytest.raises(ValueError, match="no conditioning mechanism but k_max"):
    make(model=_ToyModelConfig(conditioning=ConditioningConfig(k_max=4)))


def test_k_sweep_beyond_k_max_is_rejected() -> None:
  with pytest.raises(ValueError, match="the extra references have no encoder slots"):
    make(
      model=_ToyModelConfig(conditioning=ConditioningConfig(mechanism="film", k_max=4)),
      eval=EvalConfig(k_sweep=(1, 2, 8)),
    )


def test_k_sweep_on_an_unconditional_model_is_rejected() -> None:
  with pytest.raises(ValueError, match="model is unconditional"):
    make(eval=EvalConfig(k_sweep=(1, 2)))


def test_k_sweep_requires_uniform_k_training() -> None:
  """A model trained at a fixed K has never seen the others; the sweep would measure drift."""
  with pytest.raises(ValueError, match="requires k_train='uniform'"):
    make(
      model=_ToyModelConfig(
        conditioning=ConditioningConfig(mechanism="film", k_max=4, k_train="fixed")
      ),
      eval=EvalConfig(k_sweep=(1, 4)),
    )


def test_valid_k_sweep_passes() -> None:
  config = make(
    model=_ToyModelConfig(conditioning=ConditioningConfig(mechanism="film", k_max=4)),
    eval=EvalConfig(k_sweep=(1, 2, 4)),
  )
  assert config.eval.k_sweep == (1, 2, 4)


# --------------------------------------------------------------------------- metrics


def test_best_metric_must_be_namespaced() -> None:
  with pytest.raises(ValueError, match="must be namespaced"):
    make(train=TrainConfig(num_epochs=1, best_metric="accuracy"))


def test_val_metric_without_a_val_dataset_is_rejected() -> None:
  """Model selection with nothing to select on -- the legacy runs' silent default."""
  with pytest.raises(ValueError, match="nothing to select on"):
    make(data=DataConfig(dataset="d", val_dataset=None, array_resolution=100))


def test_train_metric_works_without_a_val_dataset() -> None:
  make(
    data=DataConfig(dataset="d", val_dataset=None, array_resolution=100),
    train=TrainConfig(num_epochs=1, best_metric="train/loss", best_metric_mode="min"),
  )


def test_early_stopping_requires_a_val_dataset() -> None:
  with pytest.raises(ValueError, match="early stopping requires"):
    make(
      data=DataConfig(dataset="d", val_dataset=None, array_resolution=100),
      train=TrainConfig(
        num_epochs=1,
        best_metric="train/loss",
        best_metric_mode="min",
        early_stopping_patience=5,
      ),
    )


# --------------------------------------------------------------------------- eval config


@pytest.mark.parametrize(
  ("kwargs", "match"),
  [
    ({"bootstrap": -1}, "bootstrap"),
    ({"reference_pool_size": 0}, "reference_pool_size"),
    ({"k_sweep": (0, 1)}, "k_sweep values"),
    ({"k_sweep": (1, 1)}, "duplicate"),
    ({"datasets": ("a", "a")}, "unique"),
  ],
)
def test_eval_validation(kwargs: dict, match: str) -> None:
  with pytest.raises(ValueError, match=match):
    EvalConfig(**kwargs)


# --------------------------------------------------------------------------- derived


def test_hash_is_stable_and_sensitive() -> None:
  assert make().config_hash == make().config_hash
  assert make(name="other").config_hash != make().config_hash
  assert make(train=TrainConfig(num_epochs=1, seed=9)).config_hash != make().config_hash


def test_summary_is_flat_and_loggable() -> None:
  summary = make().summary()
  assert summary["model"] == "toy"
  assert summary["conditioning"] == "none"
  assert summary["scope"] == "-", "scope is meaningless without conditioning"
  assert summary["k_max"] == 0
  assert all(isinstance(v, (str, int, float, bool)) for v in summary.values())


def test_summary_reports_conditioning_when_enabled() -> None:
  summary = make(
    model=_ToyModelConfig(
      conditioning=ConditioningConfig(mechanism="film", scope="same_cn2", k_max=4)
    )
  ).summary()
  assert summary["conditioning"] == "film"
  assert summary["scope"] == "same_cn2"
  assert summary["k_max"] == 4


def test_summary_omits_scope_for_mechanisms_without_references() -> None:
  """`oracle_cn2` reads the true Cn2 scalar, so reporting a reference scope would be misleading."""
  summary = make(
    model=_ToyModelConfig(conditioning=ConditioningConfig(mechanism="oracle_cn2"))
  ).summary()
  assert summary["conditioning"] == "oracle_cn2"
  assert summary["scope"] == "-"
  assert summary["k_max"] == 0


def test_nonphysical_augmentation_is_surfaced() -> None:
  from csc.configs.data import AugmentConfig

  config = make(
    data=DataConfig(
      dataset="d",
      val_dataset="v",
      array_resolution=100,
      augment=AugmentConfig(mixup_alpha=0.2),
    )
  )
  assert config.uses_nonphysical_augmentation is True
  assert config.summary()["nonphysical_augmentation"] is True


def test_experiment_roundtrips_through_json() -> None:
  config = make(
    model=_ToyModelConfig(conditioning=ConditioningConfig(mechanism="film", k_max=4)),
    eval=EvalConfig(datasets=("a", "b"), k_sweep=(1, 4)),
  )
  restored = from_dict(to_dict(config))
  assert restored == config
  assert restored.config_hash == config.config_hash
