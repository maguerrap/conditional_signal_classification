"""Tests for :mod:`csc.configs.model` -- the model interface, heads and conditioning."""

from __future__ import annotations

import dataclasses

import pytest

from csc.configs.model import (
  CONDITIONING_MECHANISMS,
  NO_CONDITIONING,
  REFERENCE_ENCODERS,
  ConditioningConfig,
  HeadConfig,
  ModelConfig,
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ToyModelConfig(ModelConfig):
  """A minimal concrete subclass, standing in until real backbones land at step 17."""

  width: int = 8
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
        f"toy needs at least {4 * self.downsample}px input; {height}x{width} would leave a "
        f"{min(height, width) // self.downsample}px feature map"
      )


# --------------------------------------------------------------------------- heads


def test_the_head_is_a_softmax_over_symbols() -> None:
  """There is one head.  See HeadConfig's docstring for why the per-bit variants were removed."""
  assert HeadConfig().kind == "softmax"


def test_label_smoothing_validation() -> None:
  assert HeadConfig(label_smoothing=0.1).label_smoothing == pytest.approx(0.1)
  with pytest.raises(ValueError, match="label_smoothing"):
    HeadConfig(label_smoothing=1.0)
  with pytest.raises(ValueError, match="label_smoothing"):
    HeadConfig(label_smoothing=-0.1)


# --------------------------------------------------------------------------- conditioning


def test_default_conditioning_is_disabled() -> None:
  assert NO_CONDITIONING.enabled is False
  assert NO_CONDITIONING.needs_reference_images is False
  assert NO_CONDITIONING.needs_pilots is False


@pytest.mark.parametrize("mechanism", CONDITIONING_MECHANISMS)
def test_every_declared_mechanism_constructs(mechanism: str) -> None:
  config = ConditioningConfig(mechanism=mechanism)
  assert config.enabled is (mechanism != "none")


@pytest.mark.parametrize("encoder", REFERENCE_ENCODERS)
def test_every_declared_encoder_constructs(encoder: str) -> None:
  assert ConditioningConfig(mechanism="film", encoder=encoder).encoder == encoder


def test_oracle_needs_no_reference_images() -> None:
  """The oracle conditions on the true scalar Cn2, so the loader must not fetch references."""
  config = ConditioningConfig(mechanism="oracle_cn2")
  assert config.enabled is True
  assert config.needs_reference_images is False
  assert config.needs_pilots is False


def test_pilots_are_needed_only_for_same_realization() -> None:
  assert ConditioningConfig(mechanism="film", scope="same_realization").needs_pilots is True
  assert ConditioningConfig(mechanism="film", scope="same_cn2").needs_pilots is False
  assert ConditioningConfig(mechanism="film", scope="global").needs_pilots is False


def test_oracle_rejects_a_redundant_auxiliary_head() -> None:
  with pytest.raises(ValueError, match="trivially solved"):
    ConditioningConfig(mechanism="oracle_cn2", aux_cn2_weight=0.1)


@pytest.mark.parametrize(
  ("kwargs", "match"),
  [
    ({"mechanism": "flim"}, "unknown conditioning mechanism"),
    ({"encoder": "cnn_meen"}, "unknown reference encoder"),
    ({"scope": "same_relization"}, "unknown conditioning scope"),
    ({"k_max": 0}, "k_max"),
    ({"embed_dim": 0}, "embed_dim"),
    ({"aux_cn2_weight": -1.0}, "aux_cn2_weight"),
    ({"stages": ()}, "stages"),
  ],
)
def test_conditioning_validation(kwargs: dict, match: str) -> None:
  with pytest.raises(ValueError, match=match):
    ConditioningConfig(**kwargs)


def test_resolve_stages_supports_negative_indices_and_rejects_out_of_bounds() -> None:
  assert ConditioningConfig(stages=(-1,)).resolve_stages(4) == (3,)
  with pytest.raises(ValueError, match="stages"):
    ConditioningConfig(stages=(-5,)).resolve_stages(4)


def test_unknown_mechanism_error_lists_the_alternatives() -> None:
  with pytest.raises(ValueError) as excinfo:
    ConditioningConfig(mechanism="cross_attention")
  assert "adaln_zero" in str(excinfo.value)


# --------------------------------------------------------------------------- models


def test_model_config_is_abstract() -> None:
  with pytest.raises(TypeError):
    ModelConfig()  # type: ignore[abstract]


def test_toy_defaults() -> None:
  config = _ToyModelConfig()
  assert config.name == "toy"
  assert config.num_classes == 15
  assert config.head.kind == "softmax"
  assert config.requires_conditioning is False


def test_the_class_count_is_derived_from_the_alphabet() -> None:
  """The alphabet is the single source of truth; the counts follow from it.

  Deriving them rather than storing them alongside makes the three unable to disagree, rather
  than merely checked for disagreement.
  """
  from csc.alphabet import AlphabetSpec, single_mode_alphabet

  assert _ToyModelConfig().num_classes == 15
  assert _ToyModelConfig(alphabet=AlphabetSpec(modes=((0, 1), (1, 4), (0, -6)))).num_classes == 7
  assert _ToyModelConfig(alphabet=AlphabetSpec.of(single_mode_alphabet())).num_classes == 4

  for field in ("num_classes", "num_modes"):
    with pytest.raises(TypeError, match=field):
      _ToyModelConfig(**{field: 16})  # type: ignore[arg-type]


def test_a_degenerate_alphabet_is_rejected() -> None:
  from csc.alphabet import AlphabetSpec

  with pytest.raises(ValueError, match="num_modes"):
    AlphabetSpec(modes=()).build()


def test_dropout_validation() -> None:
  with pytest.raises(ValueError, match="dropout"):
    _ToyModelConfig(dropout=1.0)


def test_unsupported_mechanism_is_rejected_at_construction() -> None:
  """Pairing a convnet with a transformer-only mechanism must fail immediately."""
  with pytest.raises(ValueError, match="does not support conditioning mechanism 'adaln_zero'"):
    _ToyModelConfig(conditioning=ConditioningConfig(mechanism="adaln_zero"))


def test_supported_mechanisms_are_accepted() -> None:
  for mechanism in ("film", "oracle_cn2", "bn_adapt", "hypernet_lora"):
    config = _ToyModelConfig(conditioning=ConditioningConfig(mechanism=mechanism))
    assert config.conditioning.mechanism == mechanism


def test_mechanism_agnostic_defaults_are_always_supported() -> None:
  """Every backbone must accept the controls, or the ablation cannot be run uniformly."""
  assert {"none", "oracle_cn2", "bn_adapt", "hypernet_lora"} <= _ToyModelConfig().supports


def test_requires_conditioning_tracks_the_mechanism() -> None:
  assert _ToyModelConfig().requires_conditioning is False
  assert (
    _ToyModelConfig(conditioning=ConditioningConfig(mechanism="film")).requires_conditioning is True
  )
  assert (
    _ToyModelConfig(conditioning=ConditioningConfig(mechanism="oracle_cn2")).requires_conditioning
    is False
  )


def test_validate_for_input_accepts_a_reasonable_resolution() -> None:
  _ToyModelConfig().validate_for_input(100, 100)


def test_validate_for_input_rejects_a_degenerate_resolution() -> None:
  """The failure that motivated this: a 32x downsample on a 50px input leaves nothing."""
  with pytest.raises(ValueError, match="would leave a"):
    _ToyModelConfig().validate_for_input(50, 50)


def test_validate_for_input_rejects_nonpositive() -> None:
  with pytest.raises(ValueError, match="must be positive"):
    _ToyModelConfig().validate_for_input(0, 100)


def test_configs_are_frozen_hashable_and_replaceable() -> None:
  config = _ToyModelConfig()
  with pytest.raises(dataclasses.FrozenInstanceError):
    config.width = 16  # type: ignore[misc]
  assert hash(config) == hash(_ToyModelConfig())

  conditional = dataclasses.replace(config, conditioning=ConditioningConfig(mechanism="film"))
  assert conditional.requires_conditioning is True
  assert config.requires_conditioning is False, "replace must not mutate the original"


def test_conditioning_defaults_are_hashable() -> None:
  """Configs are used as dict keys for run deduplication, so tuples not lists."""
  assert isinstance(ConditioningConfig().encoder_channels, tuple)
  hash(ConditioningConfig())
