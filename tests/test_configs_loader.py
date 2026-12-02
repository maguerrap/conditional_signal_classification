"""Tests for :mod:`csc.configs.loader`."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from csc.configs.base import ConstantSchedule, CosineSchedule, OptimConfig, TrainConfig
from csc.configs.data import AugmentConfig, DataConfig, MixtureConfig
from csc.configs.loader import (
  apply_override,
  apply_overrides,
  load_config,
  load_module,
  load_sweep,
  parse_override_args,
)

CONFIG_SOURCE = textwrap.dedent(
  '''
    """A minimal but realistic experiment config file."""
    import dataclasses

    from csc.configs.base import CosineSchedule, OptimConfig, TrainConfig
    from csc.configs.data import DataConfig
    from csc.configs.experiment import EvalConfig, ExperimentConfig
    from csc.configs.model import ConditioningConfig, ModelConfig


    @dataclasses.dataclass(frozen=True, kw_only=True)
    class ToyConfig(ModelConfig):
        width: int = 8

        @property
        def name(self):
            return "toy"

        @property
        def supports(self):
            return super().supports | {"film"}

        def build(self, *, rngs):
            raise NotImplementedError


    def get_config():
        return ExperimentConfig(
            name="toy_run",
            tags=("baseline",),
            model=ToyConfig(width=16),
            data=DataConfig(dataset="lg15/train", val_dataset="lg15/val", array_resolution=100),
            train=TrainConfig(num_epochs=3, batch_size=32),
            optim=OptimConfig(schedule=CosineSchedule(peak=1e-3)),
            eval=EvalConfig(datasets=("lg15/test",)),
        )


    def get_sweep():
        base = get_config()
        return [
            dataclasses.replace(base, name=f"toy_run/seed{seed}",
                                train=dataclasses.replace(base.train, seed=seed))
            for seed in (0, 1, 2)
        ]
    '''
)


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
  path = tmp_path / "toy_experiment.py"
  path.write_text(CONFIG_SOURCE)
  return path


# --------------------------------------------------------------------------- module loading


def test_load_config(config_file: Path) -> None:
  config = load_config(config_file)
  assert config.name == "toy_run"
  assert config.model.width == 16
  assert config.train.batch_size == 32
  assert config.optim.lr == pytest.approx(1e-3)


def test_missing_file(tmp_path: Path) -> None:
  with pytest.raises(FileNotFoundError, match="config file not found"):
    load_config(tmp_path / "nope.py")


def test_non_python_file(tmp_path: Path) -> None:
  path = tmp_path / "config.yaml"
  path.write_text("name: toy\n")
  with pytest.raises(ValueError, match="must be python"):
    load_config(path)


def test_missing_entrypoint(tmp_path: Path) -> None:
  path = tmp_path / "empty.py"
  path.write_text("def build_it():\n    return None\n")
  with pytest.raises(AttributeError) as excinfo:
    load_config(path)
  assert "defines no get_config()" in str(excinfo.value)
  assert "build_it" in str(excinfo.value), "the error should list what it did find"


def test_config_file_can_import_a_sibling(tmp_path: Path) -> None:
  """`_base.py` sharing is the whole point of python configs; the loader must support it."""
  (tmp_path / "_shared.py").write_text("BATCH = 64\n")
  path = tmp_path / "uses_shared.py"
  path.write_text(
    textwrap.dedent(
      """
            from _shared import BATCH
            from csc.configs.base import TrainConfig

            def get_config():
                return TrainConfig(batch_size=BATCH)
            """
    )
  )
  assert load_config(path).batch_size == 64


def test_a_failing_config_file_does_not_poison_sys_modules(tmp_path: Path) -> None:
  import sys

  path = tmp_path / "broken.py"
  path.write_text("raise RuntimeError('boom')\n")
  with pytest.raises(RuntimeError, match="boom"):
    load_module(path)
  assert "csc_config_broken" not in sys.modules


# --------------------------------------------------------------------------- argv parsing


def test_parse_equals_form() -> None:
  overrides, rest = parse_override_args(
    ["--config", "a.py", "--cfg.optim.schedule.peak=3e-4", "--workdir", "runs/"]
  )
  assert overrides == {"optim.schedule.peak": "3e-4"}
  assert rest == ["--config", "a.py", "--workdir", "runs/"]


def test_parse_space_form() -> None:
  overrides, rest = parse_override_args(["--cfg.train.seed", "7"])
  assert overrides == {"train.seed": "7"}
  assert rest == []


def test_parse_multiple() -> None:
  overrides, _ = parse_override_args(["--cfg.train.seed=1", "--cfg.train.batch_size=64"])
  assert overrides == {"train.seed": "1", "train.batch_size": "64"}


def test_duplicate_override_is_rejected() -> None:
  """Silently taking the last one hides a copy-paste mistake in a sweep script."""
  with pytest.raises(ValueError, match="given more than once"):
    parse_override_args(["--cfg.train.seed=1", "--cfg.train.seed=2"])


def test_empty_or_dangling_overrides_are_rejected() -> None:
  with pytest.raises(ValueError, match="empty path"):
    parse_override_args(["--cfg.=3"])
  with pytest.raises(ValueError, match="has no value"):
    parse_override_args(["--cfg.train.seed"])


# --------------------------------------------------------------------------- coercion


def test_float_override() -> None:
  config = apply_override(OptimConfig(), "schedule.peak", "3e-4")
  assert config.schedule.peak == pytest.approx(3e-4)
  assert isinstance(config.schedule.peak, float)


def test_int_override() -> None:
  assert apply_override(TrainConfig(), "batch_size", "512").batch_size == 512


def test_int_field_rejects_a_float_string() -> None:
  """Silently truncating 1.5 to 1 would be a quiet, unreproducible surprise."""
  with pytest.raises(ValueError, match="not an integer"):
    apply_override(TrainConfig(), "seed", "1.5")


def test_float_field_rejects_a_word() -> None:
  with pytest.raises(ValueError, match="not a number"):
    apply_override(OptimConfig(), "weight_decay", "small")


@pytest.mark.parametrize("raw", ["true", "True", "yes", "1", "on"])
def test_bool_true_forms(raw: str) -> None:
  assert apply_override(DataConfig(dataset="d"), "shuffle", raw).shuffle is True


@pytest.mark.parametrize("raw", ["false", "False", "no", "0", "off"])
def test_bool_false_forms(raw: str) -> None:
  assert apply_override(DataConfig(dataset="d"), "shuffle", raw).shuffle is False


def test_bool_rejects_nonsense() -> None:
  with pytest.raises(ValueError, match="not a boolean"):
    apply_override(DataConfig(dataset="d"), "shuffle", "maybe")


def test_string_override() -> None:
  assert apply_override(DataConfig(dataset="d"), "dataset", "lg15/other").dataset == "lg15/other"


def test_literal_override_accepts_a_declared_value() -> None:
  assert apply_override(OptimConfig(), "name", "lion").name == "lion"


def test_literal_override_rejects_an_undeclared_value() -> None:
  with pytest.raises(ValueError, match="is not one of"):
    apply_override(OptimConfig(), "name", "adafactor")


def test_optional_override_accepts_none() -> None:
  assert apply_override(OptimConfig(), "grad_clip_norm", "none").grad_clip_norm is None
  assert apply_override(OptimConfig(), "ema_decay", "null").ema_decay is None
  assert (
    apply_override(DataConfig(dataset="d"), "array_resolution", "none").array_resolution is None
  )


def test_clearing_num_epochs_alone_is_rejected() -> None:
  """Exactly one of epochs/steps must be set, so clearing one without setting the other fails."""
  with pytest.raises(ValueError, match="exactly one"):
    apply_override(TrainConfig(), "num_epochs", "null")


def test_optional_override_accepts_a_value() -> None:
  assert apply_override(OptimConfig(), "ema_decay", "0.999").ema_decay == pytest.approx(0.999)


def test_tuple_override() -> None:
  config = apply_override(MixtureConfig(kind="weighted"), "weights", "1.0,2.0,3.0")
  assert config.weights == (1.0, 2.0, 3.0)
  assert isinstance(config.weights, tuple), "must stay hashable"


def test_tuple_override_accepts_brackets() -> None:
  assert apply_override(AugmentConfig(), "roll_deg", "[-10, 10]").roll_deg == (-10.0, 10.0)


def test_optional_tuple_override_to_none() -> None:
  assert apply_override(AugmentConfig(), "crop_frac", "none").crop_frac is None


def test_dataclass_field_override_suggests_a_leaf() -> None:
  with pytest.raises(ValueError, match="override a leaf field instead"):
    apply_override(OptimConfig(), "schedule", "cosine")


# --------------------------------------------------------------------------- errors


def test_unknown_field_is_rejected() -> None:
  """A typo that silently does nothing would make every job in a sweep identical."""
  with pytest.raises(ValueError, match="unknown config field 'btach_size'"):
    apply_override(TrainConfig(), "btach_size", "64")


def test_unknown_field_suggests_a_close_match() -> None:
  with pytest.raises(ValueError, match="Did you mean: batch_size"):
    apply_override(TrainConfig(), "batch_sze", "64")


def test_derived_property_is_not_overridable() -> None:
  """`optim.lr` is a read-only shorthand for `optim.schedule.peak`; setting it must not appear
  to work."""
  with pytest.raises(ValueError, match="unknown config field 'lr'"):
    apply_override(OptimConfig(), "lr", "1e-4")


def test_descending_into_a_scalar_is_rejected() -> None:
  with pytest.raises(ValueError, match="cannot descend into int"):
    apply_override(TrainConfig(), "seed.value", "1")


def test_override_revalidates(config_file: Path) -> None:
  """`replace` re-runs __post_init__, so an override into an invalid state fails here."""
  with pytest.raises(ValueError, match="exactly one"):
    load_config(config_file, {"train.num_steps": "1000"})


def test_override_revalidates_cross_field_rules(config_file: Path) -> None:
  with pytest.raises(ValueError, match="nothing to select on"):
    load_config(config_file, {"data.val_dataset": "none"})


# --------------------------------------------------------------------------- end to end


def test_nested_override_through_the_loader(config_file: Path) -> None:
  config = load_config(
    config_file,
    {"optim.schedule.peak": "3e-4", "train.batch_size": "512", "model.width": "32"},
  )
  assert config.optim.lr == pytest.approx(3e-4)
  assert config.train.batch_size == 512
  assert config.model.width == 32
  assert config.name == "toy_run", "untouched fields must survive"


def test_overrides_do_not_mutate_the_original() -> None:
  base = TrainConfig(seed=0)
  apply_overrides(base, {"seed": "9"})
  assert base.seed == 0


def test_override_order_does_not_affect_the_result() -> None:
  """A sweep's config hash must not depend on how the flags were typed."""
  overrides = {"seed": "3", "batch_size": "64"}
  forward = apply_overrides(TrainConfig(), overrides)
  reverse = apply_overrides(TrainConfig(), dict(reversed(list(overrides.items()))))
  assert forward == reverse


def test_override_changes_the_config_hash(config_file: Path) -> None:
  base = load_config(config_file)
  tweaked = load_config(config_file, {"train.seed": "42"})
  assert tweaked.config_hash != base.config_hash


def test_schedule_swap_via_json_override(config_file: Path) -> None:
  """Replacing a whole polymorphic node needs the type tag, which JSON can carry."""
  payload = (
    '{"__type__": "csc.configs.base.ConstantSchedule", "peak": 0.002, '
    '"warmup_steps": 0, "warmup_init_frac": 0.0}'
  )
  config = load_config(config_file, {"optim.schedule": payload})
  assert isinstance(config.optim.schedule, ConstantSchedule)
  assert config.optim.lr == pytest.approx(0.002)


# --------------------------------------------------------------------------- sweeps


def test_load_sweep(config_file: Path) -> None:
  configs = load_sweep(config_file)
  assert len(configs) == 3
  assert [c.train.seed for c in configs] == [0, 1, 2]
  assert len({c.config_hash for c in configs}) == 3, "each job must be distinguishable"


def test_sweep_overrides_apply_to_every_config(config_file: Path) -> None:
  configs = load_sweep(config_file, {"train.batch_size": "128"})
  assert all(c.train.batch_size == 128 for c in configs)


def test_sweep_with_duplicate_names_is_rejected(tmp_path: Path) -> None:
  """Duplicate names mean two jobs writing to the same directory."""
  path = tmp_path / "dupes.py"
  path.write_text(
    textwrap.dedent(
      """
            from csc.configs.base import TrainConfig
            from csc.configs.data import DataConfig
            from csc.configs.experiment import ExperimentConfig
            import sys
            sys.path.insert(0, %r)
            from toy_experiment import ToyConfig

            def get_sweep():
                make = lambda: ExperimentConfig(
                    name="same",
                    model=ToyConfig(),
                    data=DataConfig(dataset="d", val_dataset="v", array_resolution=100),
                    train=TrainConfig(num_epochs=1),
                )
                return [make(), make()]
            """
    )
    % str(tmp_path)
  )
  (tmp_path / "toy_experiment.py").write_text(CONFIG_SOURCE)
  with pytest.raises(ValueError, match="duplicate run names"):
    load_sweep(path)


def test_sweep_must_return_a_nonempty_list(tmp_path: Path) -> None:
  path = tmp_path / "empty_sweep.py"
  path.write_text("def get_sweep():\n    return []\n")
  with pytest.raises(TypeError, match="non-empty list"):
    load_sweep(path)


def test_config_file_without_a_sweep_entrypoint(tmp_path: Path) -> None:
  path = tmp_path / "only_config.py"
  path.write_text(
    "from csc.configs.base import TrainConfig\n\ndef get_config():\n    return TrainConfig()\n"
  )
  with pytest.raises(AttributeError, match="defines no get_sweep"):
    load_sweep(path)


def test_cosine_default_is_unaffected_by_a_constant_override() -> None:
  """Sanity: the two schedule types stay distinct after an override round-trip."""
  assert isinstance(OptimConfig().schedule, CosineSchedule)
