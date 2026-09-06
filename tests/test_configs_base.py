"""Tests for :mod:`csc.configs.base` -- schedules, optimiser, training length."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from csc.configs.base import (
  ConstantSchedule,
  CosineSchedule,
  ExponentialSchedule,
  OptimConfig,
  ScheduleConfig,
  TrainConfig,
  WarmupConstantSchedule,
  build_optimizer,
)

ALL_SCHEDULES = [ConstantSchedule, CosineSchedule, ExponentialSchedule, WarmupConstantSchedule]


# --------------------------------------------------------------------------- import hygiene


def test_importing_configs_does_not_import_jax() -> None:
  """The sweep parent loads every config before forking; it must not initialise a backend.

  The offline analysis tooling has the same requirement from the other direction: it reads run
  configs on machines with no JAX installed.
  """
  result = subprocess.run(
    [
      sys.executable,
      "-c",
      textwrap.dedent(
        """
                import sys
                import csc.configs.base  # noqa: F401
                heavy = sorted(
                    m for m in sys.modules
                    if m.split(".")[0] in {"jax", "jaxlib", "optax", "flax"}
                )
                print(",".join(heavy))
                """
      ),
    ],
    capture_output=True,
    text=True,
    check=True,
  )
  assert result.stdout.strip() == "", "csc.configs.base must import lazily"


# --------------------------------------------------------------------------- schedules


def test_schedule_config_is_abstract() -> None:
  with pytest.raises(TypeError):
    ScheduleConfig()  # type: ignore[abstract]


@pytest.mark.parametrize("cls", ALL_SCHEDULES)
def test_schedule_defaults_are_valid(cls: type[ScheduleConfig]) -> None:
  schedule = cls().build(total_steps=1000)
  values = np.array([float(schedule(step)) for step in range(0, 1000, 100)])
  assert np.isfinite(values).all()
  assert (values > 0).all()


@pytest.mark.parametrize("cls", ALL_SCHEDULES)
def test_schedules_are_frozen(cls: type[ScheduleConfig]) -> None:
  config = cls()
  with pytest.raises(dataclasses.FrozenInstanceError):
    config.peak = 1.0  # type: ignore[misc]


def test_cosine_decays_from_peak_to_alpha() -> None:
  schedule = CosineSchedule(peak=1e-3, end_frac=0.1).build(total_steps=100)
  assert float(schedule(0)) == pytest.approx(1e-3)
  assert float(schedule(100)) == pytest.approx(1e-4, rel=1e-3)
  assert float(schedule(50)) < float(schedule(10))


def test_constant_holds_the_peak() -> None:
  schedule = ConstantSchedule(peak=3e-4).build(total_steps=100)
  assert all(float(schedule(s)) == pytest.approx(3e-4) for s in (0, 50, 99))


def test_warmup_rises_then_decays() -> None:
  schedule = CosineSchedule(peak=1e-3, warmup_steps=100).build(total_steps=1000)
  assert float(schedule(0)) == pytest.approx(0.0, abs=1e-12)
  assert float(schedule(50)) == pytest.approx(5e-4, rel=1e-3)
  assert float(schedule(100)) == pytest.approx(1e-3, rel=1e-3)
  assert float(schedule(900)) < float(schedule(100))


def test_warmup_init_frac_sets_the_starting_lr() -> None:
  schedule = ConstantSchedule(peak=1e-3, warmup_steps=10, warmup_init_frac=0.1).build(100)
  assert float(schedule(0)) == pytest.approx(1e-4)


def test_warmup_does_not_eat_the_decay_budget() -> None:
  """After warmup the cosine must still reach its end value at the final step.

  Passing ``total_steps`` (rather than ``total_steps - warmup_steps``) to the cosine is an easy
  off-by-warmup bug that leaves the LR high at the end of training.
  """
  schedule = CosineSchedule(peak=1e-3, warmup_steps=200, end_frac=0.0).build(total_steps=1000)
  assert float(schedule(1000)) == pytest.approx(0.0, abs=1e-9)


def test_exponential_staircase() -> None:
  schedule = ExponentialSchedule(peak=1.0, decay_rate=0.5, decay_every_steps=10).build(100)
  assert float(schedule(0)) == pytest.approx(1.0)
  assert float(schedule(9)) == pytest.approx(1.0), "staircase holds within a step block"
  assert float(schedule(10)) == pytest.approx(0.5)
  assert float(schedule(20)) == pytest.approx(0.25)


@pytest.mark.parametrize(
  ("kwargs", "match"),
  [
    ({"peak": 0.0}, "peak must be positive"),
    ({"peak": -1.0}, "peak must be positive"),
    ({"warmup_steps": -1}, "warmup_steps must be"),
    ({"warmup_init_frac": 1.0}, "warmup_init_frac"),
    ({"warmup_init_frac": -0.1}, "warmup_init_frac"),
  ],
)
def test_schedule_validation(kwargs: dict, match: str) -> None:
  with pytest.raises(ValueError, match=match):
    ConstantSchedule(**kwargs)


def test_cosine_end_frac_validation() -> None:
  with pytest.raises(ValueError, match="end_frac"):
    CosineSchedule(end_frac=1.5)


def test_build_rejects_warmup_longer_than_the_run() -> None:
  with pytest.raises(ValueError, match="never leave warmup"):
    CosineSchedule(warmup_steps=1000).build(total_steps=500)


def test_build_rejects_nonpositive_total_steps() -> None:
  with pytest.raises(ValueError, match="total_steps must be positive"):
    CosineSchedule().build(total_steps=0)


# --------------------------------------------------------------------------- optimiser


def test_optim_defaults() -> None:
  config = OptimConfig()
  assert config.name == "adamw"
  assert config.lr == pytest.approx(1e-3), "lr is shorthand for schedule.peak"


@pytest.mark.parametrize("name", ["adamw", "adam", "sgd", "lion"])
def test_every_optimizer_builds_and_steps(name: str) -> None:
  import jax
  import jax.numpy as jnp
  import optax

  config = OptimConfig(name=name)  # type: ignore[arg-type]
  tx = build_optimizer(config, total_steps=100)

  params = {"w": jnp.ones((3, 4)), "b": jnp.zeros((4,))}
  state = tx.init(params)
  grads = jax.tree.map(jnp.ones_like, params)
  updates, _ = tx.update(grads, state, params)
  new_params = optax.apply_updates(params, updates)

  assert jnp.isfinite(new_params["w"]).all()
  assert not jnp.allclose(new_params["w"], params["w"]), "the step must move the parameters"


def test_weight_decay_skips_1d_parameters() -> None:
  """Decaying norm scales and biases is damage, not regularisation.

  With a zero gradient and no clipping, plain SGD leaves everything untouched; the only thing
  that can move a parameter is the decoupled weight decay term.  So a parameter that moves is a
  parameter that was decayed.
  """
  import jax
  import jax.numpy as jnp

  config = OptimConfig(
    name="sgd",
    weight_decay=0.1,
    grad_clip_norm=None,
    schedule=ConstantSchedule(peak=1.0),
    momentum=0.0,
    nesterov=False,
  )
  tx = build_optimizer(config, total_steps=10)

  params = {"kernel": jnp.ones((3, 4)), "scale": jnp.ones((4,)), "bias": jnp.ones((4,))}
  state = tx.init(params)
  zero_grads = jax.tree.map(jnp.zeros_like, params)
  updates, _ = tx.update(zero_grads, state, params)

  assert not jnp.allclose(updates["kernel"], 0.0), "2-D kernels must be decayed"
  assert jnp.allclose(updates["scale"], 0.0), "1-D norm scales must NOT be decayed"
  assert jnp.allclose(updates["bias"], 0.0), "1-D biases must NOT be decayed"


def test_decay_mask_can_be_disabled() -> None:
  import jax
  import jax.numpy as jnp

  config = OptimConfig(
    name="sgd",
    weight_decay=0.1,
    grad_clip_norm=None,
    schedule=ConstantSchedule(peak=1.0),
    momentum=0.0,
    nesterov=False,
    decay_excludes_1d=False,
  )
  tx = build_optimizer(config, total_steps=10)
  params = {"bias": jnp.ones((4,))}
  updates, _ = tx.update(jax.tree.map(jnp.zeros_like, params), tx.init(params), params)
  assert not jnp.allclose(updates["bias"], 0.0)


def test_gradient_clipping_bounds_the_update() -> None:
  import jax.numpy as jnp

  config = OptimConfig(
    name="sgd",
    weight_decay=0.0,
    grad_clip_norm=1.0,
    schedule=ConstantSchedule(peak=1.0),
    momentum=0.0,
    nesterov=False,
  )
  tx = build_optimizer(config, total_steps=10)
  params = {"w": jnp.zeros((100,))}
  huge = {"w": jnp.full((100,), 1e6)}
  updates, _ = tx.update(huge, tx.init(params), params)
  assert float(jnp.linalg.norm(updates["w"])) == pytest.approx(1.0, rel=1e-4)


def test_accumulate_steps_delays_the_update() -> None:
  """With accumulation, only every k-th call may move the parameters."""
  import jax.numpy as jnp

  config = OptimConfig(
    name="sgd",
    weight_decay=0.0,
    grad_clip_norm=None,
    schedule=ConstantSchedule(peak=1.0),
    momentum=0.0,
    nesterov=False,
    accumulate_steps=2,
  )
  tx = build_optimizer(config, total_steps=10)
  params = {"w": jnp.zeros((4,))}
  state = tx.init(params)
  grads = {"w": jnp.ones((4,))}

  updates, state = tx.update(grads, state, params)
  assert jnp.allclose(updates["w"], 0.0), "first micro-batch must not update"
  updates, state = tx.update(grads, state, params)
  assert not jnp.allclose(updates["w"], 0.0), "second micro-batch completes the step"


def test_ema_is_added_when_requested() -> None:
  import jax.numpy as jnp

  tx = build_optimizer(OptimConfig(ema_decay=0.99), total_steps=10)
  state = tx.init({"w": jnp.ones((2, 2))})
  assert any("Ema" in type(s).__name__ for s in state), f"no EMA state in {state}"


@pytest.mark.parametrize(
  ("kwargs", "match"),
  [
    ({"weight_decay": -0.1}, "weight_decay"),
    ({"grad_clip_norm": 0.0}, "grad_clip_norm"),
    ({"accumulate_steps": 0}, "accumulate_steps"),
    ({"ema_decay": 1.0}, "ema_decay"),
    ({"ema_decay": 0.0}, "ema_decay"),
    ({"b1": 1.0}, "b1"),
    ({"b2": -0.1}, "b2"),
  ],
)
def test_optim_validation(kwargs: dict, match: str) -> None:
  with pytest.raises(ValueError, match=match):
    OptimConfig(**kwargs)


# --------------------------------------------------------------------------- training


def test_train_defaults() -> None:
  config = TrainConfig()
  assert config.num_epochs == 100
  assert config.num_steps is None
  assert config.effective_eval_batch_size == config.batch_size


def test_exactly_one_of_epochs_or_steps() -> None:
  with pytest.raises(ValueError, match="exactly one"):
    TrainConfig(num_epochs=10, num_steps=100)
  with pytest.raises(ValueError, match="exactly one"):
    TrainConfig(num_epochs=None, num_steps=None)


def test_total_steps_from_epochs() -> None:
  assert TrainConfig(num_epochs=10).total_steps(steps_per_epoch=37) == 370


def test_total_steps_from_steps_ignores_epoch_length() -> None:
  config = TrainConfig(num_epochs=None, num_steps=1234)
  assert config.total_steps(steps_per_epoch=37) == 1234
  assert config.total_steps(steps_per_epoch=1) == 1234


def test_total_steps_rejects_an_empty_epoch() -> None:
  with pytest.raises(ValueError, match="smaller than one batch"):
    TrainConfig(num_epochs=10).total_steps(steps_per_epoch=0)


def test_eval_batch_size_override() -> None:
  assert TrainConfig(batch_size=64, eval_batch_size=256).effective_eval_batch_size == 256


@pytest.mark.parametrize(
  ("mode", "candidate", "incumbent", "expected"),
  [
    ("max", 0.9, 0.8, True),
    ("max", 0.7, 0.8, False),
    ("min", 0.1, 0.2, True),
    ("min", 0.3, 0.2, False),
  ],
)
def test_is_better(mode: str, candidate: float, incumbent: float, expected: bool) -> None:
  config = TrainConfig(best_metric_mode=mode)  # type: ignore[arg-type]
  assert config.is_better(candidate, incumbent) is expected


@pytest.mark.parametrize(
  ("kwargs", "match"),
  [
    ({"num_epochs": 0}, "num_epochs"),
    ({"batch_size": 0}, "batch_size"),
    ({"log_every_steps": 0}, "log_every_steps"),
    ({"eval_every_steps": 0}, "eval_every_steps"),
    ({"keep_last_n_checkpoints": 0}, "keep_last_n_checkpoints"),
    ({"early_stopping_patience": 0}, "early_stopping_patience"),
    ({"data_wait_warn_fraction": 0.0}, "data_wait_warn_fraction"),
  ],
)
def test_train_validation(kwargs: dict, match: str) -> None:
  with pytest.raises(ValueError, match=match):
    TrainConfig(**kwargs)


def test_configs_are_hashable_and_comparable() -> None:
  """Frozen dataclasses are used as dict keys and compared for run deduplication."""
  a, b = TrainConfig(seed=1), TrainConfig(seed=1)
  assert a == b
  assert hash(a) == hash(b)
  assert a != TrainConfig(seed=2)
  assert len({a, b, TrainConfig(seed=2)}) == 2


def test_replace_produces_an_independent_config() -> None:
  """`dataclasses.replace` is how sweep files derive variants from a base config."""
  base = OptimConfig(schedule=CosineSchedule(peak=1e-3))
  derived = dataclasses.replace(base, schedule=CosineSchedule(peak=3e-4))
  assert base.lr == pytest.approx(1e-3)
  assert derived.lr == pytest.approx(3e-4)
