"""Tests for the two kinds of checkpoint.

Step checkpoints hold the whole training state and exist so ``--resume`` reproduces a run.  Named
checkpoints -- ``best`` and ``final`` -- hold the model alone and exist for evaluation and export.
Conflating them is not a hypothetical: an earlier version stored the full state under ``best/`` and
``csc-eval`` then failed on a shape mismatch, because it restores into a bare model that has no
optimizer subtree to fill.
"""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from csc.train.checkpoint import CheckpointManager, CheckpointPolicy
from csc.train.steps import TrainState


class TinyModel(nnx.Module):
  def __init__(self, rngs: nnx.Rngs) -> None:
    self.linear = nnx.Linear(4, 3, rngs=rngs)

  def __call__(self, x):
    return self.linear(x)


def make_state(seed: int = 0) -> TrainState:
  model = TinyModel(nnx.Rngs(seed))
  return TrainState(
    model=model,
    optimizer=nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param),
    head=None,
    conditioning=None,
  )


def scramble(module: nnx.Module) -> None:
  """Overwrite every parameter, so a restore that silently does nothing cannot pass."""
  for _path, value in nnx.to_flat_state(nnx.state(module, nnx.Param)):
    value[...] = jnp.full_like(value[...], 7.0)


def params_of(module: nnx.Module) -> list[np.ndarray]:
  return [np.asarray(v[...]) for _, v in nnx.to_flat_state(nnx.state(module, nnx.Param))]


def test_a_step_checkpoint_round_trips_the_whole_training_state(tmp_path: Path) -> None:
  manager = CheckpointManager(tmp_path / "checkpoints")
  state = make_state()
  before = params_of(state.model)
  manager.save(10, state, metrics={"train/loss": 1.0})

  scramble(state.model)
  extra = manager.restore(state, 10)

  assert extra["step"] == 10
  for expected, actual in zip(before, params_of(state.model), strict=True):
    np.testing.assert_allclose(expected, actual)
  manager.close()


def test_a_named_checkpoint_restores_into_a_bare_model(tmp_path: Path) -> None:
  """**The property csc-eval depends on.**

  Evaluation builds the model from the run's config and has no optimizer; a named checkpoint that
  stored one would fail to restore into it.
  """
  manager = CheckpointManager(tmp_path / "checkpoints")
  state = make_state()
  expected = params_of(state.model)
  manager.save_final(20, state, metrics={"train/loss": 0.5})
  manager.close()

  fresh = TinyModel(nnx.Rngs(1))
  record = CheckpointManager(tmp_path / "checkpoints").restore_named(fresh, "final")

  assert record["step"] == 20
  for want, got in zip(expected, params_of(fresh), strict=True):
    np.testing.assert_allclose(want, got)


def test_best_tracks_the_metric_and_not_the_step(tmp_path: Path) -> None:
  manager = CheckpointManager(
    tmp_path / "checkpoints",
    policy=CheckpointPolicy(best_metric="val/accuracy", best_mode="max"),
  )
  state = make_state()
  assert manager.maybe_save_best(1, state, {"val/accuracy": 0.4})
  good = params_of(state.model)

  scramble(state.model)
  assert not manager.maybe_save_best(2, state, {"val/accuracy": 0.3})
  manager.close()

  fresh = TinyModel(nnx.Rngs(1))
  record = CheckpointManager(tmp_path / "checkpoints").restore_named(fresh, "best")
  assert record["step"] == 1
  for want, got in zip(good, params_of(fresh), strict=True):
    np.testing.assert_allclose(want, got)


def test_the_best_value_survives_a_restart(tmp_path: Path) -> None:
  """Otherwise a resumed run overwrites a genuinely better checkpoint with its first evaluation."""
  policy = CheckpointPolicy(best_metric="val/accuracy", best_mode="max")
  first = CheckpointManager(tmp_path / "checkpoints", policy=policy)
  first.maybe_save_best(1, make_state(), {"val/accuracy": 0.8})
  first.close()

  second = CheckpointManager(tmp_path / "checkpoints", policy=policy)
  assert second.best_value == pytest.approx(0.8)
  assert not second.maybe_save_best(2, make_state(), {"val/accuracy": 0.5})
  second.close()


def test_a_missing_named_checkpoint_says_what_is_there(tmp_path: Path) -> None:
  manager = CheckpointManager(tmp_path / "checkpoints")
  manager.save_final(1, make_state())
  with pytest.raises(FileNotFoundError, match=r"found.*final"):
    manager.restore_named(TinyModel(nnx.Rngs(0)), "best")
  manager.close()


def test_the_rolling_window_keeps_the_last_few_steps(tmp_path: Path) -> None:
  manager = CheckpointManager(tmp_path / "checkpoints", policy=CheckpointPolicy(keep_last=2))
  state = make_state()
  for step in (1, 2, 3):
    manager.save(step, state)
  assert manager.latest_step() == 3
  manager.close()

  kept = sorted(
    int(p.name) for p in (tmp_path / "checkpoints" / "steps").iterdir() if p.name.isdigit()
  )
  assert kept == [2, 3]
