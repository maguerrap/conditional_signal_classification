"""Tests for the loss terms and the training step.

The two headline tests here are structural rather than numerical: **one forward pass per batch**
and **no host sync inside the loop**.  Both were violated by the legacy code, and both are the kind
of defect that costs throughput silently rather than failing.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from csc.configs.base import ConstantSchedule, OptimConfig, build_optimizer
from csc.configs.model import (
  ConditioningConfig,
  HeadConfig,
)
from csc.models.backbones.cnn import CNNConfig
from csc.models.heads import class_bit_table
from csc.models.protocol import Batch, ModelOutput
from csc.train.losses import compute_loss, cross_entropy, metrics_from_output
from csc.train.steps import TrainState, eval_step, train_step

BATCH, RES = 8, 64


def make_batch(*, conditional: bool = False, k: int = 3) -> Batch:
  labels = jnp.arange(BATCH) % 15
  table = jnp.asarray(class_bit_table(4))
  return Batch(
    x=jax.random.normal(jax.random.key(0), (BATCH, RES, RES, 1)),
    y=labels,
    y_modes=table[labels],
    log_cn2=jnp.linspace(-9.4, -7.1, BATCH),
    cond=(jax.random.normal(jax.random.key(1), (BATCH, k, RES, RES, 1)) if conditional else None),
    cond_mask=jnp.ones((BATCH, k), bool) if conditional else None,
  )


def make_state(config: CNNConfig) -> TrainState:
  model = config.build(rngs=nnx.Rngs(0))
  optimizer = nnx.Optimizer(
    model,
    build_optimizer(OptimConfig(schedule=ConstantSchedule(peak=1e-3)), 100),
    wrt=nnx.Param,
  )
  return TrainState(model, optimizer, head=config.head, conditioning=config.conditioning)


def small(**overrides) -> CNNConfig:
  base = dict(channels=(8, 16, 32, 64), mlp_hidden=(16,), dropout=0.1)
  return CNNConfig(**{**base, **overrides})


# --------------------------------------------------------------------------- loss terms


def test_cross_entropy_matches_a_hand_computation() -> None:
  logits = jnp.array([[0.0, jnp.log(3.0)]])
  # softmax = [0.25, 0.75]; the loss of the second class is -log(0.75).
  assert float(cross_entropy(logits, jnp.array([1]))) == pytest.approx(-np.log(0.75), rel=1e-5)


def test_label_smoothing_raises_the_floor() -> None:
  """A perfectly confident correct prediction can no longer reach zero loss."""
  logits = jnp.array([[20.0, -20.0, -20.0]])
  labels = jnp.array([0])
  assert float(cross_entropy(logits, labels)) == pytest.approx(0.0, abs=1e-6)
  assert float(cross_entropy(logits, labels, label_smoothing=0.1)) > 0.5


def test_the_loss_reports_its_terms_separately() -> None:
  """When a weighted run stalls, one scalar cannot say which term is responsible."""
  head = HeadConfig()
  model = small(head=head).build(rngs=nnx.Rngs(0))
  model.eval()
  batch = make_batch()
  loss, terms = compute_loss(model(batch.x), batch, head=head)
  assert set(terms) == {"loss", "loss/ce"}
  assert float(terms["loss"]) == pytest.approx(float(loss))


def test_label_smoothing_reaches_the_loss() -> None:
  """The head config carries it, but it is the loss that has to apply it."""
  batch = make_batch()
  model = small().build(rngs=nnx.Rngs(0))
  model.eval()
  output = model(batch.x)
  plain, _ = compute_loss(output, batch, head=HeadConfig())
  smoothed, _ = compute_loss(output, batch, head=HeadConfig(label_smoothing=0.2))
  assert float(smoothed) != pytest.approx(float(plain))


def test_auxiliary_cn2_term_is_added_when_configured() -> None:
  conditioning = ConditioningConfig(
    mechanism="film", scope="same_cn2", k_max=3, encoder="cnn_deepsets", aux_cn2_weight=0.1
  )
  config = small(conditioning=conditioning)
  model = config.build(rngs=nnx.Rngs(0))
  model.eval()
  batch = make_batch(conditional=True)
  output = model(batch.x, cond=batch.cond, cond_mask=batch.cond_mask)
  _, terms = compute_loss(output, batch, head=config.head, conditioning=conditioning)
  assert "loss/cn2" in terms
  assert float(terms["loss"]) == pytest.approx(
    float(terms["loss/ce"]) + 0.1 * float(terms["loss/cn2"]), rel=1e-4
  )


def test_missing_cn2_prediction_is_reported_not_ignored() -> None:
  conditioning = ConditioningConfig(mechanism="film", scope="same_cn2", aux_cn2_weight=0.1)
  output = ModelOutput(logits=jnp.zeros((BATCH, 15)))
  with pytest.raises(ValueError, match="produced no Cn2 prediction"):
    compute_loss(output, make_batch(), head=HeadConfig(), conditioning=conditioning)


# --------------------------------------------------------------------------- free metrics


def test_metrics_are_a_pure_function_of_the_output() -> None:
  """No model argument: that is what structurally guarantees the single forward pass."""
  import inspect

  assert list(inspect.signature(metrics_from_output).parameters) == ["output", "batch"]
  assert "model" not in inspect.signature(compute_loss).parameters


def test_perfect_predictions_score_perfectly() -> None:
  batch = make_batch()
  logits = jax.nn.one_hot(batch.y, 15) * 30.0
  metrics = metrics_from_output(ModelOutput(logits=logits), batch)
  assert float(metrics["accuracy"]) == pytest.approx(1.0)
  assert float(metrics["ser"]) == pytest.approx(0.0)
  assert float(metrics["ber"]) == pytest.approx(0.0)


def test_bit_error_rate_is_finer_grained_than_symbol_error_rate() -> None:
  """A symbol error that flips one of four modes costs 1.0 in SER but only 0.25 in BER.

  The two numbers are both reported because a communications reader wants both, and they say
  different things about how wrong a receiver is.
  """
  table = class_bit_table(4)
  # Class 14 is 1111; class 6 is 0111 -- adjacent, one bit apart.
  assert int(np.abs(table[14] - table[6]).sum()) == 1
  batch = Batch(
    x=jnp.zeros((1, 4, 4, 1)),
    y=jnp.array([14]),
    y_modes=jnp.asarray(table[[14]]),
    log_cn2=jnp.zeros((1,)),
  )
  logits = jax.nn.one_hot(jnp.array([6]), 15) * 30.0
  metrics = metrics_from_output(ModelOutput(logits=logits), batch)
  assert float(metrics["ser"]) == pytest.approx(1.0)
  assert float(metrics["ber"]) == pytest.approx(0.25)


def test_bit_error_rate_is_reported_for_a_softmax_head_too() -> None:
  """It is a headline communications metric; it must not depend on a modelling choice."""
  batch = make_batch()
  metrics = metrics_from_output(ModelOutput(logits=jnp.zeros((BATCH, 15))), batch)
  assert "ber" in metrics and np.isfinite(float(metrics["ber"]))


# --------------------------------------------------------------------------- the step


def test_train_step_advances_the_model_and_the_counter() -> None:
  config = small()
  state = make_state(config)
  before = [np.asarray(p) for p in jax.tree.leaves(nnx.state(state.model, nnx.Param))]
  train_step(state, make_batch(), config.head, config.conditioning)
  after = [np.asarray(p) for p in jax.tree.leaves(nnx.state(state.model, nnx.Param))]

  assert int(state.step[...]) == 1
  assert any(not np.array_equal(a, b) for a, b in zip(before, after, strict=True))


def test_train_step_returns_device_arrays_not_python_floats() -> None:
  """**Regression test for P2.**

  ``loss_value.item()`` on every step, as the legacy loop did, blocks Python until the device
  finishes and stops the next step being dispatched ahead.  Nothing in the step may sync.
  """
  config = small()
  terms = train_step(make_state(config), make_batch(), config.head, config.conditioning)
  for name, value in terms.items():
    assert isinstance(value, jax.Array), f"{name} was synced to the host"


def test_the_model_is_called_exactly_once_per_step() -> None:
  """**Regression test for P1.**

  The legacy ``evaluate_step`` computed the loss and then called the model *again* for the
  logits.  Here the gradient pass hands back the output it already computed.
  """
  from csc.train.steps import _loss_fn

  config = small()
  model = config.build(rngs=nnx.Rngs(0))
  model.eval()
  calls = 0
  original = type(model).__call__

  def counting(self, *args, **kwargs):
    nonlocal calls
    calls += 1
    return original(self, *args, **kwargs)

  type(model).__call__ = counting
  try:
    _loss_fn(model, make_batch(), config.head, config.conditioning, True)
  finally:
    type(model).__call__ = original
  assert calls == 1


def test_metrics_accumulate_across_steps() -> None:
  config = small()
  state = make_state(config)
  batch = make_batch()
  for _ in range(3):
    train_step(state, batch, config.head, config.conditioning)
  computed = state.metrics.compute()
  assert set(computed) >= {"loss", "accuracy", "ser", "ber"}
  assert np.isfinite(float(computed["loss"]))
  state.metrics.reset()
  assert float(state.metrics.compute()["accuracy"]) == 0.0 or np.isnan(
    float(state.metrics.compute()["accuracy"])
  )


def test_eval_step_does_not_change_the_model() -> None:
  config = small()
  state = make_state(config)
  state.model.eval()
  before = [np.asarray(p) for p in jax.tree.leaves(nnx.state(state.model, nnx.Param))]
  eval_step(state, make_batch(), config.head, config.conditioning)
  after = [np.asarray(p) for p in jax.tree.leaves(nnx.state(state.model, nnx.Param))]
  for a, b in zip(before, after, strict=True):
    np.testing.assert_array_equal(a, b)


def test_step_is_deterministic_given_a_seed() -> None:
  config = small()
  batch = make_batch()

  def run() -> list[np.ndarray]:
    state = make_state(config)
    for _ in range(3):
      train_step(state, batch, config.head, config.conditioning)
    return [np.asarray(p) for p in jax.tree.leaves(nnx.state(state.model, nnx.Param))]

  for a, b in zip(run(), run(), strict=True):
    np.testing.assert_array_equal(a, b)


# --------------------------------------------------------------------------- finite gradients


@pytest.mark.parametrize("k_valid", [1, 2, 3])
def test_gradients_stay_finite_for_every_reference_count(k_valid: int) -> None:
  """**Regression test for the NaN that only an end-to-end run surfaced.**

  ``masked_moments`` takes a square root of the variance across the reference set.  With a single
  valid reference that variance is *exactly* zero, and the derivative of ``sqrt`` at zero is
  infinite -- so the forward pass looked perfectly healthy while the first gradient step wrote
  NaN into every parameter.  ``k_train="uniform"`` draws K=1 routinely, so this was the common
  case rather than an edge case.
  """
  conditioning = ConditioningConfig(
    mechanism="film", scope="same_cn2", k_max=3, encoder="cnn_deepsets"
  )
  config = small(conditioning=conditioning)
  state = make_state(config)

  batch = make_batch(conditional=True, k=3)
  mask = jnp.broadcast_to(jnp.arange(3)[None, :] < k_valid, (BATCH, 3))
  batch = Batch(
    x=batch.x,
    y=batch.y,
    y_modes=batch.y_modes,
    log_cn2=batch.log_cn2,
    cond=batch.cond,
    cond_mask=mask,
  )

  for _ in range(2):
    train_step(state, batch, config.head, config.conditioning)

  for param in jax.tree.leaves(nnx.state(state.model, nnx.Param)):
    assert jnp.isfinite(param).all(), f"NaN reached the parameters at K={k_valid}"
  assert np.isfinite(float(state.metrics.compute()["loss"]))


# --------------------------------------------------------------------------- collation


def test_grain_collates_straight_into_a_batch() -> None:
  """The pipeline hands the trainer the model's own input container, already stacked.

  Giving grain the batch function is what removes the per-step unpacking that would otherwise sit
  on the critical path between the iterator and the step.
  """
  from csc.data.transforms import StackIntoBatch

  examples = [
    {
      "x": np.zeros((8, 8, 1), np.float32),
      "y": np.int32(i),
      "y_modes": np.zeros((4,), np.int32),
      "log_cn2": np.float32(-8.5),
      "shard_id": np.int32(0),
      "realization_id": np.int32(i),
    }
    for i in range(2)
  ]
  batch = StackIntoBatch()(examples)
  assert isinstance(batch, Batch)
  assert batch.batch_size == 2
  assert batch.x.shape == (2, 8, 8, 1)
  assert batch.has_conditioning is False
  assert batch.shard_id is not None


def test_collation_carries_conditioning_when_present() -> None:
  from csc.data.transforms import StackIntoBatch

  examples = [
    {
      "x": np.zeros((8, 8, 1), np.float32),
      "y": np.int32(0),
      "y_modes": np.zeros((4,), np.int32),
      "log_cn2": np.float32(-8.5),
      "shard_id": np.int32(0),
      "realization_id": np.int32(0),
      "cond": np.zeros((3, 8, 8, 1), np.float32),
      "cond_mask": np.ones((3,), bool),
      "cond_realization_ids": np.zeros((3,), np.int64),
    }
    for _ in range(2)
  ]
  batch = StackIntoBatch()(examples)
  assert batch.has_conditioning is True
  assert batch.k_max == 3
