"""The training and evaluation steps, and the state they carry.

**One forward pass per batch.**  ``nnx.value_and_grad(..., has_aux=True)`` returns the model output
alongside the loss, so the logits the gradient already computed are reused for the metrics instead
of being thrown away.  Train accuracy, symbol and bit error rate and the auxiliary Cn2 error
therefore cost *zero* extra FLOPs.

**No host syncs inside the loop.**  Metrics accumulate on device and are read once per logging
interval.  A per-step ``loss_value.item()`` would block Python until the device finishes and stop
the next step from being dispatched ahead of it.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx

from csc.configs.model import ConditioningConfig, HeadConfig
from csc.models.protocol import Batch, ModelOutput
from csc.train.losses import compute_loss, metrics_from_output

__all__ = [
  "TrainState",
  "eval_step",
  "make_fast_eval_step",
  "make_fast_train_step",
  "make_metrics",
  "train_step",
]


def make_metrics(*, conditional: bool = False) -> nnx.MultiMetric:
  """The streaming metrics a run accumulates between logging intervals."""
  names = ["loss", "accuracy", "ser", "ber"]
  if conditional:
    names.append("cn2_mae")
  return nnx.MultiMetric(**{name: nnx.metrics.Average(name) for name in names})


class TrainState(nnx.Module):
  """Model, optimizer and metrics, held together so one object crosses the jit boundary.

  ``step`` lives here rather than in the Python loop because it is what the checkpoint restores:
  a resumed run has to continue the learning-rate schedule from where it stopped, not from zero.
  """

  def __init__(
    self,
    model: Any,
    optimizer: Any,
    *,
    head: HeadConfig,
    conditioning: ConditioningConfig | None = None,
  ) -> None:
    self.model = model
    self.optimizer = optimizer
    self.metrics = make_metrics(conditional=bool(conditioning and conditioning.aux_cn2_weight > 0))
    self.head = head
    self.conditioning = conditioning
    self.step = nnx.Variable(jnp.asarray(0, dtype=jnp.int32))


def _forward(model, batch: Batch, *, train: bool) -> ModelOutput:
  """The single call.  Every quantity a step reports is derived from this output."""
  return model(
    batch.x,
    cond=batch.cond,
    cond_chars=batch.cond_chars,
    cond_mask=batch.cond_mask,
    cond_scalar=batch.log_cn2,
    # Present only when the collate step found a shared reference pool.  Passing them lets the
    # encoder run once per distinct reference instead of once per slot; the result is identical
    # either way, which `tests/test_shared_pool.py` asserts rather than assumes.
    cond_pool=batch.cond_pool,
    cond_index=batch.cond_index,
    train=train,
  )


def _loss_fn(model, batch: Batch, head, conditioning, train: bool):
  # Every argument is positional: `nnx.value_and_grad` resolves its differentiated argument by
  # position and cannot see keyword-only parameters.
  output = _forward(model, batch, train=train)
  loss, terms = compute_loss(output, batch, head=head, conditioning=conditioning)
  return loss, (output, terms)


@nnx.jit(static_argnames=("head", "conditioning"))
def train_step(state: TrainState, batch: Batch, head, conditioning) -> dict[str, jax.Array]:
  """One optimiser step.  Returns the loss terms for logging; metrics stay on device.

  ``head`` and ``conditioning`` are passed as static arguments rather than read off ``state``
  because they are frozen dataclasses that drive Python-level branching in the loss -- baking
  them into the trace is what keeps the step to a single compilation.
  """
  grad_fn = nnx.value_and_grad(_loss_fn, has_aux=True)
  (loss, (output, terms)), grads = grad_fn(state.model, batch, head, conditioning, True)

  state.optimizer.update(state.model, grads)
  state.step[...] = state.step[...] + 1

  # Free: the logits are already in hand from the gradient pass.
  state.metrics.update(loss=loss, **metrics_from_output(output, batch))
  return terms


@nnx.jit(static_argnames=("head", "conditioning"))
def eval_step(state: TrainState, batch: Batch, head, conditioning) -> ModelOutput:
  """One evaluation batch.  Also a single forward pass -- the whole point of P1."""
  output = _forward(state.model, batch, train=False)
  loss, _ = compute_loss(output, batch, head=head, conditioning=conditioning)
  state.metrics.update(loss=loss, **metrics_from_output(output, batch))
  return output


@nnx.jit
def predict_step(model, batch: Batch) -> ModelOutput:
  """Inference only, for the evaluator: logits once, every metric computed from them offline."""
  return _forward(model, batch, train=False)


def make_fast_train_step(state: TrainState, head, conditioning):
  """Compile a flat-leaf jax.jit training step that avoids per-step nnx graph traversal."""
  graphdef, pure_state = nnx.split(state)
  leaves, treedef = jax.tree_util.tree_flatten(pure_state)

  @jax.jit
  def _step(flat_leaves: list[jax.Array], batch: Batch) -> list[jax.Array]:
    ps = jax.tree_util.tree_unflatten(treedef, flat_leaves)
    st = nnx.merge(graphdef, ps)
    grad_fn = nnx.value_and_grad(_loss_fn, has_aux=True)
    (loss, (output, _)), grads = grad_fn(st.model, batch, head, conditioning, True)
    st.optimizer.update(st.model, grads)
    st.step[...] = st.step[...] + 1
    st.metrics.update(loss=loss, **metrics_from_output(output, batch))
    _, new_ps = nnx.split(st)
    return jax.tree_util.tree_leaves(new_ps)

  def sync_to_state(flat_leaves: list[jax.Array]) -> None:
    nnx.update(state, jax.tree_util.tree_unflatten(treedef, flat_leaves))

  def pull_from_state() -> list[jax.Array]:
    _, ps = nnx.split(state)
    return jax.tree_util.tree_leaves(ps)

  return _step, leaves, sync_to_state, pull_from_state


def make_fast_eval_step(state: TrainState, head, conditioning):
  """Compile a flat-leaf jax.jit evaluation step that avoids per-step nnx graph traversal."""
  graphdef, pure_state = nnx.split(state)
  leaves, treedef = jax.tree_util.tree_flatten(pure_state)

  @jax.jit
  def _step(flat_leaves: list[jax.Array], batch: Batch) -> list[jax.Array]:
    ps = jax.tree_util.tree_unflatten(treedef, flat_leaves)
    st = nnx.merge(graphdef, ps)
    output = _forward(st.model, batch, train=False)
    loss, _ = compute_loss(output, batch, head=head, conditioning=conditioning)
    st.metrics.update(loss=loss, **metrics_from_output(output, batch))
    _, new_ps = nnx.split(st)
    return jax.tree_util.tree_leaves(new_ps)

  def sync_to_state(flat_leaves: list[jax.Array]) -> None:
    nnx.update(state, jax.tree_util.tree_unflatten(treedef, flat_leaves))

  def pull_from_state() -> list[jax.Array]:
    _, ps = nnx.split(state)
    return jax.tree_util.tree_leaves(ps)

  return _step, leaves, sync_to_state, pull_from_state

