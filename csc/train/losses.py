"""Loss terms, and the metrics that come free with them.

Everything here is a pure function of a :class:`~csc.models.protocol.ModelOutput` and a
:class:`~csc.models.protocol.Batch` -- never of a model.  That is what makes the single-forward-pass
rule enforceable: the training step runs the model once, and both the loss and the metrics are
computed from that one output.

Keeping them free of the model is what makes train-time accuracy affordable: it is derived from
the output the gradient already produced, so it costs no additional forward pass.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import optax

from csc.configs.model import (
  ConditioningConfig,
  HeadConfig,
)
from csc.models.protocol import Batch, ModelOutput

__all__ = ["compute_loss", "cross_entropy", "metrics_from_output", "multilabel_bce"]


def cross_entropy(
  logits: jax.Array, labels: jax.Array, *, label_smoothing: float = 0.0
) -> jax.Array:
  """Mean softmax cross-entropy over a batch.

  ``logits`` are raw, not log-softmax: normalisation belongs here rather than in the model, which
  is what keeps post-hoc temperature scaling possible and makes label smoothing mean what it says.
  """
  if label_smoothing > 0:
    num_classes = logits.shape[-1]
    targets = optax.smooth_labels(jax.nn.one_hot(labels, num_classes), alpha=label_smoothing)
    return optax.softmax_cross_entropy(logits, targets).mean()
  return optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()


def multilabel_bce(
  mode_logits: jax.Array,
  mode_targets: jax.Array,
  *,
  pos_weight: float = 1.0,
  label_smoothing: float = 0.0,
) -> jax.Array:
  """Mean binary cross-entropy over the mode-presence bits.

  Summed over modes and averaged over the batch, so the scale is "nats per symbol" and is
  directly comparable with the cross-entropy of the classification task -- which is what makes
  the two training curves readable on the same axes.
  """
  targets = mode_targets.astype(mode_logits.dtype)
  if label_smoothing > 0:
    targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing

  per_bit = optax.sigmoid_binary_cross_entropy(mode_logits, targets)
  if pos_weight != 1.0:
    per_bit = jnp.where(targets > 0.5, per_bit * pos_weight, per_bit)
  return per_bit.sum(axis=-1).mean()


def _cn2_regression(predicted: jax.Array, target: jax.Array) -> jax.Array:
  """Mean squared error on normalized ``log10(Cn2)``.

  On the log scale by construction. The target is normalized around the grid center
  (-8.0) with scale 1.5 so the head (initialized near 0) starts with loss ~0.25 rather
  than (8.0)^2 = 64.0, preventing the auxiliary loss from overwhelming cross-entropy.
  """
  norm_target = (target + 8.0) / 1.5
  return jnp.mean(jnp.square(predicted - norm_target))


def compute_loss(
  output: ModelOutput,
  batch: Batch,
  *,
  head: HeadConfig,
  conditioning: ConditioningConfig | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """The total loss, plus its individual terms for logging.

  Returning the terms separately matters in practice: when an auxiliary-weighted run stalls, the
  first question is which term is responsible, and a single scalar cannot answer it.

  Which loss is used follows from ``head.task``, and the two are optimal for different reported
  metrics -- 0/1 loss for symbol error rate, Hamming loss for bit error rate.  See
  :class:`~csc.configs.model.HeadConfig` for why that makes them two problems rather than two
  candidate solutions to one.
  """
  terms: dict[str, jax.Array] = {}

  if head.task == "multilabel":
    if output.mode_logits is None:
      raise ValueError(
        "the multilabel task trains on per-mode logits, but the model produced none; the "
        "head and the loss are built from the same config, so this means the two disagree"
      )
    loss = multilabel_bce(
      output.mode_logits,
      batch.y_modes,
      pos_weight=head.pos_weight,
      label_smoothing=head.label_smoothing,
    )
    terms["loss/bce"] = loss
  else:
    loss = cross_entropy(output.logits, batch.y, label_smoothing=head.label_smoothing)
    terms["loss/ce"] = loss

  if conditioning is not None and conditioning.aux_cn2_weight > 0:
    if output.cn2_pred is None:
      raise ValueError(
        "aux_cn2_weight is set but the model produced no Cn2 prediction; the auxiliary "
        "head is built from the same config, so this means the two disagree"
      )
    cn2 = _cn2_regression(output.cn2_pred, batch.log_cn2)
    terms["loss/cn2"] = cn2
    loss = loss + conditioning.aux_cn2_weight * cn2

  terms["loss"] = loss
  return loss, terms


def metrics_from_output(output: ModelOutput, batch: Batch) -> dict[str, jax.Array]:
  """Metrics computed from the forward pass the gradient already needed.

  Zero extra FLOPs: the logits are in hand.  This is why the rebuilt trainer can log a train
  accuracy curve at no additional cost.

  Per-mode bit error rate is computed for *every* run, whichever head is configured, by decoding
  the predicted symbol back to its mode bits -- it is a headline communications metric and it
  should not depend on a modelling choice.
  """
  from csc.alphabet import class_bit_table

  predictions = jnp.argmax(output.logits, axis=-1)
  correct = predictions == batch.y

  table = jnp.asarray(class_bit_table(batch.y_modes.shape[-1]))
  predicted_bits = table[predictions]
  bit_correct = predicted_bits == batch.y_modes

  metrics: dict[str, jax.Array] = {
    "accuracy": correct.mean(),
    # Symbol error rate and bit error rate are the two numbers a communications reader looks
    # for, and they differ: a symbol error that flips one of four modes costs 0.25 in BER.
    "ser": 1.0 - correct.mean(),
    "ber": 1.0 - bit_correct.mean(),
  }

  if output.cn2_pred is not None:
    metrics["cn2_mae"] = jnp.abs(output.cn2_pred - batch.log_cn2).mean()

  return metrics
