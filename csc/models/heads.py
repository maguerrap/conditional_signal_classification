"""Symbol/mode codec and the output head.

The classes are not arbitrary labels: they are the non-empty subsets of the ``M`` transmitted
modes, so the alphabet has ``2**M - 1`` symbols and a label is a bit pattern.  Everything here
follows from ``num_modes``; nothing hardcodes the alphabet size.

The bit table is shared with data generation, and its row order has to match, or every confusion
matrix ever produced is silently permuted.  :func:`class_bit_table` reproduces the generation loop
exactly and is checked against it in the tests.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from csc.alphabet import class_bit_table, class_labels, num_classes_for
from csc.configs.model import (
  HeadConfig,
)

__all__ = [
  "ClassificationHead",
  "MultiLabelHead",
  "build_head",
  "class_bit_table",
  "class_labels",
  "num_classes_for",
  "symbol_to_modes",
]


def symbol_to_modes(y: jax.Array, num_modes: int) -> jax.Array:
  """Map symbol indices ``(B,)`` to mode-presence bits ``(B, M)``."""
  table = jnp.asarray(class_bit_table(num_modes))
  return table[y]


class ClassificationHead(nnx.Module):
  """A single linear projection to symbol logits.

  Raw logits, not log-softmax: normalisation belongs in the loss, which is what keeps post-hoc
  temperature scaling possible.  Per-mode quantities are recovered from these by marginalising
  (see :func:`csc.eval.metrics.comms.mode_marginal_llr`) rather than predicted separately.
  """

  def __init__(self, in_features: int, num_classes: int, *, rngs: nnx.Rngs) -> None:
    self.symbol = nnx.Linear(in_features, num_classes, rngs=rngs)
    self.num_classes = num_classes

  def __call__(self, features: jax.Array) -> tuple[jax.Array, None]:
    # Returns a pair so that every head has one signature and no backbone branches on the task.
    return self.symbol(features), None


class MultiLabelHead(nnx.Module):
  """Per-mode presence logits, decoded into symbol logits.

  The forward pass returns *symbol* logits like every other head, so losses, metrics, the
  checkpoint selector and the results writer never branch on the task.  The per-mode logits are
  returned alongside for the binary cross-entropy that trains them.

  Decoding scores **only the valid code words**.  Under the independent-bit model the
  log-likelihood of a word is the sum of its bits' log-probabilities, so restricting the sum to
  the alphabet excludes the all-zero transmission by construction rather than by hoping the
  network never predicts it.
  """

  def __init__(self, in_features: int, num_modes: int, bit_table, *, rngs: nnx.Rngs) -> None:
    self.modes = nnx.Linear(in_features, num_modes, rngs=rngs)
    self.num_modes = num_modes
    self.bit_table = nnx.Variable(jnp.asarray(bit_table, dtype=jnp.float32))

  def __call__(self, features: jax.Array) -> tuple[jax.Array, jax.Array]:
    mode_logits = self.modes(features)
    table = self.bit_table[...]  # (C, M)
    log_present = jax.nn.log_sigmoid(mode_logits)[:, None, :]
    log_absent = jax.nn.log_sigmoid(-mode_logits)[:, None, :]
    symbol_logits = jnp.sum(table[None] * log_present + (1.0 - table[None]) * log_absent, axis=-1)
    return symbol_logits, mode_logits


def build_head(
  config: HeadConfig,
  in_features: int,
  num_classes: int,
  *,
  num_modes: int = 0,
  bit_table=None,
  rngs: nnx.Rngs,
):
  """Instantiate the head described by ``config``.

  ``num_modes`` and ``bit_table`` are needed only by the multilabel task, which has to know the
  code in order to decode a symbol from bits.
  """
  if config.task == "multilabel":
    if bit_table is None:
      raise ValueError(
        "the multilabel task predicts mode-presence bits, so it needs the alphabet's bit "
        "table -- which exists only for a binary alphabet"
      )
    return MultiLabelHead(in_features, num_modes, bit_table, rngs=rngs)
  return ClassificationHead(in_features, num_classes, rngs=rngs)
