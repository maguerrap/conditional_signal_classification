"""Multi-layer perceptrons and pooling helpers used across backbones and heads."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from flax import nnx

__all__ = ["MLP", "masked_mean", "masked_moments"]


class MLP(nnx.Module):
  """A stack of linear layers with an activation between them, and dropout at the end.

  ``activate_output`` controls whether the final projection is followed by an activation.  It
  matters when an MLP is used as a *trunk* whose output feeds a separate classifier head, which
  is how the CNN head is arranged: ``160 -> 80 -> 40`` with a ReLU and dropout after the last
  layer, then a bare ``40 -> 15`` projection in the head itself.

  Dropout randomness comes from an ``nnx`` RNG stream that advances with the step, which is what
  stops the mask being frozen for an entire run.
  """

  def __init__(
    self,
    in_features: int,
    hidden: Sequence[int],
    out_features: int,
    *,
    dropout: float = 0.0,
    activate_output: bool = False,
    activation: Callable[[jax.Array], jax.Array] = jax.nn.relu,
    rngs: nnx.Rngs,
  ) -> None:
    widths = [in_features, *hidden]
    # nnx requires module containers to be declared as data, not inferred from a bare list.
    self.layers = nnx.List(
      [nnx.Linear(widths[i], widths[i + 1], rngs=rngs) for i in range(len(widths) - 1)]
    )
    self.out = nnx.Linear(widths[-1], out_features, rngs=rngs)
    self.dropout = nnx.Dropout(dropout, rngs=rngs) if dropout > 0 else None
    self.activation = activation
    self.activate_output = activate_output

  def __call__(self, x: jax.Array, *, train: bool = False) -> jax.Array:
    for layer in self.layers:
      x = self.activation(layer(x))
    x = self.out(x)
    if self.activate_output:
      x = self.activation(x)
    if self.dropout is not None:
      x = self.dropout(x, deterministic=not train)
    return x


def masked_mean(x: jax.Array, mask: jax.Array | None, axis: int) -> jax.Array:
  """Mean over ``axis``, counting only entries where ``mask`` is true.

  Padded reference slots must be excluded rather than zeroed: a zeroed image is a perfectly
  valid input, so an encoder would happily embed it and drag the pooled code toward whatever
  "black frame" means.  ``mask`` is broadcast against ``x`` from the left of ``axis``.
  """
  if mask is None:
    return jnp.mean(x, axis=axis)

  weights = mask.astype(x.dtype)
  # Broadcast the (B, K) mask against an (B, K, ...) array.
  shape = list(weights.shape) + [1] * (x.ndim - weights.ndim)
  weights = weights.reshape(shape)
  total = jnp.sum(x * weights, axis=axis)
  count = jnp.sum(weights, axis=axis)
  # A row with no valid references would divide by zero; clamping to 1 yields a zero mean, which
  # is the neutral code, and the caller is responsible for never producing such a row.
  return total / jnp.maximum(count, 1.0)


def masked_moments(
  x: jax.Array, mask: jax.Array | None, axis: int, *, eps: float = 1e-6
) -> jax.Array:
  """Concatenate the masked mean, max and standard deviation along the last axis.

  A plain mean over the reference set discards how much the references *disagree*, which is
  precisely the signal that distinguishes a strongly scattering channel from a weak one.  This is
  the DeepSets-style pooling that ``cnn_deepsets`` uses.

  ``eps`` is inside the square root, and it is load-bearing rather than defensive.  With a single
  valid reference the variance is *exactly* zero, and the derivative of ``sqrt`` at zero is
  infinite -- so the forward pass looks perfectly healthy while the very first gradient step
  writes NaN into every parameter.  Since ``k_train="uniform"`` draws K=1 routinely, that is the
  common case, not an edge case.
  """
  mean = masked_mean(x, mask, axis)
  variance = masked_mean(jnp.square(x), mask, axis) - jnp.square(mean)
  std = jnp.sqrt(jnp.maximum(variance, 0.0) + eps)

  if mask is None:
    maximum = jnp.max(x, axis=axis)
  else:
    shape = list(mask.shape) + [1] * (x.ndim - mask.ndim)
    big_negative = jnp.finfo(x.dtype).min
    maximum = jnp.max(jnp.where(mask.reshape(shape), x, big_negative), axis=axis)
    has_valid = jnp.any(mask.reshape(shape), axis=axis)
    maximum = jnp.where(has_valid, maximum, 0.0)

  return jnp.concatenate([mean, maximum, std], axis=-1)
