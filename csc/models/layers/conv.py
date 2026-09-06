"""Convolutional building blocks, NHWC.

The legacy models were written per-sample in NCHW and wrapped in ``jax.vmap`` at every call site.
These are batch-first and channels-last, which is the layout cuDNN prefers on A100 and what flax
convolutions expect natively -- so the transposes and the three ``vmap`` wrappers both disappear.

GroupNorm is used throughout rather than BatchNorm.  It is independent of batch size, which means
a model evaluated at batch 1 (the deployment-relevant latency measurement) behaves identically to
one trained at batch 256, and there is no running-statistics state to checkpoint or to get subtly
wrong when a sweep changes the batch size.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from flax import nnx

__all__ = [
  "ConvBlock",
  "DepthwiseSeparable",
  "channel_shuffle",
  "global_average_pool",
  "make_norm",
  "max_pool",
]


def make_norm(features: int, groups: int, *, rngs: nnx.Rngs) -> nnx.GroupNorm:
  """A GroupNorm whose group count is clamped to something valid for ``features``.

  ``num_groups`` must divide ``num_features``.  Silently constructing an invalid pair is how a
  width change turns into an obscure shape error three layers later, so the clamp happens here
  and is explicit: the largest divisor of ``features`` that does not exceed ``groups``.
  """
  if features < 1:
    raise ValueError(f"features must be positive, got {features}")
  if groups < 1:
    raise ValueError(f"groups must be positive, got {groups}")
  resolved = min(groups, features)
  while features % resolved != 0:
    resolved -= 1
  return nnx.GroupNorm(num_features=features, num_groups=resolved, rngs=rngs)


def max_pool(x: jax.Array, window: int = 2, stride: int | None = None, padding: str = "VALID"):
  """Spatial max pooling over an NHWC array."""
  stride = window if stride is None else stride
  return nnx.max_pool(x, window_shape=(window, window), strides=(stride, stride), padding=padding)


def global_average_pool(x: jax.Array) -> jax.Array:
  """Average over the spatial axes of an NHWC array, giving ``(B, C)``."""
  return jnp.mean(x, axis=(1, 2))


def channel_shuffle(x: jax.Array, groups: int = 2) -> jax.Array:
  """ShuffleNet's channel shuffle, on NHWC.

  Splits the channel axis into ``groups`` blocks, transposes them, and flattens back -- which is
  what lets the two branches of a ShuffleNet block exchange information despite the split.
  """
  b, h, w, c = x.shape
  if c % groups != 0:
    raise ValueError(f"channel count {c} is not divisible by groups={groups}")
  x = x.reshape(b, h, w, groups, c // groups)
  x = jnp.swapaxes(x, 3, 4)
  return x.reshape(b, h, w, c)


class ConvBlock(nnx.Module):
  """Conv -> norm -> activation, with pooling optional.

  The norm is exposed as an attribute because conditioning mechanisms modulate its output: FiLM
  applies ``(1 + gamma) * x + beta`` *after* normalisation and *before* the activation, which is
  the placement that makes the identity initialisation meaningful.
  """

  def __init__(
    self,
    in_features: int,
    out_features: int,
    *,
    kernel_size: int = 3,
    stride: int = 1,
    norm_groups: int = 4,
    use_bias: bool = True,
    activation: Callable[[jax.Array], jax.Array] = jax.nn.relu,
    rngs: nnx.Rngs,
  ) -> None:
    self.conv = nnx.Conv(
      in_features,
      out_features,
      (kernel_size, kernel_size),
      strides=(stride, stride),
      padding="SAME",
      use_bias=use_bias,
      rngs=rngs,
    )
    self.norm = make_norm(out_features, norm_groups, rngs=rngs)
    self.activation = activation
    self.out_features = out_features

  def __call__(self, x: jax.Array, *, modulate=None) -> jax.Array:
    """Args:
    modulate: optional callable applied between normalisation and activation.  This is
        where a conditioning mechanism injects itself.
    """
    x = self.norm(self.conv(x))
    if modulate is not None:
      x = modulate(x)
    return self.activation(x)


class DepthwiseSeparable(nnx.Module):
  """A depthwise convolution followed by a pointwise projection.

  Depthwise is expressed as a grouped convolution with one group per input channel, which is
  what ``feature_group_count`` means in flax.
  """

  def __init__(
    self,
    in_features: int,
    out_features: int,
    *,
    kernel_size: int = 3,
    stride: int = 1,
    norm_groups: int = 1,
    rngs: nnx.Rngs,
  ) -> None:
    self.depthwise = nnx.Conv(
      in_features,
      in_features,
      (kernel_size, kernel_size),
      strides=(stride, stride),
      padding="SAME",
      feature_group_count=in_features,
      use_bias=False,
      rngs=rngs,
    )
    self.norm_dw = make_norm(in_features, norm_groups, rngs=rngs)
    self.pointwise = nnx.Conv(in_features, out_features, (1, 1), use_bias=False, rngs=rngs)
    self.norm_pw = make_norm(out_features, norm_groups, rngs=rngs)
    self.out_features = out_features

  def __call__(self, x: jax.Array) -> jax.Array:
    x = self.norm_dw(self.depthwise(x))
    return jax.nn.relu(self.norm_pw(self.pointwise(x)))
