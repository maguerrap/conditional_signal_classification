"""Feature modulation: FiLM, AdaLN and AdaLN-Zero.

All three turn a conditioning code into per-channel scale and shift parameters.  They differ in
where they apply and how they initialise, and the initialisation is the interesting part.

Every generator here defaults to **zero initialisation**, so at step 0 the modulation is exactly
the identity and the conditional model is numerically its unconditional counterpart.  The network
then *learns* to use the conditioning instead of being knocked off course by a random projection of
it on the first step.  For AdaLN-Zero this goes further: a residual gate also starts at zero, so
each block begins as a pass-through.  That is what makes conditional transformers trainable on
datasets of this size.

The consequence to know about is documented on :class:`FiLM`: with a zero generator the *reference
encoder* receives no gradient on the first step, because the derivative of the output with respect
to the conditioning code is exactly zero.  It bootstraps from step two, since the generator's own
weights do receive gradient -- but it means any check of the form "does conditioning change the
output?" must not be run at initialisation.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

__all__ = ["AdaLN", "AdaLNZeroGates", "FiLM"]


def _generator_init(init_scale: float):
  """Initialiser for a modulation generator's kernel.

  Zero by default, which makes the whole modulation an exact identity.  A positive scale is the
  alternative worth ablating: near-identity, but gradient reaches the conditioning code from the
  first step rather than the second.  Shared by all three modulation classes so that the choice
  means the same thing for a convnet and a transformer.
  """
  if init_scale < 0:
    raise ValueError(f"init_scale must be >= 0, got {init_scale}")
  if init_scale == 0:
    return nnx.initializers.zeros_init()
  return nnx.initializers.normal(stddev=init_scale)


class FiLM(nnx.Module):
  """Feature-wise linear modulation of an NHWC activation.

  Applies ``(1 + gamma) * x + beta`` with per-channel ``gamma`` and ``beta`` produced from the
  conditioning code.  The ``1 +`` offset is what makes a zero-initialised generator the identity.

  **On ``init_scale=0``.**  A zero-initialised generator makes the conditional model *numerically
  identical* to its unconditional twin at step 0, which is the cleanest possible experimental
  design: any measured benefit is attributable to conditioning rather than to the perturbation of
  bolting a randomly-initialised projection onto the network.

  It has one non-obvious consequence.  Since ``gamma = W @ cond + b`` with ``W = 0``, the
  derivative of the output with respect to ``cond`` is exactly zero on the first step, so the
  reference encoder receives no gradient at all.  The generator's *own* weights do receive
  gradient (``dL/dW = dL/dgamma (x) cond``), so ``W`` moves immediately and the encoder starts
  learning from the second step onward.  The conditioning bootstraps rather than being dead -- but
  it means a "does conditioning affect the output?" check must not be run at initialisation, or it
  cannot tell a correctly zero-initialised model from a completely disconnected one.  The tests
  use ``init_scale > 0`` for exactly that reason.

  A small non-zero scale is a legitimate alternative worth ablating: it keeps the near-identity
  start while letting gradient reach the references immediately.
  """

  def __init__(
    self, cond_features: int, out_features: int, *, init_scale: float = 0.0, rngs: nnx.Rngs
  ) -> None:
    kernel_init = _generator_init(init_scale)
    self.generator = nnx.Linear(
      cond_features,
      2 * out_features,
      kernel_init=kernel_init,
      bias_init=nnx.initializers.zeros_init(),
      rngs=rngs,
    )
    self.out_features = out_features

  def __call__(self, x: jax.Array, cond: jax.Array) -> jax.Array:
    """Args:
    x: activation, ``(B, H, W, C)`` or ``(B, N, C)``.
    cond: conditioning code, ``(B, D)``.
    """
    if x.shape[-1] != self.out_features:
      raise ValueError(
        f"FiLM was built for {self.out_features} channels but received {x.shape[-1]}"
      )
    params = self.generator(cond)
    gamma, beta = jnp.split(params, 2, axis=-1)
    # Broadcast (B, C) against (B, ..., C) by inserting the intervening axes.
    shape = (x.shape[0], *([1] * (x.ndim - 2)), self.out_features)
    return (1.0 + gamma.reshape(shape)) * x + beta.reshape(shape)


class AdaLN(nnx.Module):
  """Adaptive layer normalisation: normalise without learned affine, then modulate.

  The scale and shift come from the conditioning code rather than from free parameters, which is
  the transformer-native way to condition -- cheaper than cross-attention and applied at every
  block.
  """

  def __init__(
    self, features: int, cond_features: int, *, init_scale: float = 0.0, rngs: nnx.Rngs
  ) -> None:
    self.norm = nnx.LayerNorm(features, use_scale=False, use_bias=False, rngs=rngs)
    self.modulation = nnx.Linear(
      cond_features,
      2 * features,
      kernel_init=_generator_init(init_scale),
      bias_init=nnx.initializers.zeros_init(),
      rngs=rngs,
    )
    self.features = features

  def __call__(self, x: jax.Array, cond: jax.Array) -> jax.Array:
    """Args:
    x: token sequence, ``(B, N, D)``.
    cond: conditioning code, ``(B, D_cond)``.
    """
    scale, shift = jnp.split(self.modulation(jax.nn.silu(cond)), 2, axis=-1)
    return self.norm(x) * (1.0 + scale[:, None, :]) + shift[:, None, :]


class AdaLNZeroGates(nnx.Module):
  """The six modulation signals of a DiT-style AdaLN-Zero block.

  Produces ``(shift, scale, gate)`` for the attention branch and again for the MLP branch, all
  from one zero-initialised projection.  Because the gates start at zero, every residual branch
  contributes nothing at initialisation and the block is the identity -- the model begins exactly
  as its unconditional counterpart and learns its way into using the conditioning.
  """

  def __init__(
    self, features: int, cond_features: int, *, init_scale: float = 0.0, rngs: nnx.Rngs
  ) -> None:
    self.modulation = nnx.Linear(
      cond_features,
      6 * features,
      kernel_init=_generator_init(init_scale),
      bias_init=nnx.initializers.zeros_init(),
      rngs=rngs,
    )
    self.features = features

  def __call__(self, cond: jax.Array) -> tuple[jax.Array, ...]:
    """Returns six ``(B, 1, D)`` tensors, ready to broadcast over a token sequence."""
    params = self.modulation(jax.nn.silu(cond))
    return tuple(jnp.split(params[:, None, :], 6, axis=-1))


def modulate(x: jax.Array, shift: jax.Array, scale: jax.Array) -> jax.Array:
  """``x * (1 + scale) + shift``, the shared body of AdaLN and AdaLN-Zero."""
  return x * (1.0 + scale) + shift
