"""Conditional weights: a LoRA-style low-rank update driven by the reference code.

FiLM asks whether a *diagonal* conditional transform of the features is enough.  This asks whether
the channel needs off-diagonal structure -- whether the right response to a turbulence realisation
is to rescale each feature independently, or to mix them.  That is a real question about the
physics: mode crosstalk is precisely an off-diagonal effect, so a mechanism that cannot express
"move energy from feature i to feature j" may be the wrong shape for the problem.

The update is low-rank and gated, not generated wholesale::

    y = W x + b + scale * B (g(c) * (A x))

``A`` and ``B`` are ordinary learned parameters shared across the batch; the conditioning code
produces only the ``r`` gains ``g(c)``.  Emitting a full ``out x in`` delta per example -- the naive
reading of "hypernetwork" -- would cost more parameters in the generator than in the model and
would make the per-example weights impossible to batch into one matmul.  This form stays a matmul.

``B`` is **zero-initialised**, so at step 0 the delta is exactly zero and the conditional model is
its own unconditional twin -- the same discipline as AdaLN-Zero, and for the same reason: any
measured benefit must be attributable to conditioning rather than to the perturbation of adding it.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

__all__ = ["ConditionalLoRA"]


class ConditionalLoRA(nnx.Module):
  """A linear map whose weights receive a conditional low-rank update.

  ``init_scale`` behaves as it does for :class:`~csc.models.layers.modulation.FiLM`: zero makes
  the layer the exact identity-plus-``W`` at initialisation, at the cost of the gate generator
  receiving no gradient on the very first step; a small positive value keeps the near-identity
  start while letting gradient reach the reference encoder immediately.
  """

  def __init__(
    self,
    features: int,
    cond_dim: int,
    *,
    rank: int = 8,
    init_scale: float = 0.0,
    rngs: nnx.Rngs,
  ) -> None:
    if rank < 1:
      raise ValueError(f"rank must be >= 1, got {rank}")
    if rank > features:
      raise ValueError(
        f"rank {rank} exceeds the {features} features it factorises; a 'low-rank' update "
        "that is not low-rank is just a dense one with extra steps"
      )
    self.rank = rank
    self.scale = 1.0 / rank

    # The base map is the identity, so an unconditional forward pass through this layer changes
    # nothing.  The mechanism is the *delta*, and starting from the identity is what keeps it
    # comparable with a backbone that has no such layer at all.
    self.down = nnx.Linear(
      features, rank, use_bias=False, kernel_init=nnx.initializers.lecun_normal(), rngs=rngs
    )
    # ``init_scale`` scales the *up* projection, which is the only place it can do the job.
    # LoRA conventionally zero-initialises this, and with it at zero the delta is identically
    # zero however the gate is set -- so putting the knob on the gate instead leaves the whole
    # mechanism inert at every init_scale, which is exactly the bug this replaced.
    self.up = nnx.Linear(
      rank,
      features,
      use_bias=False,
      kernel_init=(
        nnx.initializers.normal(init_scale) if init_scale > 0 else nnx.initializers.zeros_init()
      ),
      rngs=rngs,
    )
    # The gate is normally initialised whatever init_scale is: a zero gate makes ``1 + g(c)``
    # equal to one for every code, so the delta would not depend on the conditioning at all.
    self.gate = nnx.Linear(
      cond_dim,
      rank,
      kernel_init=nnx.initializers.lecun_normal(),
      bias_init=nnx.initializers.zeros_init(),
      rngs=rngs,
    )

  def __call__(self, x: jax.Array, code: jax.Array) -> jax.Array:
    """``x`` is ``(B, F)``; ``code`` is ``(B, cond_dim)``."""
    gains = self.gate(code)
    # 1 + gate, so a zero-initialised generator gives the plain low-rank path rather than
    # switching it off entirely -- the same offset FiLM uses, for the same reason.
    delta = self.up(jnp.asarray(1.0 + gains) * self.down(x))
    return x + self.scale * delta
