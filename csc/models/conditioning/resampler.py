"""Perceiver-style resampling of the reference set.

``token_concat`` prepends every reference's patch tokens to the sequence, so the joint length is
``N * (1 + K)`` and attention costs ``O(N^2 (1+K)^2)``.  At the study's 100 patch tokens and
``K = 4`` that is 500 tokens and a 250,000-entry attention matrix per head per layer -- already the
reason ``_TOKEN_CONCAT_BUDGET`` exists -- and it grows quadratically in exactly the direction the
ablation wants to explore.

A resampler breaks that coupling.  A fixed set of ``M`` learned latents cross-attends to the
reference tokens once, producing ``M`` summaries however many references there were.  The cost of
the backbone then stops depending on ``K`` at all: the sequence is ``N + M``, and ``K`` only affects
the (linear) cross-attention that produced the latents.

**Permutation invariance is structural, not learned.**  The latents attend to the union of the
reference tokens with no positional encoding across the reference axis, so reordering the references
permutes the keys of an attention -- which changes nothing.  That is the correct inductive bias for
an unordered set of measurements of the same channel, and the alternative, hoping the model learns
to ignore an ordering that carries no information, wastes capacity on it.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from csc.models.layers.attention import FeedForward, key_padding_mask

__all__ = ["PerceiverResampler"]


class PerceiverResampler(nnx.Module):
  """Compress a variable-length reference token set into ``num_latents`` summaries."""

  def __init__(
    self,
    dim: int,
    *,
    num_latents: int = 16,
    num_heads: int = 4,
    depth: int = 2,
    mlp_ratio: float = 4.0,
    dropout: float = 0.0,
    rngs: nnx.Rngs,
  ) -> None:
    if num_latents < 1:
      raise ValueError(f"num_latents must be >= 1, got {num_latents}")
    if depth < 1:
      raise ValueError(f"depth must be >= 1, got {depth}")
    if dim % num_heads:
      raise ValueError(f"dim {dim} is not divisible by num_heads {num_heads}")

    self.num_latents = num_latents
    # Small init: the latents are queries, and large random queries at step 0 make the first
    # attention maps near-uniform noise that the model then has to unlearn.
    self.latents = nnx.Param(jax.random.normal(rngs.params(), (num_latents, dim)) * 0.02)

    self.cross_norm_latent = nnx.List([nnx.LayerNorm(dim, rngs=rngs) for _ in range(depth)])
    self.cross_norm_context = nnx.List([nnx.LayerNorm(dim, rngs=rngs) for _ in range(depth)])
    self.cross = nnx.List(
      [
        nnx.MultiHeadAttention(
          num_heads=num_heads,
          in_features=dim,
          dropout_rate=dropout,
          decode=False,
          rngs=rngs,
        )
        for _ in range(depth)
      ]
    )
    self.mlp_norm = nnx.List([nnx.LayerNorm(dim, rngs=rngs) for _ in range(depth)])
    self.mlp = nnx.List(
      [FeedForward(dim, int(dim * mlp_ratio), dropout=dropout, rngs=rngs) for _ in range(depth)]
    )

  def __call__(
    self,
    context: jax.Array,
    valid: jax.Array | None = None,
    *,
    train: bool = False,
  ) -> jax.Array:
    """``context`` is ``(B, T, D)`` reference tokens; returns ``(B, M, D)`` latents."""
    batch = context.shape[0]
    latents = jnp.broadcast_to(
      self.latents[...][None], (batch, self.num_latents, context.shape[-1])
    )
    mask = key_padding_mask(self.num_latents, valid)

    for norm_l, norm_c, attend, norm_m, mlp in zip(
      self.cross_norm_latent,
      self.cross_norm_context,
      self.cross,
      self.mlp_norm,
      self.mlp,
      strict=True,
    ):
      # Pre-norm on both streams: the latents and the context come from different
      # distributions -- one is a learned constant, the other a patch embedding -- and sharing
      # a norm would make the attention logits depend on that mismatch rather than on content.
      attended = attend(
        norm_l(latents),
        norm_c(context),
        mask=mask,
        deterministic=not train,
      )
      latents = latents + attended
      latents = latents + mlp(norm_m(latents), train=train)
    return latents
