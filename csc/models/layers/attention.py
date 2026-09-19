"""Transformer blocks, with conditioning as a mode rather than a separate class.

One block covers every transformer conditioning mechanism in the study:

``none``
    Standard pre-norm block.  The unconditional baseline.

``adaln``
    LayerNorm's scale and shift come from the conditioning code instead of from free parameters.

``adaln_zero``
    AdaLN plus a per-branch residual gate initialised to zero, so the block is *exactly* the
    identity at step 0 and the model begins as its unconditional counterpart.  This is the
    recommended default for conditional transformers at this data scale -- plain AdaLN perturbs
    every block's normalisation from the first step, which on a few thousand samples is enough to
    destabilise training.

Cross-attention is orthogonal to all three and can be enabled alongside any of them: the block
gains a second attention sublayer whose keys and values are the reference tokens.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from csc.models.layers.modulation import AdaLN, AdaLNZeroGates, modulate
from csc.models.layers.rope2d import CrossAttention2DRoPE

__all__ = ["BLOCK_MODES", "TransformerBlock", "key_padding_mask"]

BLOCK_MODES = ("none", "adaln", "adaln_zero")


def key_padding_mask(
  query_len: int, key_valid: jax.Array | None, key_len: int | None = None
) -> jax.Array | None:
  """Build an attention mask from a per-key validity vector.

  Args:
      query_len: number of query positions.
      key_valid: ``(B, L_k)`` boolean, true where a key position is real.
      key_len: length to broadcast to when ``key_valid`` is ``None``.

  Returns ``(B, 1, L_q, L_k)`` for ``nnx.MultiHeadAttention``, or ``None`` when nothing is
  masked.  Padded reference slots *must* be masked rather than zeroed: a zeroed token is a
  perfectly ordinary token and attention would happily attend to it.
  """
  if key_valid is None:
    return None
  del key_len
  return jnp.broadcast_to(
    key_valid[:, None, None, :], (key_valid.shape[0], 1, query_len, key_valid.shape[1])
  )


class FeedForward(nnx.Module):
  """The MLP sublayer: expand, GELU, project back."""

  def __init__(self, dim: int, hidden: int, *, dropout: float = 0.0, rngs: nnx.Rngs) -> None:
    self.up = nnx.Linear(dim, hidden, rngs=rngs)
    self.down = nnx.Linear(hidden, dim, rngs=rngs)
    self.dropout = nnx.Dropout(dropout, rngs=rngs) if dropout > 0 else None

  def __call__(self, x: jax.Array, *, train: bool = False) -> jax.Array:
    x = self.down(jax.nn.gelu(self.up(x)))
    if self.dropout is not None:
      x = self.dropout(x, deterministic=not train)
    return x


class TransformerBlock(nnx.Module):
  """Self-attention and MLP, with optional conditioning and cross-attention."""

  def __init__(
    self,
    dim: int,
    num_heads: int,
    *,
    mlp_ratio: float = 4.0,
    dropout: float = 0.0,
    mode: str = "none",
    cond_dim: int | None = None,
    init_scale: float = 0.0,
    cross_attention: bool = False,
    rope_2d: bool = False,
    rngs: nnx.Rngs,
  ) -> None:
    if mode not in BLOCK_MODES:
      raise ValueError(f"unknown block mode {mode!r}; expected one of {BLOCK_MODES}")
    if mode != "none" and cond_dim is None:
      raise ValueError(f"block mode {mode!r} needs cond_dim")
    if dim % num_heads:
      raise ValueError(f"dim {dim} is not divisible by num_heads {num_heads}")

    self.mode = mode
    self.dim = dim
    self.rope_2d = rope_2d

    self.attention = nnx.MultiHeadAttention(
      num_heads=num_heads,
      in_features=dim,
      dropout_rate=dropout,
      decode=False,
      rngs=rngs,
    )
    self.mlp = FeedForward(dim, int(dim * mlp_ratio), dropout=dropout, rngs=rngs)

    if mode == "none":
      self.norm1 = nnx.LayerNorm(dim, rngs=rngs)
      self.norm2 = nnx.LayerNorm(dim, rngs=rngs)
      self.adaln1 = self.adaln2 = self.gates = None
    elif mode == "adaln":
      self.norm1 = self.norm2 = None
      self.adaln1 = AdaLN(dim, cond_dim, init_scale=init_scale, rngs=rngs)  # type: ignore[arg-type]
      self.adaln2 = AdaLN(dim, cond_dim, init_scale=init_scale, rngs=rngs)  # type: ignore[arg-type]
      self.gates = None
    else:  # adaln_zero
      self.norm1 = nnx.LayerNorm(dim, use_scale=False, use_bias=False, rngs=rngs)
      self.norm2 = nnx.LayerNorm(dim, use_scale=False, use_bias=False, rngs=rngs)
      self.adaln1 = self.adaln2 = None
      self.gates = AdaLNZeroGates(dim, cond_dim, init_scale=init_scale, rngs=rngs)  # type: ignore[arg-type]

    if cross_attention:
      self.cross_norm = nnx.LayerNorm(dim, rngs=rngs)
      if rope_2d:
        self.cross_attention = CrossAttention2DRoPE(
          dim,
          num_heads,
          dropout=dropout,
          rngs=rngs,
        )
      else:
        self.cross_attention = nnx.MultiHeadAttention(
          num_heads=num_heads,
          in_features=dim,
          dropout_rate=dropout,
          decode=False,
          rngs=rngs,
        )
      # Zero-initialised output projection, so cross-attention also starts as a no-op and the
      # model is unchanged at step 0 -- same reasoning as AdaLN-Zero.
      self.cross_gate = nnx.Param(jnp.full((dim,), init_scale))
    else:
      self.cross_norm = None
      self.cross_attention = None
      self.cross_gate = None

  def __call__(
    self,
    x: jax.Array,
    *,
    cond: jax.Array | None = None,
    self_mask: jax.Array | None = None,
    context: jax.Array | None = None,
    context_mask: jax.Array | None = None,
    cos_q: jax.Array | None = None,
    sin_q: jax.Array | None = None,
    cos_k: jax.Array | None = None,
    sin_k: jax.Array | None = None,
    train: bool = False,
  ) -> jax.Array:
    """Args:
    x: token sequence, ``(B, N, D)``.
    cond: conditioning code, ``(B, D_cond)``, for the AdaLN modes.
    self_mask: attention mask over ``x``, ``(B, 1, N, N)``.
    context: reference tokens for cross-attention, ``(B, M, D)``.
    context_mask: attention mask over ``context``, ``(B, 1, N, M)``.
    cos_q, sin_q: 2D RoPE query frequencies, ``(N, head_dim)``.
    cos_k, sin_k: 2D RoPE key frequencies, ``(M, head_dim)``.
    """
    if self.mode != "none" and cond is None:
      raise ValueError(f"block mode {self.mode!r} requires a conditioning code")

    if self.mode == "adaln_zero":
      shift1, scale1, gate1, shift2, scale2, gate2 = self.gates(cond)  # type: ignore[misc]
      h = modulate(self.norm1(x), shift1, scale1)  # type: ignore[misc]
      x = x + gate1 * self.attention(h, mask=self_mask, deterministic=not train)
    else:
      h = (
        self.adaln1(x, cond)  # type: ignore[misc]
        if self.mode == "adaln"
        else self.norm1(x)  # type: ignore[misc]
      )
      x = x + self.attention(h, mask=self_mask, deterministic=not train)

    if self.cross_attention is not None and context is not None:
      h = self.cross_norm(x)  # type: ignore[misc]
      if self.rope_2d:
        attended = self.cross_attention(
          h,
          context,
          context,
          cos_q=cos_q,
          sin_q=sin_q,
          cos_k=cos_k,
          sin_k=sin_k,
          mask=context_mask,
          deterministic=not train,
        )
      else:
        attended = self.cross_attention(
          h, context, context, mask=context_mask, deterministic=not train
        )
      x = x + self.cross_gate[...] * attended  # type: ignore[union-attr]

    if self.mode == "adaln_zero":
      h = modulate(self.norm2(x), shift2, scale2)  # type: ignore[misc]
      x = x + gate2 * self.mlp(h, train=train)
    else:
      h = (
        self.adaln2(x, cond)  # type: ignore[misc]
        if self.mode == "adaln"
        else self.norm2(x)  # type: ignore[misc]
      )
      x = x + self.mlp(h, train=train)

    return x
