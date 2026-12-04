"""Transformer blocks with optional AdaLN / AdaLN-Zero conditioning.

One block covers the transformer conditioning modes used in the paper:

``none``
    Standard pre-norm block (unconditional baseline and token-concatenation blocks).

``adaln``
    LayerNorm scale and shift generated from the conditioning code (used in Funnel-ViT
    transition blocks).

``adaln_zero``
    AdaLN plus per-branch residual gates initialized near zero so the block begins near
    the identity residual pass-through.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from csc.models.layers.modulation import AdaLN, AdaLNZeroGates, modulate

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
  masked.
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
  """Self-attention and MLP with optional AdaLN / AdaLN-Zero conditioning."""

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

  def __call__(
    self,
    x: jax.Array,
    *,
    cond: jax.Array | None = None,
    self_mask: jax.Array | None = None,
    train: bool = False,
  ) -> jax.Array:
    """Args:
    x: token sequence, ``(B, N, D)``.
    cond: conditioning code, ``(B, D_cond)``, for the AdaLN modes.
    self_mask: attention mask over ``x``, ``(B, 1, N, N)``.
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
