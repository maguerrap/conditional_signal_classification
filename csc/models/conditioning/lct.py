"""Lightweight Conditioning Transformer (LCT) for reference beam characterisation.

This module implements a very lightweight transformer-based reference set encoder (LCT)
that jointly processes the optical speckle pattern and the transmitted pilot symbol identity
(character index c_k in {0..C-1}) for each reference beam k in {1..K}.

Design Properties:
1. Permutation-invariant across reference pilots: The reference set has no canonical ordering,
   so individual beam representations are pooled symmetrically over K via masked DeepSets.
2. Lightweight footprint: At dim=32 with 2 layers and patch size 10, the total parameter
   count is ~34,000 parameters (< 1% of the classification backbone).
3. Discrete Character Index Fusion: The known transmitted character c_k is prepended as an
   informative identity token to the reference beam patches, allowing bidirectional self-attention
   to cross-reference transmitted mode structure against received wavefront distortion.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from csc.models.layers.mlp import MLP, masked_mean, masked_moments

__all__ = ["LCTBlock", "LightweightConditioningTransformer"]


class LCTBlock(nnx.Module):
  """A lightweight Pre-LN Transformer block for reference beam sequences."""

  def __init__(
    self,
    dim: int,
    num_heads: int,
    *,
    mlp_ratio: float = 2.0,
    dropout: float = 0.0,
    rngs: nnx.Rngs,
  ) -> None:
    if dim % num_heads != 0:
      raise ValueError(f"dim {dim} must be divisible by num_heads {num_heads}")
    self.norm1 = nnx.LayerNorm(dim, rngs=rngs)
    self.attention = nnx.MultiHeadAttention(
      num_heads=num_heads,
      in_features=dim,
      dropout_rate=dropout,
      decode=False,
      rngs=rngs,
    )
    self.norm2 = nnx.LayerNorm(dim, rngs=rngs)
    hidden = int(dim * mlp_ratio)
    self.mlp_up = nnx.Linear(dim, hidden, rngs=rngs)
    self.mlp_down = nnx.Linear(hidden, dim, rngs=rngs)
    self.dropout = nnx.Dropout(dropout, rngs=rngs) if dropout > 0 else None

  def __call__(self, x: jax.Array, *, train: bool = False) -> jax.Array:
    """Pre-LN Transformer block forward."""
    # Self-attention
    h = self.norm1(x)
    attn_out = self.attention(h, deterministic=not train)
    x = x + attn_out

    # Feed-forward
    h = self.norm2(x)
    h = jax.nn.gelu(self.mlp_up(h))
    if self.dropout is not None:
      h = self.dropout(h, deterministic=not train)
    mlp_out = self.mlp_down(h)
    return x + mlp_out


class LightweightConditioningTransformer(nnx.Module):
  """Permutation-invariant Lightweight Conditioning Transformer (LCT).

  Accepts references ``(B, K, H, W, C)`` and character identities ``(B, K)``,
  embeds each pilot beam with a shallow transformer core, and aggregates
  across the K references using masked DeepSets pooling.
  """

  def __init__(
    self,
    in_channels: int = 1,
    *,
    patch_size: int = 10,
    dim: int = 32,
    depth: int = 2,
    num_heads: int = 4,
    mlp_ratio: float = 2.0,
    embed_dim: int = 128,
    pooling: str = "deepsets",
    pilot_char_type: str = "index",
    num_modes: int = 15,
    dropout: float = 0.0,
    resolution: int = 50,
    rngs: nnx.Rngs,
  ) -> None:
    if pooling not in ("mean", "deepsets"):
      raise ValueError(f"unknown pooling {pooling!r}; expected 'mean' or 'deepsets'")
    if resolution % patch_size != 0:
      raise ValueError(f"resolution {resolution} must be divisible by patch_size {patch_size}")

    self.dim = dim
    self.patch_size = patch_size
    self.resolution = resolution
    self.pooling = pooling
    self.pilot_char_type = pilot_char_type
    self.num_modes = num_modes
    self.embed_dim = embed_dim

    grid_h = resolution // patch_size
    grid_w = resolution // patch_size
    self.num_patches = grid_h * grid_w

    self.patch_proj = nnx.Conv(
      in_channels,
      dim,
      kernel_size=(patch_size, patch_size),
      strides=(patch_size, patch_size),
      rngs=rngs,
    )
    self.pos_embed = nnx.Param(
      nnx.initializers.normal(stddev=0.02)(rngs.params(), (self.num_patches, dim))
    )

    if pilot_char_type == "index":
      # Slot `num_modes` is reserved for unknown / masked / negative indices
      self.char_embed = nnx.Embed(num_modes + 1, dim, rngs=rngs)
    elif pilot_char_type == "coeffs":
      self.char_embed = nnx.Linear(num_modes, dim, rngs=rngs)
    else:
      self.char_embed = nnx.Param(jnp.zeros((dim,)))

    self.blocks = nnx.List(
      [
        LCTBlock(dim, num_heads, mlp_ratio=mlp_ratio, dropout=dropout, rngs=rngs)
        for _ in range(depth)
      ]
    )

    pooled_dim = dim * (3 if pooling == "deepsets" else 1)
    self.project = MLP(pooled_dim, (), embed_dim, rngs=rngs)

  def encode_beam(
    self,
    z: jax.Array,
    chars: jax.Array | None = None,
    *,
    train: bool = False,
  ) -> jax.Array:
    """Encode a flat batch of reference beams ``(N, H, W, C)`` and characters ``(N,)``.

    Returns:
      Beam representations of shape ``(N, dim)``.
    """
    n = z.shape[0]
    # 1. Patch projection
    p = self.patch_proj(z)  # (N, grid_h, grid_w, dim)
    p = p.reshape(n, self.num_patches, self.dim) + self.pos_embed[...][None, :, :]

    # 2. Character token
    if self.pilot_char_type == "index":
      if chars is not None:
        safe_indices = jnp.where(chars >= 0, chars, self.num_modes)
      else:
        safe_indices = jnp.full((n,), self.num_modes, dtype=jnp.int32)
      c_tok = self.char_embed(safe_indices)[:, None, :]  # (N, 1, dim)
    elif self.pilot_char_type == "coeffs":
      if chars is not None:
        c_tok = self.char_embed(chars)[:, None, :]  # (N, 1, dim)
      else:
        c_tok = jnp.zeros((n, 1, self.dim))
    else:
      c_tok = jnp.broadcast_to(self.char_embed[...][None, None, :], (n, 1, self.dim))

    # 3. Concatenate: leading character token + spatial speckle patches
    seq = jnp.concatenate([c_tok, p], axis=1)  # (N, 1 + num_patches, dim)

    # 4. Shallow Transformer core
    for block in self.blocks:
      seq = block(seq, train=train)

    # 5. Extract beam representation: updated character token + mean spatial features
    cls_tok = seq[:, 0, :]
    spatial_mean = seq[:, 1:, :].mean(axis=1)
    return cls_tok + spatial_mean

  def encode_pool(
    self,
    pool: jax.Array,
    index: jax.Array,
    cond_mask: jax.Array | None = None,
    cond_chars: jax.Array | None = None,
    *,
    train: bool = False,
  ) -> jax.Array:
    """Encode a shared pool of reference images and gather per example."""
    gathered_z = pool[index]  # (B, K, H, W, C)
    return self(gathered_z, cond_mask=cond_mask, cond_chars=cond_chars, train=train)

  def __call__(
    self,
    cond: jax.Array,
    cond_mask: jax.Array | None = None,
    cond_chars: jax.Array | None = None,
    *,
    train: bool = False,
  ) -> jax.Array:
    """Args:
      cond: Reference pilot images of shape ``(B, K, H, W, C)``.
      cond_mask: Boolean validity mask of shape ``(B, K)``.
      cond_chars: Transmitted pilot character indices ``(B, K)`` or coefficients.
      train: Whether running in training mode.

    Returns:
      Conditioning code of shape ``(B, embed_dim)``.
    """
    if cond.ndim != 5:
      raise ValueError(f"expected (B, K, H, W, C) references, got shape {cond.shape}")
    b, k = cond.shape[:2]

    flat_z = cond.reshape(b * k, *cond.shape[2:])
    flat_chars = cond_chars.reshape(b * k, *cond_chars.shape[2:]) if cond_chars is not None else None

    flat_repr = self.encode_beam(flat_z, flat_chars, train=train)
    beam_repr = flat_repr.reshape(b, k, self.dim)

    # Symmetric set pooling over K
    if self.pooling == "deepsets":
      pooled = masked_moments(beam_repr, cond_mask, axis=1)
    else:
      pooled = masked_mean(beam_repr, cond_mask, axis=1)

    return self.project(pooled, train=train)
