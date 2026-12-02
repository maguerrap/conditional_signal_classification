"""Funnel Conditioning Transformer (FCT) for multi-scale reference wavefront encoding.

Combines fine-grained spatial patch embedding (patch 5x5) with progressive token pooling
across stages. This allows the conditioning encoder to capture delicate sub-wavelength phase
gradients and speckle singularities in early layers, before condensing them into compact
wavefront aberration descriptors in deeper layers.

Key Innovations:
1. Fine Spatial Resolution: Starts with 5x5 patches (100 tokens per pilot at 50px),
   providing 4x finer spatial resolution than standard LCT (10x10 patches).
2. Asymmetric Funnel Transitions: Queries are pooled 2x2 while keys and values remain
   at full resolution, preserving fine speckle details during spatial compression.
3. Permutation-Invariant Multi-Pilot Fusion: Symmetrically aggregates across K pilots
   using masked DeepSets moments (mean, max, std).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import nnx

from csc.models.layers.mlp import MLP, masked_mean, masked_moments

__all__ = ["FCTBlock", "FCTFunnelBlock", "FunnelConditioningTransformer"]


def _pool_pilot_grid(
  tokens: jax.Array, grid: tuple[int, int], factor: int = 2
) -> tuple[jax.Array, tuple[int, int]]:
  """Pool tokens arranged on a 2D spatial grid by factor x factor."""
  b, n, d = tokens.shape
  h, w = grid
  if n != h * w:
    raise ValueError(f"{n} tokens do not match grid {h}x{w}")
  pad_h = (-h) % factor
  pad_w = (-w) % factor
  grid_tokens = tokens.reshape(b, h, w, d)
  if pad_h or pad_w:
    grid_tokens = jnp.pad(grid_tokens, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode="edge")
  padded_h, padded_w = h + pad_h, w + pad_w
  pooled = grid_tokens.reshape(b, padded_h // factor, factor, padded_w // factor, factor, d)
  pooled = pooled.mean(axis=(2, 4))
  new_grid = (padded_h // factor, padded_w // factor)
  return pooled.reshape(b, new_grid[0] * new_grid[1], d), new_grid


class FCTBlock(nnx.Module):
  """Standard Pre-LN Transformer Block for FCT."""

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
      num_heads=num_heads, in_features=dim, dropout_rate=dropout, decode=False, rngs=rngs
    )
    self.norm2 = nnx.LayerNorm(dim, rngs=rngs)
    hidden = int(dim * mlp_ratio)
    self.mlp_up = nnx.Linear(dim, hidden, rngs=rngs)
    self.mlp_down = nnx.Linear(hidden, dim, rngs=rngs)

  def __call__(self, x: jax.Array, *, train: bool = False) -> jax.Array:
    h = self.norm1(x)
    x = x + self.attention(h, deterministic=not train)
    h = self.norm2(x)
    x = x + self.mlp_down(jax.nn.gelu(self.mlp_up(h)))
    return x


class FCTFunnelBlock(nnx.Module):
  """Stage transition block: pooled queries attend over unpooled keys and values."""

  def __init__(
    self,
    in_dim: int,
    out_dim: int,
    num_heads: int,
    *,
    pool_factor: int = 2,
    mlp_ratio: float = 2.0,
    rngs: nnx.Rngs,
  ) -> None:
    self.pool_factor = pool_factor
    self.in_dim = in_dim
    self.out_dim = out_dim
    self.proj_q = nnx.Linear(in_dim, out_dim, rngs=rngs) if in_dim != out_dim else None
    self.proj_kv = nnx.Linear(in_dim, out_dim, rngs=rngs) if in_dim != out_dim else None
    self.norm_q = nnx.LayerNorm(out_dim, rngs=rngs)
    self.norm_kv = nnx.LayerNorm(out_dim, rngs=rngs)
    self.attention = nnx.MultiHeadAttention(
      num_heads=num_heads, in_features=out_dim, decode=False, rngs=rngs
    )
    self.norm_mlp = nnx.LayerNorm(out_dim, rngs=rngs)
    hidden = int(out_dim * mlp_ratio)
    self.mlp_up = nnx.Linear(out_dim, hidden, rngs=rngs)
    self.mlp_down = nnx.Linear(hidden, out_dim, rngs=rngs)

  def __call__(
    self,
    tokens: jax.Array,
    grid: tuple[int, int],
    *,
    train: bool = False,
  ) -> tuple[jax.Array, tuple[int, int]]:
    pooled_q, new_grid = _pool_pilot_grid(tokens, grid, factor=self.pool_factor)
    q = self.proj_q(pooled_q) if self.proj_q is not None else pooled_q
    kv = self.proj_kv(tokens) if self.proj_kv is not None else tokens

    q_norm = self.norm_q(q)
    kv_norm = self.norm_kv(kv)
    attn_out = self.attention(q_norm, kv_norm, kv_norm, deterministic=not train)
    x = q + attn_out

    h = self.norm_mlp(x)
    x = x + self.mlp_down(jax.nn.gelu(self.mlp_up(h)))
    return x, new_grid


class FunnelConditioningTransformer(nnx.Module):
  """Funnel Conditioning Transformer (FCT).

  Processes references (B, K, H, W, C) hierarchically:
  1. Patch embedding (patch 5x5) -> 100 tokens per pilot at 50px.
  2. Stage 1: Fine-scale intra-pilot attention.
  3. Funnel transition: Spatial 2x2 query pooling -> 25 tokens per pilot.
  4. Stage 2: Meso-scale phase aberration attention.
  5. Masked DeepSets moments pooling across K pilots -> global conditioning code z in R^D.
  """

  def __init__(
    self,
    in_channels: int = 1,
    *,
    patch_size: int = 5,
    dim: int = 32,
    out_dim: int = 32,
    num_heads: int = 4,
    embed_dim: int = 128,
    pooling: str = "deepsets",
    pilot_char_type: str = "index",
    num_modes: int = 15,
    resolution: int = 50,
    rngs: nnx.Rngs,
  ) -> None:
    self.resolution = resolution
    self.patch_size = patch_size
    self.dim = dim
    self.out_dim = out_dim
    self.embed_dim = embed_dim
    self.pooling = pooling
    self.pilot_char_type = pilot_char_type
    self.num_modes = num_modes

    grid_side = resolution // patch_size
    self.initial_grid = (grid_side, grid_side)

    # Patch projection
    self.patch_proj = nnx.Conv(
      in_channels,
      dim,
      kernel_size=(patch_size, patch_size),
      strides=(patch_size, patch_size),
      rngs=rngs,
    )
    self.pos_embed = nnx.Param(
      nnx.initializers.normal(stddev=0.02)(rngs.params(), (1, grid_side * grid_side, dim))
    )

    # Pilot character identity embedding
    self.char_embed_dim = 16
    self.char_embed = nnx.Embed(num_modes + 1, self.char_embed_dim, rngs=rngs)
    self.char_fuse = nnx.Linear(dim + self.char_embed_dim, dim, rngs=rngs)

    # Stage 1: Fine-scale block
    self.stage1_block = FCTBlock(dim, num_heads, rngs=rngs)

    # Transition: Funnel 2x2 query pooling
    self.funnel_transition = FCTFunnelBlock(dim, out_dim, num_heads, pool_factor=2, rngs=rngs)

    # Stage 2: Meso-scale block
    self.stage2_block = FCTBlock(out_dim, num_heads, rngs=rngs)

    # Final projection to embed_dim
    pooled_dim = out_dim * 3 if pooling == "deepsets" else out_dim
    self.head = MLP(
      pooled_dim,
      (embed_dim,),
      embed_dim,
      activation=jax.nn.gelu,
      rngs=rngs,
    )

  def from_pool(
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
      cond: Reference pilot images of shape (B, K, H, W, C).
      cond_mask: Boolean validity mask of shape (B, K).
      cond_chars: Transmitted pilot character indices (B, K) or coefficients.
      train: Whether running in training mode.
    """
    if cond.ndim != 5:
      raise ValueError(f"expected (B, K, H, W, C) references, got shape {cond.shape}")
    b, k, h, w, c = cond.shape

    # Flatten B and K to process each pilot wavefront through spatial stages
    x = cond.reshape(b * k, h, w, c)
    x = self.patch_proj(x)
    n_patches = x.shape[1] * x.shape[2]
    tokens = x.reshape(b * k, n_patches, self.dim)
    tokens = tokens + self.pos_embed

    # Fuse pilot character identity if provided
    if cond_chars is not None:
      chars = cond_chars.reshape(b * k)
      chars = jnp.where(chars < 0, self.num_modes, chars)
      c_emb = self.char_embed(chars)[:, None, :]  # (B*K, 1, char_dim)
      c_emb = jnp.broadcast_to(c_emb, (b * k, n_patches, self.char_embed_dim))
      tokens = self.char_fuse(jnp.concatenate([tokens, c_emb], axis=-1))

    # Stage 1 (Fine-scale 100 tokens)
    tokens = self.stage1_block(tokens, train=train)

    # Funnel Transition (100 -> 25 tokens)
    tokens, grid2 = self.funnel_transition(tokens, self.initial_grid, train=train)

    # Stage 2 (Meso-scale 25 tokens)
    tokens = self.stage2_block(tokens, train=train)

    # Mean pool over spatial tokens for each pilot -> (B*K, out_dim)
    pilot_repr = tokens.mean(axis=1).reshape(b, k, self.out_dim)

    # Symmetric set pooling over K
    if cond_mask is None:
      cond_mask = jnp.ones((b, k), dtype=jnp.bool_)

    if self.pooling == "deepsets":
      pooled = masked_moments(pilot_repr, cond_mask, axis=1)
    else:
      pooled = masked_mean(pilot_repr, cond_mask, axis=1)

    # Project to final conditioning embedding z in R^D
    return self.head(pooled)
