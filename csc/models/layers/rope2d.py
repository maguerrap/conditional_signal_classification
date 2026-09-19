"""2D Axial Rotary Position Embeddings (2D-RoPE) for Vision Transformers.

In optical wavefront classification, coordinate (y, x) on the receiver aperture matches
between the target symbol and reference pilot beams through the same turbulent phase screen.
Standard 1D positional embeddings flatten the 2D aperture and destroy relative spatial
displacement invariance.

2D Axial RoPE decomposes the head dimension into two orthogonal coordinate rotations:
one for the vertical pupil coordinate y, and one for the horizontal pupil coordinate x:
    (R_2D(y_q, x_q) q)^T (R_2D(y_k, x_k) k) = q^T R_2D(y_q - y_k, x_q - x_k) k

When a query patch at aperture coordinate (y, x) attends to a reference patch at the identical
coordinate (y, x):
    Delta y = 0, Delta x = 0  =>  R_2D(0, 0) = I
The rotation is the identity, directly maximizing correlation for co-located wavefront speckles.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

__all__ = [
  "CrossAttention2DRoPE",
  "apply_2d_rope",
  "compute_freqs_for_coords",
  "precompute_2d_rope_freqs",
]


def precompute_2d_rope_freqs(
  height: int,
  width: int,
  head_dim: int,
  base: float = 10000.0,
) -> tuple[jax.Array, jax.Array]:
  """Precompute cosine and sine tables for an (H, W) patch grid.

  Args:
    height: Number of vertical patches (H_p).
    width: Number of horizontal patches (W_p).
    head_dim: Dimension per attention head (must be divisible by 4).
    base: Exponential frequency base (default: 10000.0).

  Returns:
    (cos, sin) tables each of shape ``(height * width, head_dim)``.
  """
  if head_dim % 4 != 0:
    raise ValueError(f"head_dim must be divisible by 4 for 2D RoPE, got {head_dim}")

  dim_per_axis = head_dim // 2
  half_dim = dim_per_axis // 2

  freq_seq = jnp.arange(0, half_dim, dtype=jnp.float32)
  inv_freq = 1.0 / (base ** (freq_seq / half_dim))

  y = jnp.arange(height, dtype=jnp.float32)
  x = jnp.arange(width, dtype=jnp.float32)

  yy, xx = jnp.meshgrid(y, x, indexing="ij")
  yy = yy.reshape(-1)
  xx = xx.reshape(-1)

  angles_y = yy[:, None] * inv_freq[None, :]
  angles_x = xx[:, None] * inv_freq[None, :]

  angles_y = jnp.concatenate([angles_y, angles_y], axis=-1)
  angles_x = jnp.concatenate([angles_x, angles_x], axis=-1)

  angles = jnp.concatenate([angles_y, angles_x], axis=-1)
  return jnp.cos(angles), jnp.sin(angles)


def compute_freqs_for_coords(
  coords: jax.Array,
  head_dim: int,
  base: float = 10000.0,
) -> tuple[jax.Array, jax.Array]:
  """Compute cosine and sine tables for arbitrary (N, 2) aperture coordinates.

  Args:
    coords: Array of shape ``(N, 2)`` where column 0 is y and column 1 is x.
    head_dim: Dimension per attention head (must be divisible by 4).
    base: Exponential frequency base (default: 10000.0).

  Returns:
    (cos, sin) tables each of shape ``(N, head_dim)``.
  """
  if head_dim % 4 != 0:
    raise ValueError(f"head_dim must be divisible by 4 for 2D RoPE, got {head_dim}")

  dim_per_axis = head_dim // 2
  half_dim = dim_per_axis // 2

  freq_seq = jnp.arange(0, half_dim, dtype=jnp.float32)
  inv_freq = 1.0 / (base ** (freq_seq / half_dim))

  y = coords[:, 0]
  x = coords[:, 1]

  angles_y = y[:, None] * inv_freq[None, :]
  angles_x = x[:, None] * inv_freq[None, :]

  angles_y = jnp.concatenate([angles_y, angles_y], axis=-1)
  angles_x = jnp.concatenate([angles_x, angles_x], axis=-1)

  angles = jnp.concatenate([angles_y, angles_x], axis=-1)
  return jnp.cos(angles), jnp.sin(angles)


def _rotate_half(x: jax.Array) -> jax.Array:
  """Rotates the upper and lower halves of each coordinate axis."""
  d_axis = x.shape[-1] // 2
  xy = x[..., :d_axis]
  xx = x[..., d_axis:]
  xy1, xy2 = jnp.split(xy, 2, axis=-1)
  xx1, xx2 = jnp.split(xx, 2, axis=-1)
  rot_y = jnp.concatenate([-xy2, xy1], axis=-1)
  rot_x = jnp.concatenate([-xx2, xx1], axis=-1)
  return jnp.concatenate([rot_y, rot_x], axis=-1)


def apply_2d_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
  """Apply 2D Rotary Position Embeddings to a projected tensor.

  Args:
    x: Tensor of shape ``(B, L, num_heads, head_dim)``.
    cos: Cosine frequencies of shape ``(L, head_dim)`` or ``(B, L, head_dim)``.
    sin: Sine frequencies of shape ``(L, head_dim)`` or ``(B, L, head_dim)``.

  Returns:
    Rotated tensor of shape ``(B, L, num_heads, head_dim)``.
  """
  if cos.ndim == 2:
    cos = cos[None, :, None, :]
    sin = sin[None, :, None, :]
  elif cos.ndim == 3:
    cos = cos[:, :, None, :]
    sin = sin[:, :, None, :]
  return x * cos + _rotate_half(x) * sin


class CrossAttention2DRoPE(nnx.Module):
  """Cross-attention layer with 2D Axial Rotary Position Embeddings.

  Queries from the target symbol attend to keys and values from reference pilot beams,
  with relative spatial distance in the aperture rotated into the attention dot product.
  """

  def __init__(
    self,
    dim: int,
    num_heads: int,
    *,
    dropout: float = 0.0,
    rngs: nnx.Rngs,
  ) -> None:
    if dim % num_heads != 0:
      raise ValueError(f"dim {dim} must be divisible by num_heads {num_heads}")
    self.num_heads = num_heads
    self.head_dim = dim // num_heads
    if self.head_dim % 4 != 0:
      raise ValueError(f"head_dim ({self.head_dim}) must be divisible by 4 for 2D RoPE")

    self.w_q = nnx.Linear(dim, dim, rngs=rngs)
    self.w_k = nnx.Linear(dim, dim, rngs=rngs)
    self.w_v = nnx.Linear(dim, dim, rngs=rngs)
    self.w_out = nnx.Linear(dim, dim, rngs=rngs)
    self.dropout = nnx.Dropout(dropout, rngs=rngs) if dropout > 0 else None

  def __call__(
    self,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    cos_q: jax.Array,
    sin_q: jax.Array,
    cos_k: jax.Array,
    sin_k: jax.Array,
    mask: jax.Array | None = None,
    deterministic: bool = True,
  ) -> jax.Array:
    """Args:

    q: Target query tokens, ``(B, L_q, dim)``.
    k: Reference key tokens, ``(B, L_k, dim)``.
    v: Reference value tokens, ``(B, L_k, dim)``.
    cos_q, sin_q: 2D RoPE tables for queries, ``(L_q, head_dim)``.
    cos_k, sin_k: 2D RoPE tables for keys, ``(L_k, head_dim)``.
    mask: Optional attention mask, ``(B, 1, L_q, L_k)`` or ``(B, 1, 1, L_k)``.
    deterministic: Whether dropout is disabled.

    Returns:
      Cross-attended tokens of shape ``(B, L_q, dim)``.
    """
    b, l_q, _ = q.shape
    _, l_k, _ = k.shape

    q_proj = self.w_q(q).reshape(b, l_q, self.num_heads, self.head_dim)
    k_proj = self.w_k(k).reshape(b, l_k, self.num_heads, self.head_dim)
    v_proj = self.w_v(v).reshape(b, l_k, self.num_heads, self.head_dim)

    q_rot = apply_2d_rope(q_proj, cos_q, sin_q)
    k_rot = apply_2d_rope(k_proj, cos_k, sin_k)

    scale = 1.0 / jnp.sqrt(self.head_dim)
    logits = jnp.einsum("bqhd,bkhd->bhqk", q_rot, k_rot) * scale

    if mask is not None:
      logits = jnp.where(mask, logits, -1e9)

    weights = jax.nn.softmax(logits, axis=-1)
    if self.dropout is not None and not deterministic:
      weights = self.dropout(weights)

    attended = jnp.einsum("bhqk,bkhd->bqhd", weights, v_proj).reshape(b, l_q, -1)
    return self.w_out(attended)
