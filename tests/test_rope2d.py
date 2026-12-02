"""Tests for 2D Rotary Position Embeddings (2D-RoPE) in Cross-Attention."""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from csc.models.layers.rope2d import (
  CrossAttention2DRoPE,
  apply_2d_rope,
  compute_freqs_for_coords,
  precompute_2d_rope_freqs,
)


def test_2d_rope_zero_displacement_identity():
  """Verifies that Delta y = 0, Delta x = 0 yields an exact identity transformation."""
  head_dim = 32
  cos, sin = precompute_2d_rope_freqs(height=5, width=5, head_dim=head_dim)

  # Check that at coord (0, 0), angle is 0 => cos=1, sin=0
  assert jnp.allclose(cos[0], 1.0, atol=1e-6)
  assert jnp.allclose(sin[0], 0.0, atol=1e-6)

  rng = jax.random.PRNGKey(42)
  q = jax.random.normal(rng, (2, 25, 4, head_dim))
  k = q  # identical vectors

  q_rot = apply_2d_rope(q, cos, sin)
  k_rot = apply_2d_rope(k, cos, sin)

  # Dot product between q and k at co-located positions should equal unrotated dot product
  dot_unrotated = jnp.sum(q * k, axis=-1)
  dot_rotated = jnp.sum(q_rot * k_rot, axis=-1)
  assert jnp.allclose(dot_rotated, dot_unrotated, atol=1e-5)


def test_2d_rope_relative_translation_invariance():
  """Verifies that R(p1)^T R(p2) depends only on (p1 - p2)."""
  head_dim = 32
  rng = jax.random.PRNGKey(123)

  coords_a = jnp.array([[1.0, 2.0], [2.0, 3.0]])
  coords_b = jnp.array([[2.0, 4.0], [3.0, 5.0]])  # shifted by (+1, +2)
  # Both pairs have the exact same relative displacement Delta y = 1.0, Delta x = 1.0
  p1 = coords_a[0:1]
  p2 = coords_a[1:2]
  p3 = coords_b[0:1]
  p4 = coords_b[1:2]

  cos_p1, sin_p1 = compute_freqs_for_coords(p1, head_dim)
  cos_p2, sin_p2 = compute_freqs_for_coords(p2, head_dim)
  cos_p3, sin_p3 = compute_freqs_for_coords(p3, head_dim)
  cos_p4, sin_p4 = compute_freqs_for_coords(p4, head_dim)

  q = jax.random.normal(rng, (1, 1, 1, head_dim))
  k = jax.random.normal(rng, (1, 1, 1, head_dim))

  q_rot1 = apply_2d_rope(q, cos_p1, sin_p1)
  k_rot2 = apply_2d_rope(k, cos_p2, sin_p2)
  dot_12 = jnp.sum(q_rot1 * k_rot2)

  q_rot3 = apply_2d_rope(q, cos_p3, sin_p3)
  k_rot4 = apply_2d_rope(k, cos_p4, sin_p4)
  dot_34 = jnp.sum(q_rot3 * k_rot4)

  assert jnp.allclose(dot_12, dot_34, atol=1e-5)


def test_cross_attention_2d_rope_forward_and_gradients():
  """Tests CrossAttention2DRoPE forward pass, output shape, and backprop."""
  dim = 64
  num_heads = 4
  head_dim = dim // num_heads
  h_p, w_p = 5, 5
  l_q = h_p * w_p
  k_pilots = 3
  l_k = k_pilots * l_q

  cos_patch, sin_patch = precompute_2d_rope_freqs(h_p, w_p, head_dim)
  cos_q, sin_q = cos_patch, sin_patch
  cos_k = jnp.tile(cos_patch, (k_pilots, 1))
  sin_k = jnp.tile(sin_patch, (k_pilots, 1))

  rngs = nnx.Rngs(0)
  layer = CrossAttention2DRoPE(dim, num_heads, rngs=rngs)

  q = jax.random.normal(jax.random.PRNGKey(1), (2, l_q, dim))
  k = jax.random.normal(jax.random.PRNGKey(2), (2, l_k, dim))
  v = jax.random.normal(jax.random.PRNGKey(3), (2, l_k, dim))

  out = layer(q, k, v, cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k)
  assert out.shape == (2, l_q, dim)
  assert not jnp.isnan(out).any()

  # Test backward gradient propagation
  def loss_fn(model):
    res = model(q, k, v, cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k)
    return jnp.sum(res**2)

  grad_fn = nnx.grad(loss_fn)
  grads = grad_fn(layer)
  leaves = jax.tree_util.tree_leaves(grads)
  assert all(not jnp.isnan(g).any() for g in leaves)
  assert any(jnp.any(g != 0) for g in leaves)
