"""Tests for ViT with 2D-RoPE Cross-Attention and LCT conditioning."""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from csc.configs.model import ConditioningConfig
from csc.models.backbones.vit import ViT, ViTConfig


def test_vit_xattn_rope_forward_and_gradients():
  """Tests ViT forward pass with 2D-RoPE cross-attention and discrete character indices."""
  cond_config = ConditioningConfig(
    mechanism="xattn_rope",
    k_max=4,
    pilot_char_type="index",
    num_modes=15,
  )
  vit_config = ViTConfig(
    dim=64,
    depth=2,
    num_heads=4,
    patch_size=10,
    resolution=50,
    register_tokens=2,
    xattn_every=1,
    conditioning=cond_config,
  )

  rngs = nnx.Rngs(42)
  model = ViT(vit_config, rngs=rngs)

  b, k, h, w, c = 2, 4, 50, 50, 1
  x = jax.random.normal(jax.random.PRNGKey(1), (b, h, w, c))
  cond = jax.random.normal(jax.random.PRNGKey(2), (b, k, h, w, c))
  cond_chars = jnp.array([[1, 4, 9, -1], [0, 6, 14, -1]])
  cond_mask = jnp.array([[True, True, True, False], [True, True, True, False]])

  output = model(x, cond=cond, cond_chars=cond_chars, cond_mask=cond_mask, train=True)
  assert output.logits.shape == (b, 15)
  assert not jnp.isnan(output.logits).any()

  # Test gradient flow to model parameters
  def loss_fn(m):
    out = m(x, cond=cond, cond_chars=cond_chars, cond_mask=cond_mask, train=True)
    return jnp.sum(out.logits**2)

  grad_fn = nnx.grad(loss_fn)
  grads = grad_fn(model)
  leaves = jax.tree_util.tree_leaves(grads)
  assert all(not jnp.isnan(g).any() for g in leaves)
  assert any(jnp.any(g != 0) for g in leaves)


def test_vit_adaln_zero_with_lct():
  """Tests ViT forward pass with AdaLN-Zero modulated by the LCT encoder."""
  cond_config = ConditioningConfig(
    mechanism="adaln_zero",
    encoder="lct",
    embed_dim=128,
    k_max=4,
    pilot_char_type="index",
    num_modes=15,
  )
  vit_config = ViTConfig(
    dim=64,
    depth=2,
    num_heads=4,
    patch_size=10,
    resolution=50,
    register_tokens=2,
    conditioning=cond_config,
  )

  rngs = nnx.Rngs(12)
  model = ViT(vit_config, rngs=rngs)

  b, k, h, w, c = 2, 4, 50, 50, 1
  x = jax.random.normal(jax.random.PRNGKey(3), (b, h, w, c))
  cond = jax.random.normal(jax.random.PRNGKey(4), (b, k, h, w, c))
  cond_chars = jnp.array([[2, 5, 8, -1], [3, 7, 11, -1]])
  cond_mask = jnp.array([[True, True, True, False], [True, True, True, False]])

  output = model(x, cond=cond, cond_chars=cond_chars, cond_mask=cond_mask, train=False)
  assert output.logits.shape == (b, 15)
  assert not jnp.isnan(output.logits).any()
