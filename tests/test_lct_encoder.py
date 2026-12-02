"""Tests for Lightweight Conditioning Transformer (LCT)."""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from csc.configs.model import ConditioningConfig
from csc.models.conditioning.encoders import build_encoder
from csc.models.conditioning.lct import LightweightConditioningTransformer


def test_lct_parameter_budget():
  """LCT must have strictly fewer than 35,000 parameters at default dim=32."""
  rngs = nnx.Rngs(0)
  m = LightweightConditioningTransformer(
    in_channels=1,
    dim=32,
    depth=2,
    num_heads=4,
    patch_size=10,
    resolution=50,
    num_modes=15,
    embed_dim=128,
    rngs=rngs,
  )
  state = nnx.state(m, nnx.Param)
  total_params = sum(p.size for p in jax.tree_util.tree_leaves(state))
  assert total_params <= 35_000, f"Expected <= 35,000 parameters, got {total_params}"


def test_lct_permutation_invariance():
  """Reference beams have no canonical order; permuting slots must yield identical output."""
  rngs = nnx.Rngs(42)
  m = LightweightConditioningTransformer(
    in_channels=1,
    dim=32,
    depth=2,
    num_heads=4,
    patch_size=10,
    resolution=50,
    num_modes=15,
    embed_dim=128,
    rngs=rngs,
  )

  key = jax.random.PRNGKey(101)
  k1, k2 = jax.random.split(key)
  cond = jax.random.normal(k1, (2, 4, 50, 50, 1))
  cond_chars = jax.random.randint(k2, (2, 4), 0, 15)
  cond_mask = jnp.ones((2, 4), dtype=bool)

  out_orig = m(cond, cond_mask=cond_mask, cond_chars=cond_chars)

  # Permute reference slots: e.g. [2, 0, 3, 1]
  perm = jnp.array([2, 0, 3, 1])
  cond_perm = cond[:, perm]
  chars_perm = cond_chars[:, perm]
  mask_perm = cond_mask[:, perm]

  out_perm = m(cond_perm, cond_mask=mask_perm, cond_chars=chars_perm)
  assert jnp.allclose(out_orig, out_perm, atol=1e-5)


def test_lct_variable_k_masking():
  """Padded/masked slots must not affect the output conditioning embedding."""
  rngs = nnx.Rngs(77)
  m = LightweightConditioningTransformer(
    in_channels=1,
    dim=32,
    depth=2,
    num_heads=4,
    patch_size=10,
    resolution=50,
    num_modes=15,
    embed_dim=128,
    rngs=rngs,
  )

  key = jax.random.PRNGKey(999)
  k1, k2, k3 = jax.random.split(key, 3)

  # 2 valid references, 2 padded slots (K_max=4)
  cond = jax.random.normal(k1, (2, 4, 50, 50, 1))
  cond_chars = jnp.array([[3, 7, -1, -1], [1, 5, -1, -1]])
  cond_mask = jnp.array([[True, True, False, False], [True, True, False, False]])

  out1 = m(cond, cond_mask=cond_mask, cond_chars=cond_chars)

  # Corrupt the masked slots with arbitrary noise and invalid characters
  cond_corrupted = cond.at[:, 2:].set(jax.random.normal(k2, (2, 2, 50, 50, 1)) * 50.0)
  chars_corrupted = cond_chars.at[:, 2:].set(12)

  out2 = m(cond_corrupted, cond_mask=cond_mask, cond_chars=chars_corrupted)
  assert jnp.allclose(out1, out2, atol=1e-5)


def test_lct_builder_and_gradient_flow():
  """Verifies build_encoder integration and end-to-end gradient flow."""
  config = ConditioningConfig(
    mechanism="film",
    encoder="lct",
    embed_dim=128,
    num_modes=15,
    pilot_char_type="index",
  )
  rngs = nnx.Rngs(0)
  encoder = build_encoder(config, in_channels=1, rngs=rngs)
  assert isinstance(encoder, LightweightConditioningTransformer)

  cond = jax.random.normal(jax.random.PRNGKey(0), (2, 3, 50, 50, 1))
  cond_chars = jnp.array([[0, 5, 10], [2, 7, 14]])
  cond_mask = jnp.ones((2, 3), dtype=bool)

  def loss_fn(enc):
    code = enc(cond, cond_mask=cond_mask, cond_chars=cond_chars)
    return jnp.sum(code**2)

  grad_fn = nnx.grad(loss_fn)
  grads = grad_fn(encoder)
  leaves = jax.tree_util.tree_leaves(grads)
  assert all(not jnp.isnan(g).any() for g in leaves)
  assert any(jnp.any(g != 0) for g in leaves)
