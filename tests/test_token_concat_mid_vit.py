"""Tests for ``token_concat_mid`` on the ViT: reference tokens join at block ``depth // 2``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from csc.configs.model import ConditioningConfig
from csc.models.backbones.vit import ViTConfig
from csc.models.build import parameter_count

RES, BATCH, K = 64, 2, 3


def vit(**overrides) -> ViTConfig:
  base = dict(resolution=RES, patch_size=16, dim=32, depth=4, num_heads=2, register_tokens=1)
  return ViTConfig(**{**base, **overrides})


def cond_cfg(mechanism: str = "token_concat_mid") -> ConditioningConfig:
  return ConditioningConfig(
    mechanism=mechanism, k_max=K, scope="same_realization", pilot_char_type="index", num_modes=4
  )


def data():
  keys = jax.random.split(jax.random.key(0), 3)
  return (
    jax.random.normal(keys[0], (BATCH, RES, RES, 1)),
    jax.random.normal(keys[1], (BATCH, K, RES, RES, 1)),
    jnp.tile(jnp.arange(K, dtype=jnp.int32)[None], (BATCH, 1)),
  )


def test_mid_runs_and_matches_token_concat_parameters() -> None:
  mid = vit(conditioning=cond_cfg()).build(rngs=nnx.Rngs(0))
  full = vit(conditioning=cond_cfg("token_concat")).build(rngs=nnx.Rngs(0))
  assert parameter_count(mid) == parameter_count(full)
  assert not hasattr(mid, "encoder") or mid.encoder is None
  mid.eval()
  x, cond, chars = data()
  out = mid(x, cond=cond, cond_chars=chars)
  assert out.logits.shape == (BATCH, 15)
  assert jnp.isfinite(out.logits).all()


def test_mid_differs_from_input_level_concat() -> None:
  """Same weights, different injection depth -> different function."""
  mid = vit(conditioning=cond_cfg()).build(rngs=nnx.Rngs(0))
  full = vit(conditioning=cond_cfg("token_concat")).build(rngs=nnx.Rngs(0))
  nnx.update(mid, nnx.state(full))
  mid.eval()
  full.eval()
  x, cond, chars = data()
  a = mid(x, cond=cond, cond_chars=chars).logits
  b = full(x, cond=cond, cond_chars=chars).logits
  assert not np.allclose(a, b, atol=1e-6)


def test_mid_pilot_content_and_labels_matter() -> None:
  model = vit(conditioning=cond_cfg()).build(rngs=nnx.Rngs(0))
  model.eval()
  x, cond, chars = data()
  base = model(x, cond=cond, cond_chars=chars).logits
  other = model(x, cond=cond.at[:, 0].multiply(-1.0), cond_chars=chars).logits
  relabel = model(x, cond=cond, cond_chars=chars.at[:, 0].set(3)).logits
  assert not np.allclose(base, other, atol=1e-6)
  assert not np.allclose(base, relabel, atol=1e-6)


def test_mid_ignores_masked_reference_content() -> None:
  model = vit(conditioning=cond_cfg()).build(rngs=nnx.Rngs(0))
  model.eval()
  x, cond, chars = data()
  mask = jnp.array([[True, False, False]] * BATCH)
  real = cond[:, :1]
  a_cond = jnp.concatenate([real, jnp.zeros_like(cond[:, 1:])], axis=1)
  b_cond = jnp.concatenate([real, 100.0 * jnp.ones_like(cond[:, 1:])], axis=1)
  a = model(x, cond=a_cond, cond_mask=mask, cond_chars=chars).logits
  b = model(x, cond=b_cond, cond_mask=mask, cond_chars=chars).logits
  np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)

