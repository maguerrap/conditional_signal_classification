"""Correctness tests for ``token_concat`` on the Funnel-ViT (see ``docs/TOKEN_CONCAT.md`` sec. 3)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from csc.configs.model import ConditioningConfig
from csc.models.backbones.funnel_vit import FunnelViTConfig
from csc.models.build import parameter_count

RES, BATCH, K, DIM, NUM_MODES = 40, 2, 4, 32, 4


def funnel(**overrides) -> FunnelViTConfig:
  # 40px / patch 5 = 8x8 grid -> 4x4 -> 2x2 over three stages; odd pooling is covered below.
  base = dict(
    resolution=RES,
    patch_size=5,
    dim=DIM,
    blocks_per_stage=(1, 1, 1),
    num_heads=2,
    register_tokens=2,
    dropout=0.0,
  )
  return FunnelViTConfig(**{**base, **overrides})


def token_concat(**overrides) -> ConditioningConfig:
  base = dict(
    mechanism="token_concat",
    scope="same_realization",
    k_max=K,
    pilot_char_type="index",
    num_modes=NUM_MODES,
  )
  return ConditioningConfig(**{**base, **overrides})


def build(**overrides):
  model = funnel(conditioning=token_concat(), **overrides).build(rngs=nnx.Rngs(0))
  model.eval()
  return model


def data(res: int = RES):
  keys = jax.random.split(jax.random.key(0), 2)
  x = jax.random.normal(keys[0], (BATCH, res, res, 1))
  cond = jax.random.normal(keys[1], (BATCH, K, res, res, 1))
  chars = jnp.array([[0, 1, 2, -1], [3, 2, -1, -1]])
  mask = chars >= 0
  return x, cond, chars, mask


def test_runs_and_returns_logits() -> None:
  model = build()
  x, cond, chars, mask = data()
  out = model(x, cond=cond, cond_chars=chars, cond_mask=mask)
  assert out.logits.shape == (BATCH, 15)
  assert jnp.isfinite(out.logits).all()
  # Dict-packaged conditioning works too.
  out2 = model(x, cond={"cond": cond, "cond_chars": chars, "cond_mask": mask})
  np.testing.assert_allclose(out.logits, out2.logits, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("res", [RES, 45])
def test_valid_pilot_content_matters(res: int) -> None:
  model = build(resolution=res)
  x, cond, chars, mask = data(res)
  a = model(x, cond=cond, cond_chars=chars, cond_mask=mask).logits
  cond_b = cond.at[:, 0].multiply(-3.0)
  b = model(x, cond=cond_b, cond_chars=chars, cond_mask=mask).logits
  assert float(jnp.abs(a - b).max()) > 1e-4


@pytest.mark.parametrize("res", [RES, 45])  # 45px -> 9x9 -> 5x5 -> 3x3 exercises edge padding
def test_masked_pilot_content_does_not_matter(res: int) -> None:
  model = build(resolution=res)
  x, cond, chars, mask = data(res)
  a = model(x, cond=cond, cond_chars=chars, cond_mask=mask).logits
  # Slots 3 (both rows) and 2 (row 1) are masked: overwrite them with junk.
  junk = cond.at[:, 3].set(100.0).at[1, 2].set(-50.0)
  b = model(x, cond=junk, cond_chars=chars, cond_mask=mask).logits
  np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
  # Their labels are irrelevant too.
  chars_b = chars.at[:, 3].set(1).at[1, 2].set(0)
  c = model(x, cond=cond, cond_chars=chars_b, cond_mask=mask).logits
  np.testing.assert_allclose(a, c, rtol=1e-5, atol=1e-5)


def test_valid_pilot_labels_matter() -> None:
  model = build()
  x, cond, chars, mask = data()
  a = model(x, cond=cond, cond_chars=chars, cond_mask=mask).logits
  b = model(x, cond=cond, cond_chars=chars.at[:, 0].set(chars[:, 1]), cond_mask=mask).logits
  assert float(jnp.abs(a - b).max()) > 1e-5


def test_pooled_feature_dimension_matches_plain() -> None:
  plain = funnel().build(rngs=nnx.Rngs(0))
  model = build()
  assert model.norm.scale[...].shape == plain.norm.scale[...].shape == (DIM,)
  # Head input width is unchanged.
  plain_head = jax.tree.map(jnp.shape, nnx.state(plain.head, nnx.Param))
  model_head = jax.tree.map(jnp.shape, nnx.state(model.head, nnx.Param))
  assert plain_head == model_head


def test_only_modality_and_label_embedding_are_added() -> None:
  plain = funnel().build(rngs=nnx.Rngs(0))
  model = build()
  assert parameter_count(model) - parameter_count(plain) == DIM + (NUM_MODES + 1) * DIM
  # Shared patch embedding: identical shapes, single input channel.
  plain_pe = jax.tree.map(jnp.shape, nnx.state(plain.patch_embed, nnx.Param))
  model_pe = jax.tree.map(jnp.shape, nnx.state(model.patch_embed, nnx.Param))
  assert plain_pe == model_pe
  # No pooled set encoder is built.
  assert model.encoder is None
  assert "encoder" not in nnx.state(model, nnx.Param)
  # Modality starts at zero.
  np.testing.assert_array_equal(model.modality[...], 0.0)


def test_label_free_variant_adds_only_modality() -> None:
  plain = funnel().build(rngs=nnx.Rngs(0))
  model = funnel(conditioning=token_concat(pilot_char_type="none")).build(rngs=nnx.Rngs(0))
  assert parameter_count(model) - parameter_count(plain) == DIM


def test_requires_reference_images() -> None:
  model = build()
  x, *_ = data()
  with pytest.raises(ValueError, match="requires reference images"):
    model(x)


def test_sequence_budget() -> None:
  funnel(
    resolution=50, patch_size=5, conditioning=token_concat(k_max=4)
  ).validate_for_input(50, 50)
  with pytest.raises(ValueError, match="attention cost"):
    funnel(resolution=50, patch_size=5, conditioning=token_concat(k_max=8)).validate_for_input(
      50, 50
    )
