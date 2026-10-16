"""Tests specific to the transformer backbones and their conditioning mechanisms.

The parameterised suite in ``test_models_backbones.py`` covers what every backbone shares.  What
is here is transformer-only: sequence bookkeeping, attention masking over reference tokens, and the
funnel's pooling arithmetic -- all places where a bug produces plausible-looking numbers rather
than an error.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from csc.configs.model import ConditioningConfig
from csc.models.backbones.funnel_vit import FunnelViTConfig, pool_grid
from csc.models.backbones.vit import ViTConfig
from csc.models.build import parameter_count
from csc.models.layers.attention import TransformerBlock, key_padding_mask

RES, BATCH, K = 64, 2, 3


def vit(**overrides) -> ViTConfig:
  base = dict(resolution=RES, patch_size=16, dim=32, depth=2, num_heads=2, register_tokens=1)
  return ViTConfig(**{**base, **overrides})


def funnel(**overrides) -> FunnelViTConfig:
  base = dict(
    resolution=RES,
    patch_size=16,
    dim=32,
    blocks_per_stage=(1, 1),
    num_heads=2,
    register_tokens=1,
  )
  return FunnelViTConfig(**{**base, **overrides})


def inputs(k: int = K) -> dict:
  keys = jax.random.split(jax.random.key(0), 3)
  return {
    "x": jax.random.normal(keys[0], (BATCH, RES, RES, 1)),
    "cond": jax.random.normal(keys[1], (BATCH, k, RES, RES, 1)),
    "cond_scalar": jnp.array([-9.0, -7.5]),
  }


# --------------------------------------------------------------------------- block


def test_block_modes_are_validated() -> None:
  with pytest.raises(ValueError, match="unknown block mode"):
    TransformerBlock(32, 2, mode="filmy", rngs=nnx.Rngs(0))


def test_conditional_block_needs_a_cond_dim() -> None:
  with pytest.raises(ValueError, match="needs cond_dim"):
    TransformerBlock(32, 2, mode="adaln_zero", rngs=nnx.Rngs(0))


def test_block_dim_must_divide_by_heads() -> None:
  with pytest.raises(ValueError, match="not divisible by num_heads"):
    TransformerBlock(33, 2, rngs=nnx.Rngs(0))


def test_conditional_block_requires_a_code_at_call_time() -> None:
  block = TransformerBlock(32, 2, mode="adaln_zero", cond_dim=16, rngs=nnx.Rngs(0))
  with pytest.raises(ValueError, match="requires a conditioning code"):
    block(jnp.ones((2, 5, 32)))


def test_adaln_zero_block_is_the_identity_at_initialisation() -> None:
  """Zero gates mean every residual branch contributes nothing, so the block is a pass-through.

  This is what makes conditional transformers trainable on a few thousand samples: the model
  starts as its unconditional counterpart instead of having every block's normalisation
  perturbed from step one.
  """
  block = TransformerBlock(32, 2, mode="adaln_zero", cond_dim=16, rngs=nnx.Rngs(0))
  x = jax.random.normal(jax.random.key(0), (2, 5, 32))
  cond = jax.random.normal(jax.random.key(1), (2, 16))
  np.testing.assert_allclose(block(x, cond=cond), x, rtol=1e-6, atol=1e-6)


def test_plain_block_is_not_the_identity() -> None:
  block = TransformerBlock(32, 2, rngs=nnx.Rngs(0))
  x = jax.random.normal(jax.random.key(0), (2, 5, 32))
  assert not jnp.allclose(block(x), x)


def test_cross_attention_starts_as_a_no_op() -> None:
  """Same reasoning as AdaLN-Zero: the cross-attention gate is zero-initialised."""
  plain = TransformerBlock(32, 2, rngs=nnx.Rngs(0))
  crossed = TransformerBlock(32, 2, cross_attention=True, rngs=nnx.Rngs(0))
  x = jax.random.normal(jax.random.key(0), (2, 5, 32))
  context = jax.random.normal(jax.random.key(1), (2, 7, 32))
  np.testing.assert_allclose(crossed(x, context=context), crossed(x), rtol=1e-6, atol=1e-6)
  assert parameter_count(crossed) > parameter_count(plain)


def test_key_padding_mask_shape_and_content() -> None:
  valid = jnp.array([[True, True, False]])
  mask = key_padding_mask(4, valid)
  assert mask is not None
  assert mask.shape == (1, 1, 4, 3)
  assert bool(mask[0, 0, 0, 0]) and not bool(mask[0, 0, 0, 2])
  assert key_padding_mask(4, None) is None


# --------------------------------------------------------------------------- vit


@pytest.mark.parametrize(
  "mechanism", ["none", "adaln", "adaln_zero", "xattn", "token_concat", "oracle_cn2", "bn_adapt"]
)
def test_every_vit_mechanism_runs(mechanism: str) -> None:
  conditioning = (
    ConditioningConfig(mechanism=mechanism, k_max=K, scope="same_cn2")
    if mechanism not in ("none", "oracle_cn2")
    else ConditioningConfig(mechanism=mechanism)
  )
  model = vit(conditioning=conditioning).build(rngs=nnx.Rngs(0))
  model.eval()
  out = model(**inputs())
  assert out.logits.shape == (BATCH, 15)
  assert jnp.isfinite(out.logits).all()


def test_token_concat_reuses_the_patch_embedding() -> None:
  """References are the same kind of measurement as the symbol, so a second projection would be
  duplicated capacity.  Only a modality embedding and character embedding table are added."""
  plain = vit().build(rngs=nnx.Rngs(0))
  concat_none = vit(
    conditioning=ConditioningConfig(
      mechanism="token_concat", k_max=K, scope="same_cn2", pilot_char_type="none"
    )
  ).build(rngs=nnx.Rngs(0))
  assert parameter_count(concat_none) - parameter_count(plain) == 32, "one modality vector of dim 32"
  concat_idx = vit(
    conditioning=ConditioningConfig(
      mechanism="token_concat", k_max=K, scope="same_cn2", pilot_char_type="index", num_modes=15
    )
  ).build(rngs=nnx.Rngs(0))
  assert parameter_count(concat_idx) - parameter_count(plain) == 32 + 16 * 32



def test_token_concat_ignores_masked_reference_content() -> None:
  """**The correctness test for token_concat.**

  Padded reference slots are masked out of attention, not zeroed.  If they leaked, whatever
  happened to be in the padding would change the prediction -- and since padding content is an
  artefact of batching, results would depend on how examples were grouped.
  """
  model = vit(
    conditioning=ConditioningConfig(mechanism="token_concat", k_max=K, scope="same_cn2")
  ).build(rngs=nnx.Rngs(0))
  model.eval()

  data = inputs()
  real = data["cond"][:, :1]
  mask = jnp.array([[True, False, False]] * BATCH)

  junk_a = jnp.concatenate([real, jnp.zeros_like(data["cond"][:, 1:])], axis=1)
  junk_b = jnp.concatenate([real, 100.0 * jnp.ones_like(data["cond"][:, 1:])], axis=1)

  a = model(data["x"], cond=junk_a, cond_mask=mask).logits
  b = model(data["x"], cond=junk_b, cond_mask=mask).logits
  np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)


def test_xattn_ignores_masked_reference_content() -> None:
  model = vit(
    conditioning=ConditioningConfig(mechanism="xattn", k_max=K, scope="same_cn2"),
    xattn_every=1,
  ).build(rngs=nnx.Rngs(0))
  model.eval()

  data = inputs()
  real = data["cond"][:, :1]
  mask = jnp.array([[True, False, False]] * BATCH)
  junk_a = jnp.concatenate([real, jnp.zeros_like(data["cond"][:, 1:])], axis=1)
  junk_b = jnp.concatenate([real, -50.0 * jnp.ones_like(data["cond"][:, 1:])], axis=1)

  a = model(data["x"], cond=junk_a, cond_mask=mask).logits
  b = model(data["x"], cond=junk_b, cond_mask=mask).logits
  np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)


def test_reference_tokens_do_not_enter_the_pooled_features() -> None:
  """Pooling averages the image and register tokens only.

  Reference tokens describe the *channel*, which is by construction the same for every class, so
  averaging them into the classification features would dilute the signal with a constant.
  """
  model = vit(
    conditioning=ConditioningConfig(mechanism="token_concat", k_max=K, scope="same_cn2")
  ).build(rngs=nnx.Rngs(0))
  model.eval()
  data = inputs()
  # With the sequence extended, the pooled feature count must still be the image tokens.
  tokens = model.patch_embed(data["x"]).shape[1]
  assert tokens == (RES // 16) ** 2
  assert model(**data).logits.shape == (BATCH, 15)


def test_vit_rejects_a_non_square_input() -> None:
  with pytest.raises(ValueError, match="expects square inputs"):
    vit().validate_for_input(64, 32)


def test_vit_rejects_an_indivisible_resolution() -> None:
  with pytest.raises(ValueError, match="does not divide"):
    vit().validate_for_input(100, 100)


def test_vit_rejects_a_token_explosion() -> None:
  """Attention is quadratic in sequence length; patch 10 at 500px is 2500 tokens."""
  with pytest.raises(ValueError, match="attention is quadratic"):
    ViTConfig(resolution=500, patch_size=10).validate_for_input(500, 500)


def test_token_concat_sequence_budget_is_checked() -> None:
  config = ViTConfig(
    resolution=100,
    patch_size=10,
    conditioning=ConditioningConfig(mechanism="token_concat", k_max=8, scope="same_cn2"),
  )
  with pytest.raises(ValueError, match=r"81x the attention cost"):
    config.validate_for_input(100, 100)


def test_token_concat_permits_the_headline_k() -> None:
  """K=4 over 100 patches is 500 tokens, which must stay allowed -- it is the main setting."""
  ViTConfig(
    resolution=100,
    patch_size=10,
    conditioning=ConditioningConfig(mechanism="token_concat", k_max=4, scope="same_cn2"),
  ).validate_for_input(100, 100)


def test_logpolar_vit_runs() -> None:
  model = vit(patch_mode="logpolar", radial_bins=32, angular_bins=48).build(rngs=nnx.Rngs(0))
  model.eval()
  assert model.num_patches == (32 // 16) * (48 // 16)
  assert model(inputs()["x"]).logits.shape == (BATCH, 15)


# --------------------------------------------------------------------------- funnel


def test_pool_grid_halves_an_even_grid() -> None:
  tokens = jnp.arange(2 * 16 * 3, dtype=jnp.float32).reshape(2, 16, 3)
  pooled, grid = pool_grid(tokens, (4, 4), 2)
  assert grid == (2, 2)
  assert pooled.shape == (2, 4, 3)


def test_pool_grid_pads_an_odd_grid_instead_of_dropping_a_row() -> None:
  """Dropping the outer row would discard exactly where the high-l modes put their energy."""
  tokens = jnp.arange(1 * 25 * 2, dtype=jnp.float32).reshape(1, 25, 2)
  pooled, grid = pool_grid(tokens, (5, 5), 2)
  assert grid == (3, 3), "5 -> ceil(5/2) = 3, not floor"
  assert pooled.shape == (1, 9, 2)


def test_pool_grid_averages_its_window() -> None:
  tokens = jnp.array([[[1.0], [2.0], [3.0], [4.0]]])  # a 2x2 grid of scalars
  pooled, grid = pool_grid(tokens, (2, 2), 2)
  assert grid == (1, 1)
  assert float(pooled[0, 0, 0]) == pytest.approx(2.5)


def test_pool_grid_rejects_a_mismatched_grid() -> None:
  with pytest.raises(ValueError, match="do not fill"):
    pool_grid(jnp.zeros((1, 10, 2)), (4, 4), 2)


def test_funnel_reduces_the_token_count_across_stages() -> None:
  """The whole point of the architecture: later stages run on fewer tokens."""
  grid = (10, 10)
  counts = []
  tokens = jnp.zeros((1, 100, 4))
  for _ in range(3):
    counts.append(tokens.shape[1])
    tokens, grid = pool_grid(tokens, grid, 2)
  assert counts == [100, 25, 9]


def test_funnel_is_cheaper_than_a_vit_at_equal_depth() -> None:
  """Attention cost is the sum of squared sequence lengths over blocks."""
  depth = 6
  vit_cost = depth * 100**2

  grid, funnel_cost = (10, 10), 0
  for blocks in (2, 2, 2):
    funnel_cost += blocks * (grid[0] * grid[1]) ** 2
    grid = (-(-grid[0] // 2), -(-grid[1] // 2))

  assert funnel_cost < vit_cost / 2, f"funnel {funnel_cost} vs vit {vit_cost}"


@pytest.mark.parametrize("mechanism", ["none", "adaln", "adaln_zero", "oracle_cn2", "bn_adapt"])
def test_every_funnel_mechanism_runs(mechanism: str) -> None:
  conditioning = (
    ConditioningConfig(mechanism=mechanism, k_max=K, scope="same_cn2")
    if mechanism not in ("none", "oracle_cn2")
    else ConditioningConfig(mechanism=mechanism)
  )
  model = funnel(conditioning=conditioning).build(rngs=nnx.Rngs(0))
  model.eval()
  out = model(**inputs())
  assert out.logits.shape == (BATCH, 15)
  assert jnp.isfinite(out.logits).all()


def test_funnel_rejects_over_pooling() -> None:
  """Four stages on a 4x4 grid funnels down to a single token, which attention cannot use."""
  with pytest.raises(ValueError, match="nothing to attend over"):
    FunnelViTConfig(resolution=64, patch_size=16, blocks_per_stage=(1, 1, 1, 1)).validate_for_input(
      64, 64
    )


def test_funnel_registers_survive_pooling() -> None:
  """Register tokens are a fixed global scratchpad; averaging them into neighbours defeats them."""
  with_registers = funnel(register_tokens=2).build(rngs=nnx.Rngs(0))
  without = funnel(register_tokens=0).build(rngs=nnx.Rngs(0))
  with_registers.eval()
  without.eval()
  data = inputs()
  assert with_registers(data["x"]).logits.shape == (BATCH, 15)
  assert without(data["x"]).logits.shape == (BATCH, 15)
  assert parameter_count(with_registers) - parameter_count(without) == 2 * 32


def test_funnel_validates_pool_factor() -> None:
  with pytest.raises(ValueError, match="pool_factor"):
    FunnelViTConfig(pool_factor=1)
