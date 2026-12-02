"""Tests for the Perceiver resampler.

``token_concat`` makes the joint sequence ``N * (1 + K)``, so attention costs grow quadratically in
the number of references -- exactly the direction the conditioning ablation wants to explore.  The
resampler compresses the references to a fixed ``M`` latents, so the backbone's cost stops depending
on ``K`` at all.

The property that has to hold structurally, not approximately, is **permutation invariance**: the
references are an unordered set of measurements of the same channel, and any dependence on their
order is capacity spent modelling something that carries no information.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from csc.configs.model import ConditioningConfig
from csc.models.build import build_model, config_class
from csc.models.conditioning.resampler import PerceiverResampler

DIM = 32
LATENTS = 8


def resampler(num_latents: int = LATENTS, depth: int = 2) -> PerceiverResampler:
  r = PerceiverResampler(DIM, num_latents=num_latents, num_heads=4, depth=depth, rngs=nnx.Rngs(0))
  r.eval()
  return r


def context(batch: int = 2, tokens: int = 40, seed: int = 0):
  return jnp.asarray(
    np.random.default_rng(seed).normal(size=(batch, tokens, DIM)), dtype=jnp.float32
  )


# --------------------------------------------------------------------------- compression


def test_it_compresses_to_a_fixed_number_of_latents() -> None:
  assert resampler()(context(tokens=40)).shape == (2, LATENTS, DIM)


@pytest.mark.parametrize("tokens", [10, 40, 100, 400])
def test_the_output_shape_does_not_depend_on_the_reference_count(tokens: int) -> None:
  """**The point of the mechanism.**

  The backbone's sequence length becomes ``N + M``, so doubling K costs a linear cross-attention
  rather than quadrupling the backbone's attention matrices.
  """
  assert resampler()(context(tokens=tokens)).shape == (2, LATENTS, DIM)


def test_more_latents_means_more_capacity() -> None:
  assert resampler(num_latents=4)(context()).shape[1] == 4
  assert resampler(num_latents=32)(context()).shape[1] == 32


# --------------------------------------------------------------------------- invariance


def test_reordering_the_references_changes_nothing() -> None:
  """**Structural, not learned.**

  The latents attend to the union of the reference tokens with no positional encoding across
  them, so a permutation permutes the keys of an attention -- which is the identity.  Hoping a
  model learns to ignore an ordering that carries no information wastes capacity on it.
  """
  model = resampler()
  tokens = context(tokens=40)
  permutation = np.random.default_rng(1).permutation(40)

  np.testing.assert_allclose(
    np.asarray(model(tokens)),
    np.asarray(model(tokens[:, permutation])),
    rtol=1e-5,
    atol=1e-5,
  )


def test_masked_references_are_ignored() -> None:
  """A padded slot must not influence the latents; a zeroed token is an ordinary token."""
  model = resampler()
  real = context(tokens=20, seed=2)
  padding = context(tokens=20, seed=3)

  joined = jnp.concatenate([real, padding], axis=1)
  valid = jnp.concatenate([jnp.ones((2, 20), bool), jnp.zeros((2, 20), bool)], axis=1)

  np.testing.assert_allclose(
    np.asarray(model(joined, valid)), np.asarray(model(real)), rtol=1e-5, atol=1e-5
  )


def test_changing_the_padding_does_not_change_the_latents() -> None:
  model = resampler()
  real = context(tokens=20, seed=2)
  valid = jnp.concatenate([jnp.ones((2, 20), bool), jnp.zeros((2, 20), bool)], axis=1)

  first = model(jnp.concatenate([real, context(tokens=20, seed=4)], axis=1), valid)
  second = model(jnp.concatenate([real, context(tokens=20, seed=5)], axis=1), valid)
  np.testing.assert_allclose(np.asarray(first), np.asarray(second), rtol=1e-5, atol=1e-5)


def test_the_references_actually_matter() -> None:
  """The other half: masking works, and the unmasked content is not being ignored too."""
  model = resampler()
  assert not jnp.allclose(model(context(seed=6)), model(context(seed=7)))


# --------------------------------------------------------------------------- refusals


@pytest.mark.parametrize(
  ("kwargs", "message"),
  [
    ({"num_latents": 0}, "num_latents"),
    ({"depth": 0}, "depth"),
    ({"num_heads": 5}, "divisible"),
  ],
)
def test_impossible_resamplers_are_refused(kwargs: dict, message: str) -> None:
  options = {"num_latents": LATENTS, "num_heads": 4, "depth": 2, **kwargs}
  with pytest.raises(ValueError, match=message):
    PerceiverResampler(DIM, **options, rngs=nnx.Rngs(0))


# --------------------------------------------------------------------------- in the backbone


def vit(mechanism: str, **overrides):
  config = config_class("vit")(
    resolution=64,
    patch_size=16,
    dim=32,
    depth=1,
    num_heads=2,
    register_tokens=1,
    resampler_latents=8,
    conditioning=ConditioningConfig(
      mechanism=mechanism, k_max=4, scope="same_cn2", init_scale=0.05
    ),
    **overrides,
  )
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()
  return model


def test_the_vit_accepts_the_resampled_mechanism() -> None:
  model = vit("token_concat_resampled")
  x = jnp.ones((2, 64, 64, 1))
  assert model(x, cond=jnp.ones((2, 4, 64, 64, 1))).logits.shape == (2, 15)


def test_the_resampled_conditioning_reaches_the_output() -> None:
  model = vit("token_concat_resampled")
  x = jnp.ones((2, 64, 64, 1))
  cond = jnp.ones((2, 4, 64, 64, 1))
  assert not jnp.allclose(model(x, cond=cond).logits, model(x, cond=-cond).logits, atol=1e-6)


def test_it_is_cheaper_than_plain_token_concatenation() -> None:
  """The comparison the mechanism exists to win: sequence length, and so attention cost.

  Sixteen patch tokens per reference and K=4 gives token_concat a 64-token reference block; the
  resampler replaces it with 8 latents whatever K is.
  """
  plain = vit("token_concat")
  resampled = vit("token_concat_resampled")
  x = jnp.ones((2, 64, 64, 1))
  cond = jnp.ones((2, 4, 64, 64, 1))

  # Both run; the difference is what the blocks see, which the parameter count of the resampler
  # does not capture -- so compare the sequence the blocks are handed.
  assert plain(x, cond=cond).logits.shape == resampled(x, cond=cond).logits.shape
  assert resampled.resampler is not None and plain.resampler is None
  assert resampled.resampler.num_latents < 4 * resampled.num_patches
