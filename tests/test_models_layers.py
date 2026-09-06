"""Tests for the shared NNX building blocks."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from csc.models.layers.mlp import masked_mean, masked_moments
from csc.models.layers.modulation import AdaLN, AdaLNZeroGates, FiLM

# --------------------------------------------------------------------------- layers


def test_masked_mean_ignores_padding() -> None:
  x = jnp.array([[[1.0, 1.0], [5.0, 5.0], [9.0, 9.0]]])  # (1, 3, 2)
  mask = jnp.array([[True, True, False]])
  np.testing.assert_allclose(masked_mean(x, mask, axis=1), [[3.0, 3.0]])
  np.testing.assert_allclose(masked_mean(x, None, axis=1), [[5.0, 5.0]])


def test_masked_moments_concatenates_three_statistics() -> None:
  x = jnp.array([[[1.0], [3.0], [100.0]]])
  mask = jnp.array([[True, True, False]])
  out = masked_moments(x, mask, axis=1)
  assert out.shape == (1, 3)
  mean, maximum, std = out[0]
  assert float(mean) == pytest.approx(2.0)
  assert float(maximum) == pytest.approx(3.0), "the masked entry must not win the max"
  assert float(std) == pytest.approx(1.0)


def test_film_is_the_identity_at_initialisation() -> None:
  """Zero-initialised generators mean a conditional model starts as its unconditional twin and
  learns its way into using the conditioning, rather than being knocked off course on step 0."""
  film = FiLM(8, 4, rngs=nnx.Rngs(0))
  x = jax.random.normal(jax.random.key(0), (2, 5, 5, 4))
  cond = jax.random.normal(jax.random.key(1), (2, 8))
  np.testing.assert_allclose(film(x, cond), x, rtol=1e-6)


def test_film_init_scale_produces_a_small_perturbation() -> None:
  """The alternative worth ablating: near-identity, but gradient reaches the code immediately."""
  film = FiLM(8, 4, init_scale=0.05, rngs=nnx.Rngs(0))
  x = jax.random.normal(jax.random.key(0), (2, 5, 5, 4))
  cond = jax.random.normal(jax.random.key(1), (2, 8))
  out = film(x, cond)
  assert not jnp.allclose(out, x)
  np.testing.assert_allclose(out, x, atol=0.5 * float(jnp.abs(x).max()))


def test_film_rejects_a_negative_init_scale() -> None:
  with pytest.raises(ValueError, match="init_scale"):
    FiLM(8, 4, init_scale=-1.0, rngs=nnx.Rngs(0))


def test_film_rejects_a_channel_mismatch() -> None:
  film = FiLM(8, 4, rngs=nnx.Rngs(0))
  with pytest.raises(ValueError, match="built for 4 channels"):
    film(jnp.ones((2, 5, 5, 6)), jnp.ones((2, 8)))


def test_adaln_is_the_identity_at_initialisation() -> None:
  adaln = AdaLN(6, 8, rngs=nnx.Rngs(0))
  x = jax.random.normal(jax.random.key(0), (2, 7, 6))
  cond = jax.random.normal(jax.random.key(1), (2, 8))
  np.testing.assert_allclose(adaln(x, cond), adaln.norm(x), rtol=1e-6)


def test_adaln_zero_gates_start_closed() -> None:
  """The residual gates start at zero, so every block is a pass-through at initialisation.  That
  is what makes conditional transformers trainable on a dataset of this size."""
  gates = AdaLNZeroGates(6, 8, rngs=nnx.Rngs(0))
  outputs = gates(jax.random.normal(jax.random.key(0), (2, 8)))
  assert len(outputs) == 6
  for tensor in outputs:
    assert tensor.shape == (2, 1, 6)
    np.testing.assert_allclose(tensor, 0.0, atol=1e-7)
