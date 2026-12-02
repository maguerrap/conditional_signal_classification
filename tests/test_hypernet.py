"""Tests for LoRA-style conditional weights.

FiLM asks whether a *diagonal* conditional transform is enough; this asks whether the channel needs
off-diagonal structure.  Mode crosstalk is precisely an off-diagonal effect, so the comparison is a
question about the physics rather than about architecture fashion.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from csc.models.conditioning.hypernet import ConditionalLoRA

FEATURES = 16
COND_DIM = 8
RANK = 4


def layer(init_scale: float = 0.05, rank: int = RANK) -> ConditionalLoRA:
  return ConditionalLoRA(FEATURES, COND_DIM, rank=rank, init_scale=init_scale, rngs=nnx.Rngs(0))


def inputs(batch: int = 3):
  rng = np.random.default_rng(0)
  x = jnp.asarray(rng.normal(size=(batch, FEATURES)), dtype=jnp.float32)
  code = jnp.asarray(rng.normal(size=(batch, COND_DIM)), dtype=jnp.float32)
  return x, code


# --------------------------------------------------------------------------- the zero-init contract


def test_zero_init_is_exactly_the_unconditional_map() -> None:
  """**The discipline every mechanism here follows.**

  At ``init_scale=0`` the conditional model must be *numerically identical* to its unconditional
  twin, so a measured benefit is attributable to conditioning and not to the perturbation of
  adding a mechanism.
  """
  x, code = inputs()
  out = layer(init_scale=0.0)(x, code)
  np.testing.assert_array_equal(np.asarray(out), np.asarray(x))


def test_zero_init_is_identical_for_every_code() -> None:
  x, code = inputs()
  lora = layer(init_scale=0.0)
  np.testing.assert_array_equal(np.asarray(lora(x, code)), np.asarray(lora(x, -code)))


# --------------------------------------------------------------------------- the mechanism works


def test_a_positive_init_scale_makes_the_code_matter() -> None:
  """A positive ``init_scale`` must actually change the output.

  It scales the up-projection, not the gate.  Scaling the gate instead would leave the delta
  identically zero at every ``init_scale``, because LoRA's up-projection is zero-initialised --
  an inert mechanism that produces the unconditional result while looking conditional.
  """
  x, code = inputs()
  lora = layer(init_scale=0.05)
  assert not jnp.allclose(lora(x, code), lora(x, -code)), "the code does not affect the output"


def test_the_update_is_a_genuine_function_of_the_code() -> None:
  """Two different codes must give two different maps, not merely a different scalar offset."""
  x, code = inputs(batch=4)
  lora = layer()
  first = np.asarray(lora(x, code))
  second = np.asarray(lora(x, jnp.roll(code, 1, axis=0)))
  per_row = np.abs(first - second).max(axis=1)
  assert (per_row > 0).all(), "some rows were unaffected by changing their code"


def test_the_update_is_low_rank() -> None:
  """The claim in the name: the delta lives in a ``rank``-dimensional subspace, not all of R^F."""
  rng = np.random.default_rng(1)
  x = jnp.asarray(rng.normal(size=(64, FEATURES)), dtype=jnp.float32)
  code = jnp.zeros((64, COND_DIM))
  lora = layer(init_scale=0.05)

  delta = np.asarray(lora(x, code) - x)
  rank = np.linalg.matrix_rank(delta, tol=1e-5)
  assert rank <= RANK, f"the delta spans {rank} dimensions for a rank-{RANK} update"


def test_it_is_not_merely_diagonal() -> None:
  """**What distinguishes it from FiLM.**

  A diagonal transform cannot move energy between features.  If the delta were diagonal this
  mechanism would answer the same question FiLM already answers, and the ablation between them
  would be meaningless.
  """
  lora = layer(init_scale=0.2)
  code = jnp.zeros((FEATURES, COND_DIM))
  basis = jnp.eye(FEATURES)

  jacobian = np.asarray(lora(basis, code) - basis)
  off_diagonal = jacobian - np.diag(np.diag(jacobian))
  assert np.abs(off_diagonal).max() > 1e-6, "the conditional update is diagonal"


def test_gradient_reaches_the_code() -> None:
  """Without this the reference encoder never learns; the mechanism would be decorative."""
  import jax

  x, code = inputs()
  lora = layer(init_scale=0.05)

  def loss(c):
    return jnp.sum(lora(x, c) ** 2)

  gradient = jax.grad(loss)(code)
  assert float(jnp.linalg.norm(gradient)) > 0


# --------------------------------------------------------------------------- refusals


def test_a_rank_above_the_feature_width_is_refused() -> None:
  """A 'low-rank' update that is not low-rank is a dense one with extra steps."""
  with pytest.raises(ValueError, match="exceeds"):
    ConditionalLoRA(8, COND_DIM, rank=16, rngs=nnx.Rngs(0))


def test_a_nonpositive_rank_is_refused() -> None:
  with pytest.raises(ValueError, match="rank must be"):
    ConditionalLoRA(FEATURES, COND_DIM, rank=0, rngs=nnx.Rngs(0))


def test_the_config_validates_the_rank() -> None:
  from csc.configs.model import ConditioningConfig

  with pytest.raises(ValueError, match="lora_rank"):
    ConditioningConfig(mechanism="hypernet_lora", lora_rank=0)
