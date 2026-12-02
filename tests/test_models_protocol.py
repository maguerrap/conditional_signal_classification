"""Tests for the Batch and ModelOutput pytree containers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from csc.models.protocol import Batch, ModelOutput

# --------------------------------------------------------------------------- batch container


def test_batch_reports_its_shapes() -> None:
  batch = Batch(
    x=jnp.zeros((4, 32, 32, 1)),
    y=jnp.zeros((4,), jnp.int32),
    y_modes=jnp.zeros((4, 4), jnp.int32),
    log_cn2=jnp.zeros((4,)),
    cond=jnp.zeros((4, 3, 32, 32, 1)),
    cond_mask=jnp.ones((4, 3), bool),
  )
  assert batch.batch_size == 4
  assert batch.k_max == 3
  assert batch.has_conditioning is True
  assert batch.image_shape == (32, 32, 1)


def test_batch_without_conditioning() -> None:
  batch = Batch(
    x=jnp.zeros((2, 8, 8, 1)),
    y=jnp.zeros((2,), jnp.int32),
    y_modes=jnp.zeros((2, 4), jnp.int32),
    log_cn2=jnp.zeros((2,)),
  )
  assert batch.has_conditioning is False
  assert batch.k_max == 0


def test_containers_are_pytrees() -> None:
  """Both cross jit boundaries, so they must flatten without losing their structure."""
  output = ModelOutput(logits=jnp.zeros((2, 15)), cn2_pred=jnp.zeros((2,)))
  doubled = jax.tree.map(lambda a: a * 2, output)
  assert isinstance(doubled, ModelOutput)
  assert doubled.logits.shape == (2, 15)
  assert doubled.cn2_pred is not None


def test_model_output_helpers() -> None:
  logits = jnp.array([[0.0, 5.0, 0.0], [7.0, 0.0, 0.0]])
  out = ModelOutput(logits=logits)
  np.testing.assert_array_equal(out.predictions(), [1, 0])
  np.testing.assert_allclose(out.probabilities().sum(axis=-1), 1.0, rtol=1e-6)
  assert out.batch_size == 2
  assert out.num_classes == 3
