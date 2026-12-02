"""Targeted unit tests for FNO and VMamba backbones."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from csc.configs.model import ConditioningConfig
from csc.models.backbones.fno import FNO2D, FNO2DConfig
from csc.models.backbones.vmamba import VMamba, VMambaConfig
from csc.models.build import build_model, parameter_count
from csc.models.protocol import ModelOutput


def test_fno_unconditional_forward():
  config = FNO2DConfig(
    modes_x=8,
    modes_y=8,
    width=32,
    depth=2,
    norm_groups=4,
    dropout=0.0,
  )
  rngs = nnx.Rngs(0)
  model = build_model(config, rngs=rngs)
  model.eval()

  x = jax.random.normal(jax.random.key(1), (2, 50, 50, 1))
  out = model(x)

  assert isinstance(out, ModelOutput)
  assert out.logits.shape == (2, 15)
  assert jnp.isfinite(out.logits).all()
  assert parameter_count(model) > 0


def test_fno_film_identity_at_step_zero():
  cond_cfg = FNO2DConfig(
    modes_x=8,
    modes_y=8,
    width=32,
    depth=2,
    dropout=0.0,
    conditioning=ConditioningConfig(
      mechanism="film",
      k_max=4,
      scope="same_cn2",
      init_scale=0.0,
    ),
  )

  cond_model = build_model(cond_cfg, rngs=nnx.Rngs(42))
  cond_model.eval()

  x = jax.random.normal(jax.random.key(1), (2, 50, 50, 1))
  cond1 = jax.random.normal(jax.random.key(2), (2, 4, 50, 50, 1))
  cond2 = jax.random.normal(jax.random.key(3), (2, 4, 50, 50, 1))

  out1 = cond_model(x, cond=cond1).logits
  out2 = cond_model(x, cond=cond2).logits

  # At init_scale=0.0, FiLM modulation generator is zero-initialized (gamma=0, beta=0),
  # so varying the reference condition cannot alter the backbone outputs.
  np.testing.assert_allclose(out1, out2, atol=1e-5)


def test_fno_gradient_flow():
  config = FNO2DConfig(
    modes_x=8,
    modes_y=8,
    width=32,
    depth=2,
    conditioning=ConditioningConfig(
      mechanism="film",
      k_max=4,
      scope="same_cn2",
      init_scale=0.01,
    ),
  )
  model = build_model(config, rngs=nnx.Rngs(0))
  model.train()

  x = jax.random.normal(jax.random.key(1), (2, 50, 50, 1))
  cond = jax.random.normal(jax.random.key(2), (2, 4, 50, 50, 1))
  target = jnp.array([0, 1])

  def loss_fn(m):
    logits = m(x, cond=cond, train=True).logits
    return jnp.mean(optax_softmax_cross_entropy(logits, target))

  def optax_softmax_cross_entropy(logits, labels):
    one_hot = jax.nn.one_hot(labels, logits.shape[-1])
    return -jnp.sum(one_hot * jax.nn.log_softmax(logits), axis=-1)

  grad = nnx.grad(loss_fn)(model)
  # Check that gradients exist and are finite
  leaves = jax.tree.leaves(nnx.state(grad, nnx.Param))
  assert len(leaves) > 0
  for g in leaves:
    assert jnp.isfinite(g).all()


def test_vmamba_unconditional_forward():
  config = VMambaConfig(
    resolution=50,
    patch_size=5,
    dim=32,
    d_state=8,
    depth=2,
    dropout=0.0,
  )
  rngs = nnx.Rngs(0)
  model = build_model(config, rngs=rngs)
  model.eval()

  x = jax.random.normal(jax.random.key(1), (2, 50, 50, 1))
  out = model(x)

  assert isinstance(out, ModelOutput)
  assert out.logits.shape == (2, 15)
  assert jnp.isfinite(out.logits).all()
  assert parameter_count(model) > 0


def test_vmamba_adaln_zero_identity():
  cond_cfg = VMambaConfig(
    resolution=50,
    patch_size=5,
    dim=32,
    d_state=8,
    depth=2,
    dropout=0.0,
    conditioning=ConditioningConfig(
      mechanism="adaln_zero",
      k_max=4,
      scope="same_cn2",
      init_scale=0.0,
    ),
  )

  cond_model = build_model(cond_cfg, rngs=nnx.Rngs(42))
  cond_model.eval()

  x = jax.random.normal(jax.random.key(1), (2, 50, 50, 1))
  cond1 = jax.random.normal(jax.random.key(2), (2, 4, 50, 50, 1))
  cond2 = jax.random.normal(jax.random.key(3), (2, 4, 50, 50, 1))

  out1 = cond_model(x, cond=cond1).logits
  out2 = cond_model(x, cond=cond2).logits

  # At init_scale=0.0, AdaLN-Zero gates start at 0, so varying condition does not alter output
  np.testing.assert_allclose(out1, out2, atol=1e-5)


def test_vmamba_gradient_flow():
  config = VMambaConfig(
    resolution=50,
    patch_size=5,
    dim=32,
    d_state=8,
    depth=2,
    conditioning=ConditioningConfig(
      mechanism="adaln_zero",
      k_max=4,
      scope="same_cn2",
      init_scale=0.01,
    ),
  )
  model = build_model(config, rngs=nnx.Rngs(0))
  model.train()

  x = jax.random.normal(jax.random.key(1), (2, 50, 50, 1))
  cond = jax.random.normal(jax.random.key(2), (2, 4, 50, 50, 1))
  target = jnp.array([0, 1])

  def loss_fn(m):
    logits = m(x, cond=cond, train=True).logits
    one_hot = jax.nn.one_hot(target, logits.shape[-1])
    return -jnp.mean(jnp.sum(one_hot * jax.nn.log_softmax(logits), axis=-1))

  grad = nnx.grad(loss_fn)(model)
  leaves = jax.tree.leaves(nnx.state(grad, nnx.Param))
  assert len(leaves) > 0
  for g in leaves:
    assert jnp.isfinite(g).all()
