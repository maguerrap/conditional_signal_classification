"""Tests for parameter-efficient modulation-only fine-tuning (frozen backbone)."""

import dataclasses
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from csc.configs.base import TrainConfig
from csc.configs.data import DataConfig
from csc.configs.experiment import ExperimentConfig
from csc.configs.model import ConditioningConfig
from csc.models.backbones.resnet import ResNetConfig
from csc.models.build import build_model, is_modulation_param
from csc.train.checkpoint import CheckpointManager


def test_train_config_serialization():
  cfg = TrainConfig(
      num_epochs=None,
      num_steps=1000,
      pretrained_checkpoint="/tmp/ckpt/best",
      freeze_backbone=True,
  )
  d = dataclasses.asdict(cfg)
  assert d["pretrained_checkpoint"] == "/tmp/ckpt/best"
  assert d["freeze_backbone"] is True
  loaded = TrainConfig(**d)
  assert loaded.pretrained_checkpoint == "/tmp/ckpt/best"
  assert loaded.freeze_backbone is True


def test_experiment_config_hash_distinguishes_freeze():
  cond = ConditioningConfig(
      mechanism="film",
      encoder="cnn_deepsets",
      encoder_channels=(8, 16),
      k_max=4,
      embed_dim=64,
  )
  model = ResNetConfig(
      channels=(16, 32),
      blocks_per_stage=(1, 1),
      norm_groups=4,
      conditioning=cond,
  )
  data = DataConfig(dataset="synthetic", val_dataset="synthetic_val")
  c1 = ExperimentConfig(
      name="test",
      model=model,
      data=data,
      train=TrainConfig(num_epochs=None, num_steps=500, freeze_backbone=False),
  )
  c2 = ExperimentConfig(
      name="test",
      model=model,
      data=data,
      train=TrainConfig(num_epochs=None, num_steps=500, freeze_backbone=True),
  )
  assert c1.config_hash != c2.config_hash


def test_strict_backbone_freezing():
  """Verify that optimizer wrt=is_modulation_param strictly freezes backbone weights."""
  cond = ConditioningConfig(
      mechanism="film",
      encoder="cnn_deepsets",
      encoder_channels=(8, 16),
      k_max=4,
      embed_dim=32,
      init_scale=0.0,
  )
  model_cfg = ResNetConfig(
      channels=(16, 32),
      blocks_per_stage=(1, 1),
      norm_groups=4,
      dropout=0.0,
      conditioning=cond,
  )
  model = build_model(model_cfg, rngs=nnx.Rngs(0))

  flat_before = {k: jnp.array(v[...]) for k, v in nnx.to_flat_state(nnx.state(model, nnx.Param))}
  opt = nnx.Optimizer(model, optax.adam(1e-2), wrt=is_modulation_param)

  # Check that wrt filter properly partitions parameters
  mod_params = [k for k, v in flat_before.items() if is_modulation_param(k, v)]
  backbone_params = [k for k, v in flat_before.items() if not is_modulation_param(k, v)]
  assert len(mod_params) > 0, "No modulation parameters found!"
  assert len(backbone_params) > 0, "No backbone parameters found!"

  # Run training step inside nnx.jit
  x = jnp.ones((2, 50, 50, 1), dtype=jnp.float32)
  cond_pilots = jnp.ones((2, 4, 50, 50, 1), dtype=jnp.float32)
  chars = jnp.zeros((2, 4), dtype=jnp.int32)

  out0 = model(x, cond=cond_pilots, cond_chars=chars, train=False).logits
  y = jnp.ones_like(out0) * 10.0

  @nnx.jit
  def step_fn(m, o):
    def loss_fn(model):
      out = model(x, cond=cond_pilots, cond_chars=chars, train=True).logits
      return jnp.mean((out - y) ** 2)

    loss, grads = nnx.value_and_grad(loss_fn)(m)
    o.update(m, grads)
    return loss

  step_fn(model, opt)

  flat_after = {k: v[...] for k, v in nnx.to_flat_state(nnx.state(model, nnx.Param))}

  # Verify backbone is bitwise unchanged
  for k in backbone_params:
    diff = jnp.max(jnp.abs(flat_after[k] - flat_before[k]))
    assert diff == 0.0, f"Backbone parameter {k} changed by {float(diff)}!"

  # Verify modulation parameters were updated
  mod_diffs = [jnp.max(jnp.abs(flat_after[k] - flat_before[k])) for k in mod_params]
  assert any(d > 0.0 for d in mod_diffs), "No modulation parameters were updated!"


def test_partial_checkpoint_restore_and_identity_match():
  """Verify that restoring plain weights into conditioned model matches plain logits at step 0."""
  with tempfile.TemporaryDirectory() as tmpdir:
    ckpt_dir = Path(tmpdir) / "checkpoints"
    manager = CheckpointManager(ckpt_dir)

    plain_cfg = ResNetConfig(
        channels=(16, 32),
        blocks_per_stage=(1, 1),
        norm_groups=4,
        dropout=0.0,
        conditioning=ConditioningConfig(mechanism="none"),
    )
    plain_model = build_model(plain_cfg, rngs=nnx.Rngs(42))

    # Save named best checkpoint
    manager._save_named("best", 100, plain_model, None, {"val/accuracy": 0.85})

    # Build conditioned model with init_scale=0.0
    cond_cfg = ResNetConfig(
        channels=(16, 32),
        blocks_per_stage=(1, 1),
        norm_groups=4,
        dropout=0.0,
        conditioning=ConditioningConfig(
            mechanism="film",
            encoder="cnn_deepsets",
            encoder_channels=(8, 16),
            k_max=4,
            embed_dim=32,
            init_scale=0.0,
        ),
    )
    cond_model = build_model(cond_cfg, rngs=nnx.Rngs(99))

    # Restore plain weights into conditioned model
    manager.restore_named(cond_model, tag="best")

    # Evaluate outputs
    x = jax.random.normal(jax.random.PRNGKey(0), (2, 50, 50, 1))
    pilots = jax.random.normal(jax.random.PRNGKey(1), (2, 4, 50, 50, 1))
    chars = jnp.zeros((2, 4), dtype=jnp.int32)

    logits_plain = plain_model(x, train=False).logits
    logits_cond = cond_model(x, cond=pilots, cond_chars=chars, train=False).logits

    diff = jnp.max(jnp.abs(logits_plain - logits_cond))
    assert diff < 1e-5, f"Step 0 logits differ between plain and identity-conditioned: {float(diff)}"
