"""The two learning tasks the same generated data supports.

Symbols are generated as bit patterns over the ``M`` modes -- the companion note's Appendix B.2 --
and that single dataset admits two defensible learning problems:

``classification``
    A softmax over the ``C`` symbols, minimising 0/1 loss, and so optimal for **symbol error rate**.
    This is what the note specifies in Section 4.2.

``multilabel``
    ``M`` sigmoids over the mode bits, minimising Hamming loss, and so optimal for **bit error
    rate**.

These are two problems, not two solutions to one, and the point of the flag is to make the
difference measurable.  What both must share is the *interface*: symbol logits out, so every loss,
metric, checkpoint selector and results file downstream is unchanged.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from csc.alphabet import class_bit_table
from csc.configs.model import TASKS, HeadConfig
from csc.models.build import available_models, build_model, config_class
from csc.models.heads import MultiLabelHead
from csc.models.protocol import Batch
from csc.train.losses import compute_loss, multilabel_bce

NUM_MODES = 4
NUM_CLASSES = 15
RESOLUTION = 64
BATCH = 3

SMALL = {
  "cnn": dict(channels=(8, 16, 32, 64)),
  "shufflenet": dict(
    stem_features=8, stage_features=(16, 32, 64), final_features=64, blocks_per_stage=1
  ),
  "resnet18_gn": dict(
    channels=(16, 32, 64), blocks_per_stage=(1, 1, 1), stem_features=16, norm_groups=8
  ),
  "convnext": dict(channels=(16, 32, 64), blocks_per_stage=(1, 1, 1), stem_patch=2, expansion=2),
  "vit": dict(
    resolution=RESOLUTION, patch_size=16, dim=32, depth=1, num_heads=2, register_tokens=1
  ),
  "funnel_vit": dict(
    resolution=RESOLUTION,
    patch_size=16,
    dim=32,
    blocks_per_stage=(1, 1),
    num_heads=2,
    register_tokens=1,
  ),
  "swin": dict(
    resolution=RESOLUTION,
    patch_size=16,
    dim=24,
    blocks_per_stage=(2,),
    num_heads=(3,),
    window=2,
  ),
  "mixer": dict(resolution=RESOLUTION, patch_size=16, dim=32, depth=2),
  "modal_projection": dict(resolution=RESOLUTION, w0_pixels=8.0, hidden=(16,)),
  "fno": dict(modes_x=4, modes_y=4, width=16, depth=2, norm_groups=4, mlp_hidden=(16,)),
  "vmamba": dict(
    resolution=RESOLUTION, patch_size=16, dim=16, d_state=4, depth=2, mlp_hidden=(16,)
  ),
}


def model_for(name: str, task: str):
  config = config_class(name)(**SMALL[name], head=HeadConfig(task=task))
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()
  return model


def make_batch(seed: int = 0) -> Batch:
  rng = np.random.default_rng(seed)
  y = rng.integers(0, NUM_CLASSES, BATCH).astype(np.int32)
  return Batch(
    x=jnp.asarray(rng.normal(size=(BATCH, RESOLUTION, RESOLUTION, 1)), jnp.float32),
    y=jnp.asarray(y),
    y_modes=jnp.asarray(class_bit_table(NUM_MODES)[y]),
    log_cn2=jnp.full((BATCH,), -9.0, jnp.float32),
  )


# --------------------------------------------------------------------------- the shared interface


@pytest.mark.parametrize("name", available_models())
@pytest.mark.parametrize("task", TASKS)
def test_every_backbone_serves_both_tasks(name: str, task: str) -> None:
  output = model_for(name, task)(make_batch().x)
  assert output.logits.shape == (BATCH, NUM_CLASSES)


@pytest.mark.parametrize("task", TASKS)
def test_both_tasks_emit_symbol_logits(task: str) -> None:
  """**The property that keeps everything downstream task-agnostic.**

  The multilabel head decodes its own bits into symbol logits, so losses, metrics, checkpoint
  selection and the results writer never branch on the task.
  """
  output = model_for("cnn", task)(make_batch().x)
  assert output.logits.shape == (BATCH, NUM_CLASSES)
  assert jnp.isfinite(output.logits).all()


def test_only_the_multilabel_task_emits_mode_logits() -> None:
  assert model_for("cnn", "classification")(make_batch().x).mode_logits is None
  modes = model_for("cnn", "multilabel")(make_batch().x).mode_logits
  assert modes is not None and modes.shape == (BATCH, NUM_MODES)


@pytest.mark.parametrize(
  ("task", "kind"), [("classification", "softmax"), ("multilabel", "multilabel")]
)
def test_the_task_is_recorded_in_the_run_metadata(task: str, kind: str) -> None:
  """Results files carry it, so two runs that optimised different things are distinguishable."""
  assert HeadConfig(task=task).kind == kind


# --------------------------------------------------------------------------- decoding


def test_the_multilabel_decode_never_emits_the_invalid_word() -> None:
  """**The structural difference from an unconstrained per-bit model.**

  The all-zero transmission is not a symbol.  Scoring only the valid code words excludes it by
  construction rather than by hoping the network never predicts it.
  """
  head = MultiLabelHead(8, NUM_MODES, class_bit_table(NUM_MODES), rngs=nnx.Rngs(0))
  # Every mode confidently absent: the decode must still return a valid symbol.
  head.modes.bias[...] = jnp.full((NUM_MODES,), -30.0)
  symbol_logits, mode_logits = head(jnp.zeros((2, 8)))

  assert symbol_logits.shape == (2, NUM_CLASSES)
  assert jnp.isfinite(symbol_logits).all()
  assert (mode_logits < 0).all()


@pytest.mark.parametrize("symbol", range(NUM_CLASSES))
def test_confident_bits_decode_to_their_symbol(symbol: int) -> None:
  """The decode is the sum of per-bit log-probabilities over the valid words, so it must invert."""
  table = class_bit_table(NUM_MODES)
  head = MultiLabelHead(NUM_MODES, NUM_MODES, table, rngs=nnx.Rngs(0))
  head.modes.kernel[...] = jnp.eye(NUM_MODES) * 20.0
  head.modes.bias[...] = jnp.zeros((NUM_MODES,))

  features = jnp.asarray(table[symbol] * 2.0 - 1.0, jnp.float32)[None]
  symbol_logits, _ = head(features)
  assert int(jnp.argmax(symbol_logits, axis=-1)[0]) == symbol


# --------------------------------------------------------------------------- the losses


def test_each_task_reports_its_own_loss_term() -> None:
  """When a run stalls, the first question is which term is responsible."""
  batch = make_batch()
  for task, expected in (("classification", "loss/ce"), ("multilabel", "loss/bce")):
    head = HeadConfig(task=task)
    output = model_for("cnn", task)(batch.x)
    _, terms = compute_loss(output, batch, head=head)
    assert set(terms) == {"loss", expected}


def test_bce_is_zero_for_a_perfect_prediction() -> None:
  targets = jnp.array([[1, 0, 1, 1]])
  assert float(multilabel_bce((targets * 2 - 1) * 30.0, targets)) == pytest.approx(0.0, abs=1e-6)


def test_bce_penalises_every_wrong_bit() -> None:
  targets = jnp.array([[1, 1, 1, 1]])
  one_wrong = jnp.array([[30.0, 30.0, 30.0, -30.0]])
  two_wrong = jnp.array([[30.0, 30.0, -30.0, -30.0]])
  assert float(multilabel_bce(two_wrong, targets)) > float(multilabel_bce(one_wrong, targets))


def test_pos_weight_reweights_the_present_modes() -> None:
  targets = jnp.array([[1, 0, 0, 0]])
  logits = jnp.zeros((1, 4))
  assert float(multilabel_bce(logits, targets, pos_weight=3.0)) > float(
    multilabel_bce(logits, targets)
  )


def test_a_missing_mode_head_is_reported_not_ignored() -> None:
  """The head and the loss are built from one config; if they disagree, say so."""
  from csc.models.protocol import ModelOutput

  output = ModelOutput(logits=jnp.zeros((BATCH, NUM_CLASSES)))
  with pytest.raises(ValueError, match="produced none"):
    compute_loss(output, make_batch(), head=HeadConfig(task="multilabel"))


# --------------------------------------------------------------------------- refusals


def test_an_unknown_task_is_refused() -> None:
  with pytest.raises(ValueError, match="unknown task"):
    HeadConfig(task="regression")


def test_a_nonpositive_pos_weight_is_refused() -> None:
  with pytest.raises(ValueError, match="pos_weight"):
    HeadConfig(pos_weight=0.0)


def test_the_multilabel_head_needs_the_code() -> None:
  """It decodes symbols from bits, so it cannot be built without knowing the alphabet."""
  from csc.models.heads import build_head

  with pytest.raises(ValueError, match="bit table"):
    build_head(HeadConfig(task="multilabel"), 8, NUM_CLASSES, num_modes=4, rngs=nnx.Rngs(0))
