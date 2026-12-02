"""Tests for collecting a model's predictions over an evaluation dataset.

The pure-numpy half of :class:`Predictions` -- softmax, argmax, masking -- is tested directly,
because every metric in the catalogue is built on it.  The collection loop is tested against a
stub model, so these stay fast and a failure means the loop is wrong rather than the network.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from csc.eval.predict import predict_dataset
from csc.models.protocol import Batch, ModelOutput
from csc.testing.fixtures import fake_predictions

NUM_CLASSES = 15


class StubClassifier(nnx.Module):
  """A model that decodes the label planted in ``x``, so the collection loop is what is tested.

  It has to be a real ``nnx.Module`` because ``predict_step`` is ``nnx.jit``-wrapped, and it is
  called the way the protocol says -- ``model(x, cond=..., train=...)``, never handed the whole
  ``Batch`` -- so a drift in that convention fails here rather than in a backbone.  It holds no
  parameters: the point is ordering, concatenation and the ragged final batch, without a
  network's cost or its noise.
  """

  def __init__(self, *, cn2: bool = False) -> None:
    self.emit_cn2 = cn2

  def __call__(
    self,
    x,
    *,
    cond=None,
    cond_chars=None,
    cond_mask=None,
    cond_scalar=None,
    cond_pool=None,
    cond_index=None,
    train: bool = False,
  ):
    labels = x[:, 0, 0, 0].astype(jnp.int32)
    return ModelOutput(
      logits=jax.nn.one_hot(labels, NUM_CLASSES) * 10.0,
      cn2_pred=jnp.zeros((x.shape[0],), jnp.float32) if self.emit_cn2 else None,
    )


def make_batch(n: int, start: int = 0) -> Batch:
  """A batch whose label is planted in ``x[:, 0, 0, 0]`` for the stub to read back."""
  index = np.arange(start, start + n)
  labels = (index % NUM_CLASSES).astype(np.int32)
  x = np.zeros((n, 8, 8, 1), np.float32)
  x[:, 0, 0, 0] = labels
  return Batch(
    x=x,
    y=labels,
    y_modes=np.zeros((n, 4), np.int8),
    log_cn2=np.full(n, -9.0, np.float32),
    shard_id=np.zeros(n, np.int32),
    realization_id=index.astype(np.int32),
  )


# --------------------------------------------------------------------------- the container


def test_probabilities_are_a_normalised_softmax() -> None:
  probabilities = fake_predictions().probabilities()
  np.testing.assert_allclose(probabilities.sum(axis=-1), 1.0, atol=1e-9)
  assert (probabilities >= 0).all()


def test_probabilities_survive_logits_that_would_overflow_in_float32() -> None:
  """Computed in float64 with the max subtracted; otherwise calibration goes quietly NaN."""
  predictions = fake_predictions()
  predictions.logits = predictions.logits * 200.0
  probabilities = predictions.probabilities()
  assert np.isfinite(probabilities).all()
  np.testing.assert_allclose(probabilities.sum(axis=-1), 1.0, atol=1e-9)


def test_temperature_flattens_without_reordering() -> None:
  """Scaling is a calibration knob, so it must never change which class wins."""
  predictions = fake_predictions()
  hot = predictions.probabilities(temperature=5.0)
  cold = predictions.probabilities(temperature=1.0)
  np.testing.assert_array_equal(hot.argmax(-1), cold.argmax(-1))
  assert hot.max(axis=-1).mean() < cold.max(axis=-1).mean()


def test_correct_agrees_with_argmax() -> None:
  predictions = fake_predictions()
  np.testing.assert_array_equal(
    predictions.correct, predictions.logits.argmax(-1) == predictions.targets
  )


def test_subset_slices_every_field_together(subtests=None) -> None:
  """Metrics are reported per Cn2, so a subset that desynchronised two fields would be silent."""
  predictions = fake_predictions()
  mask = predictions.log_cn2 > -9.0
  subset = predictions.subset(mask)

  assert len(subset) == int(mask.sum())
  for name in ("logits", "targets", "target_modes", "log_cn2", "shard_id", "realization_id"):
    np.testing.assert_array_equal(getattr(subset, name), getattr(predictions, name)[mask])


def test_subset_keeps_optional_fields_optional() -> None:
  predictions = fake_predictions()
  assert predictions.subset(np.ones(len(predictions), bool)).cn2_pred is None


# --------------------------------------------------------------------------- the collection loop


def test_prediction_concatenates_every_batch_in_order() -> None:
  batches = [make_batch(8, 0), make_batch(8, 8), make_batch(3, 16)]
  predictions = predict_dataset(StubClassifier(), batches)

  assert len(predictions) == 19
  np.testing.assert_array_equal(predictions.realization_id, np.arange(19))
  np.testing.assert_array_equal(predictions.predictions, np.arange(19) % NUM_CLASSES)


def test_a_short_final_batch_is_not_dropped() -> None:
  """Averaging per-batch means would under-weight the ragged final batch."""
  predictions = predict_dataset(StubClassifier(), [make_batch(8), make_batch(3, 8)], expected=11)
  assert len(predictions) == 11


def test_a_truncated_evaluation_set_is_an_error_not_a_number() -> None:
  with pytest.raises(ValueError, match="silently shrinks the test set"):
    predict_dataset(StubClassifier(), [make_batch(8)], expected=11)


def test_an_empty_pipeline_is_an_error() -> None:
  with pytest.raises(ValueError, match="yielded no batches"):
    predict_dataset(StubClassifier(), [])


def test_optional_outputs_are_collected_only_when_the_head_emits_them() -> None:
  batches = [make_batch(4)]
  assert predict_dataset(StubClassifier(), batches).cn2_pred is None
  with_cn2 = predict_dataset(StubClassifier(cn2=True), batches)
  assert with_cn2.cn2_pred is not None and with_cn2.cn2_pred.shape == (4,)


def test_missing_provenance_is_filled_rather_than_crashing() -> None:
  """A synthetic or augmented batch may carry no shard id; evaluation should still run."""
  batch = make_batch(4)
  bare = Batch(
    x=batch.x,
    y=batch.y,
    y_modes=batch.y_modes,
    log_cn2=batch.log_cn2,
    shard_id=None,
    realization_id=None,
  )
  predictions = predict_dataset(StubClassifier(), [bare])
  assert (predictions.shard_id == -1).all()
  assert (predictions.realization_id == -1).all()
