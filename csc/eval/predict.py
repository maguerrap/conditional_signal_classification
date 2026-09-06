"""Running a model over a dataset once, and keeping what came out.

Every metric in :mod:`csc.eval.metrics` is a pure function of the arrays this module produces.  That
separation is the whole design: the model runs once, the logits are materialised, and everything
else -- accuracy, calibration, bit error rate, a bootstrap, a McNemar test against another run --
is arithmetic on numpy.

The legacy code had no such seam, and paid for it twice over.  ``compare_all_models.py`` ran the
full test set to get loss and accuracy; ``compute_confusion_matrices.py`` then ran the *same* test
set again to get the confusion matrix from what were, in the end, the same predictions.  Adding a
metric meant adding a third pass.
"""

from __future__ import annotations

import dataclasses

import numpy as np

__all__ = ["Predictions", "predict_dataset"]


@dataclasses.dataclass
class Predictions:
  """Everything one model produced on one dataset.

  Saved to ``predictions.h5`` so a new metric, a new figure, or a significance test between two
  runs never requires re-running the model.
  """

  logits: np.ndarray  # (N, C) float32
  targets: np.ndarray  # (N,) int
  target_modes: np.ndarray  # (N, M) int
  log_cn2: np.ndarray  # (N,) float32
  shard_id: np.ndarray  # (N,) int
  realization_id: np.ndarray  # (N,) int
  cn2_pred: np.ndarray | None = None  # (N,) float32

  def __len__(self) -> int:
    return int(self.logits.shape[0])

  @property
  def num_classes(self) -> int:
    return int(self.logits.shape[-1])

  @property
  def predictions(self) -> np.ndarray:
    return np.argmax(self.logits, axis=-1)

  @property
  def correct(self) -> np.ndarray:
    return self.predictions == self.targets

  def probabilities(self, temperature: float = 1.0) -> np.ndarray:
    """Softmax of the logits, optionally temperature-scaled.

    Computed in float64 with the max subtracted: the raw logits can be large, and an overflow
    here would silently produce a NaN calibration curve rather than an error.
    """
    scaled = self.logits.astype(np.float64) / temperature
    scaled -= scaled.max(axis=-1, keepdims=True)
    exponentiated = np.exp(scaled)
    return exponentiated / exponentiated.sum(axis=-1, keepdims=True)

  def subset(self, mask: np.ndarray) -> Predictions:
    """The subset selected by a boolean mask, for slicing by turbulence level."""
    return Predictions(
      logits=self.logits[mask],
      targets=self.targets[mask],
      target_modes=self.target_modes[mask],
      log_cn2=self.log_cn2[mask],
      shard_id=self.shard_id[mask],
      realization_id=self.realization_id[mask],
      cn2_pred=None if self.cn2_pred is None else self.cn2_pred[mask],
    )


def predict_dataset(model, pipeline, *, expected: int | None = None) -> Predictions:
  """Run ``model`` over every batch of ``pipeline`` and collect the outputs.

  Args:
      model: anything satisfying the ``Classifier`` protocol.  Put into eval mode by the caller.
      pipeline: a :class:`~csc.data.pipeline.PipelineSpec` yielding ``Batch`` objects.
      expected: the sample count to assert against.  Worth passing: a silently truncated
          evaluation set is a plausible-looking wrong number, and the legacy evaluation averaged
          per-batch means, which quietly under-weighted the short final batch.
  """
  import jax
  import numpy as np

  from csc.train.steps import predict_step

  chunks: dict[str, list[np.ndarray]] = {
    key: []
    for key in (
      "logits",
      "targets",
      "target_modes",
      "log_cn2",
      "shard_id",
      "realization_id",
      "cn2_pred",
    )
  }

  for batch in pipeline:
    output = predict_step(model, batch)
    chunks["logits"].append(np.asarray(jax.device_get(output.logits)))
    chunks["targets"].append(np.asarray(jax.device_get(batch.y)))
    chunks["target_modes"].append(np.asarray(jax.device_get(batch.y_modes)))
    chunks["log_cn2"].append(np.asarray(jax.device_get(batch.log_cn2)))
    chunks["shard_id"].append(
      np.asarray(jax.device_get(batch.shard_id))
      if batch.shard_id is not None
      else np.full(batch.batch_size, -1, np.int32)
    )
    chunks["realization_id"].append(
      np.asarray(jax.device_get(batch.realization_id))
      if batch.realization_id is not None
      else np.full(batch.batch_size, -1, np.int32)
    )
    if output.cn2_pred is not None:
      chunks["cn2_pred"].append(np.asarray(jax.device_get(output.cn2_pred)))

  if not chunks["logits"]:
    raise ValueError("the evaluation pipeline yielded no batches")

  def join(key: str, dtype) -> np.ndarray | None:
    if not chunks[key]:
      return None
    return np.concatenate(chunks[key]).astype(dtype)

  predictions = Predictions(
    logits=join("logits", np.float32),  # type: ignore[arg-type]
    targets=join("targets", np.int32),  # type: ignore[arg-type]
    target_modes=join("target_modes", np.int8),  # type: ignore[arg-type]
    log_cn2=join("log_cn2", np.float32),  # type: ignore[arg-type]
    shard_id=join("shard_id", np.int32),  # type: ignore[arg-type]
    realization_id=join("realization_id", np.int32),  # type: ignore[arg-type]
    cn2_pred=join("cn2_pred", np.float32),
  )

  if expected is not None and len(predictions) != expected:
    raise ValueError(
      f"evaluated {len(predictions)} samples but the dataset holds {expected}. A dropped "
      "final batch silently shrinks the test set; set drop_remainder=False for evaluation."
    )
  return predictions
