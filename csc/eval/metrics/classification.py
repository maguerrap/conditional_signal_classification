"""Core classification metrics.

Two things the legacy evaluation got wrong are fixed structurally here rather than by being careful.

**Accuracy is computed once over all samples**, not as an unweighted mean of per-batch means.  With
1425 test samples at batch 50 the final batch holds 25 and was weighted equally with the 50s -- a
small bias, in a headline number (bug B4).  Every function here takes the whole array.

**The confusion matrix is vectorised.**  The legacy version looped in Python over every test
sample; ``np.bincount`` on the flattened ``(true, predicted)`` index is three orders of magnitude
faster and is what makes a per-turbulence-level confusion matrix cheap enough to compute for every
run (P7).
"""

from __future__ import annotations

import numpy as np

__all__ = [
  "accuracy",
  "balanced_accuracy",
  "cohen_kappa",
  "confusion_matrix",
  "matthews_corrcoef",
  "per_class_scores",
  "row_normalise",
  "top_k_accuracy",
]


def accuracy(targets: np.ndarray, predictions: np.ndarray) -> float:
  """Fraction of correct predictions over the whole array."""
  if targets.shape != predictions.shape:
    raise ValueError(f"shape mismatch: {targets.shape} vs {predictions.shape}")
  if targets.size == 0:
    raise ValueError("cannot compute accuracy over an empty array")
  return float(np.mean(targets == predictions))


def top_k_accuracy(targets: np.ndarray, logits: np.ndarray, k: int = 2) -> float:
  """Fraction of samples whose true class is among the ``k`` highest-scoring.

  Worth reporting for a receiver that can ask for a retransmission, or that feeds a downstream
  decoder able to use a shortlist.
  """
  if k < 1 or k > logits.shape[-1]:
    raise ValueError(f"k must be in [1, {logits.shape[-1]}], got {k}")
  # argpartition is O(N*C) rather than the O(N*C log C) of a full sort.
  top = np.argpartition(-logits, kth=k - 1, axis=-1)[:, :k]
  return float(np.mean((top == targets[:, None]).any(axis=1)))


def confusion_matrix(targets: np.ndarray, predictions: np.ndarray, num_classes: int) -> np.ndarray:
  """``(C, C)`` counts, ``[true, predicted]``.

  Vectorised via ``bincount`` over the flattened pair index -- the loop it replaces was the
  slowest thing in the legacy evaluation.
  """
  if targets.size != predictions.size:
    raise ValueError("targets and predictions differ in length")
  flat = num_classes * targets.astype(np.int64) + predictions.astype(np.int64)
  counts = np.bincount(flat, minlength=num_classes**2)
  return counts.reshape(num_classes, num_classes)


def row_normalise(matrix: np.ndarray) -> np.ndarray:
  """Each row divided by its sum: the per-class recall view.

  Rows with no support stay zero rather than becoming NaN, so the matrix is still plottable when
  a turbulence level happens not to contain every class.
  """
  totals = matrix.sum(axis=1, keepdims=True)
  with np.errstate(divide="ignore", invalid="ignore"):
    return np.where(totals > 0, matrix.astype(np.float64) / totals, 0.0)


def per_class_scores(
  targets: np.ndarray, predictions: np.ndarray, num_classes: int
) -> dict[str, np.ndarray]:
  """Precision, recall, F1 and support for every class.

  A class with no predictions gets precision 0 rather than NaN: "the model never predicted this"
  is a meaningful, plottable answer, and a NaN would silently drop the class from a macro average.
  """
  matrix = confusion_matrix(targets, predictions, num_classes)
  true_positive = np.diag(matrix).astype(np.float64)
  predicted = matrix.sum(axis=0).astype(np.float64)
  actual = matrix.sum(axis=1).astype(np.float64)

  with np.errstate(divide="ignore", invalid="ignore"):
    precision = np.where(predicted > 0, true_positive / predicted, 0.0)
    recall = np.where(actual > 0, true_positive / actual, 0.0)
    denominator = precision + recall
    f1 = np.where(denominator > 0, 2 * precision * recall / denominator, 0.0)

  return {
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "support": actual.astype(np.int64),
  }


def balanced_accuracy(targets: np.ndarray, predictions: np.ndarray, num_classes: int) -> float:
  """Mean per-class recall.

  Equal to accuracy when classes are balanced, which they are here by construction -- so a gap
  between the two means the evaluation set is not what it was assumed to be.
  """
  scores = per_class_scores(targets, predictions, num_classes)
  present = scores["support"] > 0
  if not present.any():
    raise ValueError("no class has any support")
  return float(scores["recall"][present].mean())


def cohen_kappa(targets: np.ndarray, predictions: np.ndarray, num_classes: int) -> float:
  """Agreement corrected for chance.

  With 15 uniform classes chance accuracy is 6.7%, so kappa and accuracy nearly coincide here;
  it is reported because a reader comparing against a different class count needs it.
  """
  matrix = confusion_matrix(targets, predictions, num_classes).astype(np.float64)
  total = matrix.sum()
  if total == 0:
    raise ValueError("empty confusion matrix")
  observed = np.trace(matrix) / total
  expected = float((matrix.sum(axis=0) * matrix.sum(axis=1)).sum()) / (total * total)
  if expected == 1.0:
    return 0.0
  return float((observed - expected) / (1.0 - expected))


def matthews_corrcoef(targets: np.ndarray, predictions: np.ndarray, num_classes: int) -> float:
  """Multiclass Matthews correlation coefficient.

  Bounded in ``[-1, 1]`` and, unlike accuracy, near zero for a model that has learned nothing --
  which makes "is this better than chance?" readable at a glance.
  """
  matrix = confusion_matrix(targets, predictions, num_classes).astype(np.float64)
  total = matrix.sum()
  row = matrix.sum(axis=1)
  column = matrix.sum(axis=0)

  covariance = np.trace(matrix) * total - float(row @ column)
  row_term = total**2 - float(row @ row)
  column_term = total**2 - float(column @ column)
  denominator = np.sqrt(row_term * column_term)
  if denominator == 0:
    return 0.0
  return float(covariance / denominator)


def classification_metrics(
  targets: np.ndarray, predictions: np.ndarray, logits: np.ndarray, num_classes: int
) -> dict[str, float]:
  """The scalar classification metrics, in one call."""
  scores = per_class_scores(targets, predictions, num_classes)
  present = scores["support"] > 0
  weights = scores["support"][present] / scores["support"].sum()
  return {
    "accuracy": accuracy(targets, predictions),
    "balanced_accuracy": balanced_accuracy(targets, predictions, num_classes),
    "top2_accuracy": top_k_accuracy(targets, logits, 2),
    "top3_accuracy": top_k_accuracy(targets, logits, 3),
    "macro_f1": float(scores["f1"][present].mean()),
    "weighted_f1": float((scores["f1"][present] * weights).sum()),
    # For single-label classification with every sample assigned exactly one class, micro-F1
    # is identical to accuracy.  Reported anyway because readers look for it.
    "micro_f1": accuracy(targets, predictions),
    "cohen_kappa": cohen_kappa(targets, predictions, num_classes),
    "matthews_corrcoef": matthews_corrcoef(targets, predictions, num_classes),
  }
