"""Calibration: is the model's confidence worth anything?

A receiver that is confidently wrong is worse than one that is uncertain, because a confidence
score is only useful if it can be acted on -- to request a retransmission, to weight a soft decoder,
to abstain.  Accuracy says nothing about that, and the legacy evaluation reported nothing else.

Temperature scaling is included because it is nearly free and usually helps a lot.  It is fitted on
the *validation* split and applied to test; fitting it on the data it is then evaluated on would
report a calibration the model does not have.
"""

from __future__ import annotations

import numpy as np

__all__ = [
  "adaptive_expected_calibration_error",
  "brier_score",
  "expected_calibration_error",
  "fit_temperature",
  "negative_log_likelihood",
  "reliability_curve",
]


def negative_log_likelihood(probabilities: np.ndarray, targets: np.ndarray) -> float:
  """Mean ``-log p(true class)``, in nats."""
  picked = probabilities[np.arange(len(targets)), targets]
  return float(-np.mean(np.log(np.maximum(picked, 1e-12))))


def brier_score(probabilities: np.ndarray, targets: np.ndarray) -> float:
  """Multiclass Brier score: mean squared error against the one-hot target.

  A proper scoring rule, so it rewards being both accurate *and* honest about uncertainty; unlike
  ECE it cannot be gamed by a model that spreads its probability mass to look well-calibrated.
  """
  one_hot = np.zeros_like(probabilities)
  one_hot[np.arange(len(targets)), targets] = 1.0
  return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def reliability_curve(
  probabilities: np.ndarray, targets: np.ndarray, *, bins: int = 15, adaptive: bool = False
) -> dict[str, np.ndarray]:
  """Accuracy against confidence, binned.

  Args:
      adaptive: use equal-mass bins instead of equal-width ones.  Worth having: confidences pile
          up near 1.0, so equal-width bins leave most of the range nearly empty and the resulting
          ECE is dominated by a handful of samples in the sparse bins.
  """
  confidence = probabilities.max(axis=1)
  correct = (probabilities.argmax(axis=1) == targets).astype(np.float64)

  if adaptive:
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.quantile(confidence, quantiles)
    edges[0], edges[-1] = 0.0, 1.0 + 1e-9
    edges = np.unique(edges)
  else:
    edges = np.linspace(0.0, 1.0 + 1e-9, bins + 1)

  index = np.clip(np.digitize(confidence, edges[1:-1], right=False), 0, len(edges) - 2)
  counts = np.bincount(index, minlength=len(edges) - 1)
  summed_confidence = np.bincount(index, weights=confidence, minlength=len(edges) - 1)
  summed_correct = np.bincount(index, weights=correct, minlength=len(edges) - 1)

  with np.errstate(divide="ignore", invalid="ignore"):
    mean_confidence = np.where(counts > 0, summed_confidence / counts, 0.0)
    mean_accuracy = np.where(counts > 0, summed_correct / counts, 0.0)

  return {
    "bin_edges": edges,
    "bin_confidence": mean_confidence,
    "bin_accuracy": mean_accuracy,
    "bin_count": counts.astype(np.int64),
  }


def _calibration_error(curve: dict[str, np.ndarray]) -> tuple[float, float]:
  """``(expected, maximum)`` calibration error from a reliability curve."""
  counts = curve["bin_count"]
  total = counts.sum()
  if total == 0:
    raise ValueError("empty reliability curve")
  gaps = np.abs(curve["bin_accuracy"] - curve["bin_confidence"])
  occupied = counts > 0
  expected = float((counts[occupied] / total * gaps[occupied]).sum())
  maximum = float(gaps[occupied].max()) if occupied.any() else 0.0
  return expected, maximum


def expected_calibration_error(
  probabilities: np.ndarray, targets: np.ndarray, *, bins: int = 15
) -> tuple[float, float]:
  """``(ECE, MCE)`` over equal-width confidence bins."""
  return _calibration_error(reliability_curve(probabilities, targets, bins=bins))


def adaptive_expected_calibration_error(
  probabilities: np.ndarray, targets: np.ndarray, *, bins: int = 15
) -> float:
  """ECE over equal-mass bins, which is the fairer estimate when confidence is concentrated."""
  return _calibration_error(reliability_curve(probabilities, targets, bins=bins, adaptive=True))[0]


def fit_temperature(
  logits: np.ndarray,
  targets: np.ndarray,
  *,
  bounds: tuple[float, float] = (0.05, 20.0),
  tolerance: float = 1e-4,
) -> float:
  """The temperature minimising validation NLL.

  A one-parameter, monotone rescaling: it cannot change any prediction, only the confidence
  attached to it, so accuracy is untouched and only calibration moves.  Found by golden-section
  search, since the objective is smooth and unimodal in ``log T`` and one parameter does not
  justify an optimiser dependency.
  """

  def nll(temperature: float) -> float:
    scaled = logits.astype(np.float64) / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    log_partition = np.log(np.exp(scaled).sum(axis=1))
    return float(np.mean(log_partition - scaled[np.arange(len(targets)), targets]))

  golden = (np.sqrt(5.0) - 1.0) / 2.0
  low, high = np.log(bounds[0]), np.log(bounds[1])
  left = high - golden * (high - low)
  right = low + golden * (high - low)
  f_left, f_right = nll(np.exp(left)), nll(np.exp(right))

  while high - low > tolerance:
    if f_left < f_right:
      high, right, f_right = right, left, f_left
      left = high - golden * (high - low)
      f_left = nll(np.exp(left))
    else:
      low, left, f_left = left, right, f_right
      right = low + golden * (high - low)
      f_right = nll(np.exp(right))

  return float(np.exp((low + high) / 2.0))


def calibration_metrics(
  probabilities: np.ndarray, targets: np.ndarray, *, bins: int = 15
) -> dict[str, float]:
  """The scalar calibration metrics, in one call."""
  ece, mce = expected_calibration_error(probabilities, targets, bins=bins)
  return {
    "nll": negative_log_likelihood(probabilities, targets),
    "brier": brier_score(probabilities, targets),
    "ece": ece,
    "mce": mce,
    "adaptive_ece": adaptive_expected_calibration_error(probabilities, targets, bins=bins),
  }
