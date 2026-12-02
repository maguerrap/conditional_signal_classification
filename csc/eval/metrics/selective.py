"""Selective prediction: what a receiver gains by knowing when to abstain.

A real optical link can request a retransmission.  That makes "accuracy if we answer everything"
the wrong headline on its own -- what matters is the trade-off between how often the receiver
answers and how often it is wrong when it does.  The risk-coverage curve is that trade-off, and
AURC summarises it in one number.

Confidence here is the maximum softmax probability, which is the cheapest useful ranking signal and
needs no extra model.  Predictive entropy is reported alongside it because the two disagree in an
informative way: max-softmax is fooled by a confidently wrong peak, entropy is not.
"""

from __future__ import annotations

import numpy as np

__all__ = [
  "accuracy_at_coverage",
  "area_under_risk_coverage",
  "coverage_at_risk",
  "misclassification_auroc",
  "risk_coverage_curve",
  "selective_metrics",
]


def risk_coverage_curve(correct: np.ndarray, confidence: np.ndarray) -> dict[str, np.ndarray]:
  """Error rate as a function of the fraction of samples answered.

  Samples are ranked by confidence, most confident first; at coverage ``c`` the receiver answers
  the top ``c`` fraction and the risk is its error rate on those.
  """
  if correct.shape != confidence.shape:
    raise ValueError("correct and confidence differ in length")
  if correct.size == 0:
    raise ValueError("cannot build a risk-coverage curve from no samples")

  order = np.argsort(-confidence, kind="stable")
  errors = (~correct.astype(bool))[order].astype(np.float64)
  answered = np.arange(1, len(errors) + 1)
  return {
    "coverage": answered / len(errors),
    "risk": np.cumsum(errors) / answered,
  }


def area_under_risk_coverage(correct: np.ndarray, confidence: np.ndarray) -> float:
  """Mean risk across all coverage levels.  Lower is better."""
  return float(np.mean(risk_coverage_curve(correct, confidence)["risk"]))


def optimal_area_under_risk_coverage(correct: np.ndarray) -> float:
  """AURC of a perfect ranker, which puts every correct prediction first.

  The floor imposed by the model's accuracy alone: subtracting it isolates how good the
  *confidence ordering* is from how good the classifier is.
  """
  return area_under_risk_coverage(correct, correct.astype(np.float64))


def excess_area_under_risk_coverage(correct: np.ndarray, confidence: np.ndarray) -> float:
  """AURC above the best achievable at this accuracy -- a pure measure of ranking quality."""
  return area_under_risk_coverage(correct, confidence) - optimal_area_under_risk_coverage(correct)


def accuracy_at_coverage(correct: np.ndarray, confidence: np.ndarray, coverage: float) -> float:
  """Accuracy on the most confident ``coverage`` fraction."""
  if not 0 < coverage <= 1:
    raise ValueError(f"coverage must be in (0, 1], got {coverage}")
  curve = risk_coverage_curve(correct, confidence)
  index = min(int(np.ceil(coverage * len(curve["risk"]))) - 1, len(curve["risk"]) - 1)
  return float(1.0 - curve["risk"][index])


def coverage_at_risk(correct: np.ndarray, confidence: np.ndarray, risk: float) -> float:
  """The largest fraction the receiver can answer while staying under ``risk``.

  "How much of the traffic can we deliver at a 1% symbol error rate?" is the question this
  answers, and it is closer to a link budget than accuracy is.
  """
  curve = risk_coverage_curve(correct, confidence)
  feasible = curve["risk"] <= risk
  return float(curve["coverage"][feasible].max()) if feasible.any() else 0.0


def misclassification_auroc(correct: np.ndarray, confidence: np.ndarray) -> float:
  """AUROC for separating correct predictions from errors by confidence.

  Computed from the rank-sum identity rather than by sweeping thresholds, so it is exact and
  handles ties correctly -- ties matter here because a saturated softmax produces many.
  """
  correct = correct.astype(bool)
  positives = int(correct.sum())
  negatives = int((~correct).sum())
  if positives == 0 or negatives == 0:
    # Every prediction correct, or none: separation is undefined rather than perfect.
    return float("nan")

  order = np.argsort(confidence, kind="stable")
  ranks = np.empty(len(confidence), dtype=np.float64)
  ranks[order] = np.arange(1, len(confidence) + 1)

  # Average ranks within tied groups, which is what makes this the Mann-Whitney statistic.
  values = confidence[order]
  start = 0
  for end in range(1, len(values) + 1):
    if end == len(values) or values[end] != values[start]:
      ranks[order[start:end]] = ranks[order[start:end]].mean()
      start = end

  rank_sum = ranks[correct].sum()
  return float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def selective_metrics(correct: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
  """The scalar selective-prediction metrics, in one call."""
  confidence = probabilities.max(axis=1)
  entropy = -np.sum(probabilities * np.log(np.maximum(probabilities, 1e-12)), axis=1)

  metrics = {
    "aurc": area_under_risk_coverage(correct, confidence),
    "eaurc": excess_area_under_risk_coverage(correct, confidence),
    "auroc_msp": misclassification_auroc(correct, confidence),
    # Negated: high entropy means low confidence, so it must rank the other way round.
    "auroc_entropy": misclassification_auroc(correct, -entropy),
  }
  for coverage in (0.5, 0.8, 0.9, 0.95):
    metrics[f"accuracy_at_coverage_{int(coverage * 100)}"] = accuracy_at_coverage(
      correct, confidence, coverage
    )
  for risk in (0.01, 0.05):
    metrics[f"coverage_at_risk_{risk:g}"] = coverage_at_risk(correct, confidence, risk)
  return metrics
