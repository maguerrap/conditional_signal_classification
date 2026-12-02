"""Communications metrics: what an optical-link reader actually looks for.

A symbol is a bit pattern over the transmitted modes, so symbol error rate and bit error rate
are both defined and they
say different things.  A symbol error that flips one of four modes costs 1.0 in SER but only 0.25
in BER -- so a receiver whose mistakes are "near misses" looks much better under BER, and that
difference is exactly what a downstream error-correcting code would exploit.

The Hamming distribution of the errors makes that concrete: if most errors flip a single mode, a
per-mode code is worth adding; if they scatter across all four, it is not.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from csc.alphabet import class_bit_table

__all__ = [
  "bit_error_rate",
  "comms_metrics",
  "error_hamming_distribution",
  "mode_marginal_llr",
  "per_mode_auroc",
  "per_mode_bit_error_rate",
  "symbol_error_rate",
]


def symbol_error_rate(targets: np.ndarray, predictions: np.ndarray) -> float:
  """Fraction of symbols decoded incorrectly.  ``1 - accuracy``, under its comms name."""
  return float(np.mean(targets != predictions))


def _bits(indices: np.ndarray, num_modes: int) -> np.ndarray:
  return class_bit_table(num_modes)[indices]


def bit_error_rate(target_modes: np.ndarray, predictions: np.ndarray, num_modes: int = 4) -> float:
  """Fraction of mode-presence bits decoded incorrectly."""
  predicted = _bits(predictions, num_modes)
  return float(np.mean(predicted != target_modes))


def per_mode_bit_error_rate(
  target_modes: np.ndarray, predictions: np.ndarray, num_modes: int = 4
) -> np.ndarray:
  """BER for each mode separately, ``(M,)``.

  The interesting one physically: mode 4 is ``l = 9``, the widest ring, so it meets the aperture
  and the absorbing boundary first.  If any mode degrades faster than the others under turbulence,
  this is where it shows.
  """
  predicted = _bits(predictions, num_modes)
  return (predicted != target_modes).mean(axis=0).astype(np.float64)


def hamming_accuracy(
  target_modes: np.ndarray, predictions: np.ndarray, num_modes: int = 4
) -> float:
  """Mean fraction of bits correct per symbol."""
  return 1.0 - bit_error_rate(target_modes, predictions, num_modes)


def exact_match_ratio(targets: np.ndarray, predictions: np.ndarray) -> float:
  """Fraction of symbols where every bit is right.  Identical to accuracy for a valid code."""
  return float(np.mean(targets == predictions))


def error_hamming_distribution(
  target_modes: np.ndarray, predictions: np.ndarray, num_modes: int = 4
) -> np.ndarray:
  """Counts of errors by how many mode bits they flip, ``(M + 1,)``.

  Index 0 counts correct symbols.  A distribution concentrated at 1 means the model's mistakes
  are near misses and a per-mode error-correcting code would pay off; a flat distribution means
  the errors are unstructured and it would not.
  """
  predicted = _bits(predictions, num_modes)
  distance = (predicted != target_modes).sum(axis=1)
  return np.bincount(distance, minlength=num_modes + 1).astype(np.int64)


def mode_marginal_llr(symbol_logits: np.ndarray, num_modes: int) -> np.ndarray:
  """Per-mode log-likelihood ratios ``(N, M)``, marginalised from the symbol posterior.

  ``LLR_m = log P(bit m set | x) - log P(bit m clear | x)``, each term a log-sum-exp over the
  symbols whose word has that bit in that state.

  This is the soft information an outer error-correcting code consumes, and computing it here
  rather than predicting it directly is the whole reason the per-bit head was removed: these
  marginals come from the joint posterior, so they carry the correlations between modes that
  turbulence actually induces.  A model trained with independent per-bit losses cannot represent
  those correlations, so its LLRs are strictly less informative -- and it can put mass on the
  all-zero word, which is not a transmittable symbol.

  Done in float64 with the row max subtracted; the raw logits can be large, and an overflow would
  silently produce a NaN bit error rate rather than an error.
  """
  table = class_bit_table(num_modes)  # (C, M)
  logits = np.asarray(symbol_logits, dtype=np.float64)
  logits = logits - logits.max(axis=-1, keepdims=True)

  llr = np.empty((logits.shape[0], num_modes), dtype=np.float64)
  for m in range(num_modes):
    present = table[:, m].astype(bool)
    llr[:, m] = logsumexp(logits[:, present], axis=-1) - logsumexp(logits[:, ~present], axis=-1)
  return llr


def per_mode_auroc(target_modes: np.ndarray, mode_scores: np.ndarray) -> np.ndarray:
  """Threshold-free per-mode detection quality, ``(M,)``.

  ``mode_scores`` is anything that ranks samples by how strongly mode ``m`` is present -- in
  practice the marginal LLRs from :func:`mode_marginal_llr`.
  """
  from csc.eval.metrics.selective import misclassification_auroc

  return np.array(
    [
      misclassification_auroc(target_modes[:, m].astype(bool), mode_scores[:, m])
      for m in range(target_modes.shape[1])
    ]
  )


def cn2_at_error_threshold(log_cn2: np.ndarray, error_rate: np.ndarray, threshold: float) -> float:
  """The turbulence strength at which the error rate crosses ``threshold``.

  Interpolated log-linearly, which is the natural scale on both axes.  This is the number that
  turns an accuracy curve into a claim a reviewer can weigh: "this receiver tolerates 3.2x more
  turbulence at a 1% symbol error rate".  ``nan`` when the curve never crosses.
  """
  order = np.argsort(log_cn2)
  x, y = np.asarray(log_cn2)[order], np.asarray(error_rate)[order]
  for i in range(len(x) - 1):
    if (y[i] - threshold) * (y[i + 1] - threshold) <= 0 and y[i] != y[i + 1]:
      fraction = (threshold - y[i]) / (y[i + 1] - y[i])
      return float(10.0 ** (x[i] + fraction * (x[i + 1] - x[i])))
  return float("nan")


def comms_metrics(
  targets: np.ndarray,
  predictions: np.ndarray,
  target_modes: np.ndarray,
  *,
  num_modes: int = 4,
) -> dict[str, float]:
  """The scalar communications metrics, in one call."""
  return {
    "ser": symbol_error_rate(targets, predictions),
    "ber": bit_error_rate(target_modes, predictions, num_modes),
    "hamming_accuracy": hamming_accuracy(target_modes, predictions, num_modes),
    "exact_match_ratio": exact_match_ratio(targets, predictions),
  }
