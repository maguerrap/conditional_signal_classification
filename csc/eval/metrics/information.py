"""Mutual information: the classifier as a channel.

``I(Y; Y_hat)`` in bits is the single most informative scalar for an optical-communications reader,
because it is the quantity a link budget is written in.  It answers "how many bits per symbol does
this receiver actually deliver?" -- where accuracy only answers "how often is it exactly right?".

The two come apart in a way that matters.  A receiver that is wrong but *predictably* wrong -- say
it confuses two specific symbols consistently -- still carries information a decoder can recover.
Accuracy cannot see that; mutual information can.

The ceiling for 15 uniform classes is ``log2(15) = 3.907`` bits.
"""

from __future__ import annotations

import numpy as np

from csc.eval.metrics.classification import confusion_matrix

__all__ = [
  "conditional_entropy_bits",
  "entropy_bits",
  "information_metrics",
  "mutual_information_bits",
  "normalized_mutual_information",
]


def _joint(targets: np.ndarray, predictions: np.ndarray, num_classes: int) -> np.ndarray:
  matrix = confusion_matrix(targets, predictions, num_classes).astype(np.float64)
  total = matrix.sum()
  if total == 0:
    raise ValueError("no samples")
  return matrix / total


def entropy_bits(probabilities: np.ndarray) -> float:
  """Shannon entropy of a distribution, in bits."""
  nonzero = probabilities[probabilities > 0]
  return float(-(nonzero * np.log2(nonzero)).sum())


def mutual_information_bits(
  targets: np.ndarray, predictions: np.ndarray, num_classes: int
) -> float:
  """``I(Y; Y_hat)`` in bits, from the empirical joint distribution.

  This is a plug-in estimate and is biased upward on small samples -- with 15x15 cells and a few
  hundred samples the bias is real, so it is worth reading alongside its bootstrap interval
  rather than on its own.
  """
  joint = _joint(targets, predictions, num_classes)
  marginal_true = joint.sum(axis=1)
  marginal_pred = joint.sum(axis=0)
  return float(
    entropy_bits(marginal_true) + entropy_bits(marginal_pred) - entropy_bits(joint.ravel())
  )


def conditional_entropy_bits(
  targets: np.ndarray, predictions: np.ndarray, num_classes: int
) -> float:
  """``H(Y | Y_hat) = H(Y, Y_hat) - H(Y_hat)``: the bits still missing after the receiver speaks.

  Zero for a receiver that pins the symbol down exactly, and equal to ``H(Y)`` for one whose
  output says nothing about the input.  The confusion matrix is indexed ``[true, predicted]``, so
  summing over axis 0 marginalises out the truth and leaves ``P(Y_hat)``.
  """
  joint = _joint(targets, predictions, num_classes)
  return float(entropy_bits(joint.ravel()) - entropy_bits(joint.sum(axis=0)))


def normalized_mutual_information(
  targets: np.ndarray, predictions: np.ndarray, num_classes: int
) -> float:
  """Mutual information as a fraction of the source entropy, in ``[0, 1]``."""
  joint = _joint(targets, predictions, num_classes)
  source = entropy_bits(joint.sum(axis=1))
  if source == 0:
    return 0.0
  return mutual_information_bits(targets, predictions, num_classes) / source


def information_metrics(
  targets: np.ndarray, predictions: np.ndarray, num_classes: int
) -> dict[str, float]:
  """The scalar information-theoretic metrics, in one call."""
  return {
    "mutual_information_bits": mutual_information_bits(targets, predictions, num_classes),
    "normalized_mutual_information": normalized_mutual_information(
      targets, predictions, num_classes
    ),
    "conditional_entropy_bits": conditional_entropy_bits(targets, predictions, num_classes),
    "source_entropy_bits": entropy_bits(_joint(targets, predictions, num_classes).sum(axis=1)),
  }
