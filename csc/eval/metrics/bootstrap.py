"""Uncertainty on the numbers, and significance between them.

A single accuracy figure with no interval invites reading a 1% difference as real when the test set
only supports 3%.  Every scalar this package reports carries a bootstrap interval for that reason,
and model pairs are compared with McNemar's test rather than by eyeballing two point estimates.

McNemar is the right test here because the two models are scored on the *same* samples.  An
unpaired comparison throws that pairing away and is far less sensitive -- and the pairing costs
nothing, since ``predictions.h5`` stores per-sample correctness for every run.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np

__all__ = ["ConfidenceInterval", "bootstrap_ci", "mcnemar_test"]


@dataclasses.dataclass(frozen=True)
class ConfidenceInterval:
  """A point estimate with a percentile interval."""

  value: float
  low: float
  high: float
  n_bootstrap: int

  def to_dict(self) -> dict[str, float | int]:
    return dataclasses.asdict(self)

  def __str__(self) -> str:
    return f"{self.value:.4f} [{self.low:.4f}, {self.high:.4f}]"


def bootstrap_ci(
  statistic: Callable[[np.ndarray], float],
  n_samples: int,
  *,
  n_bootstrap: int = 1000,
  confidence: float = 0.95,
  seed: int = 0,
  stratify: np.ndarray | None = None,
) -> ConfidenceInterval:
  """A percentile bootstrap interval for any statistic of the sample indices.

  Args:
      statistic: takes an index array and returns the metric on that resample.  Passing indices
          rather than data means one implementation covers every metric, including ones like the
          confusion matrix that are not a mean over samples.
      stratify: class labels.  Resampling *within* each class preserves the class balance, which
          matters here because the evaluation set is balanced by construction -- an unstratified
          bootstrap would add variance the real test set does not have.

          One consequence is worth expecting rather than debugging: if every class happens to be
          either wholly correct or wholly wrong -- which a barely-trained model on a small set
          reaches easily -- then no within-class resample can change the accuracy and the
          interval collapses to a point.  That is the honest answer under the fixed class counts
          the test set actually has, not a degenerate bootstrap.
  """
  if n_bootstrap < 1:
    raise ValueError("n_bootstrap must be >= 1")
  if not 0 < confidence < 1:
    raise ValueError(f"confidence must be in (0, 1), got {confidence}")

  rng = np.random.default_rng(seed)
  indices = np.arange(n_samples)
  point = float(statistic(indices))

  if stratify is not None:
    groups = [np.flatnonzero(stratify == value) for value in np.unique(stratify)]
  else:
    groups = [indices]

  values = np.empty(n_bootstrap, dtype=np.float64)
  for i in range(n_bootstrap):
    resample = np.concatenate(
      [rng.choice(group, size=len(group), replace=True) for group in groups]
    )
    values[i] = statistic(resample)

  finite = values[np.isfinite(values)]
  if finite.size == 0:
    return ConfidenceInterval(point, float("nan"), float("nan"), n_bootstrap)

  alpha = (1.0 - confidence) / 2.0
  low, high = np.quantile(finite, [alpha, 1.0 - alpha])
  return ConfidenceInterval(point, float(low), float(high), n_bootstrap)


@dataclasses.dataclass(frozen=True)
class McNemarResult:
  """The outcome of a paired comparison between two models."""

  #: Samples the first model got right and the second wrong.
  only_first: int
  #: Samples the second got right and the first wrong.
  only_second: int
  statistic: float
  p_value: float

  @property
  def n_discordant(self) -> int:
    return self.only_first + self.only_second

  def to_dict(self) -> dict[str, float | int]:
    return dataclasses.asdict(self)


def mcnemar_test(
  correct_a: np.ndarray, correct_b: np.ndarray, *, exact: bool | None = None
) -> McNemarResult:
  """Paired significance test between two models scored on the same samples.

  Only the *discordant* pairs carry information: samples both models got right, or both got
  wrong, say nothing about which is better.  Under the null the discordant pairs split evenly,
  so the test is a binomial on ``only_first`` out of ``n_discordant``.

  Args:
      exact: use the exact binomial rather than the chi-square approximation.  Defaults to exact
          when there are fewer than 25 discordant pairs, where the approximation is unreliable --
          and with a few hundred test samples and two similar models, that is a real possibility.
  """
  correct_a = np.asarray(correct_a, dtype=bool)
  correct_b = np.asarray(correct_b, dtype=bool)
  if correct_a.shape != correct_b.shape:
    raise ValueError(
      f"the two models must be scored on the same samples, got {correct_a.shape} "
      f"and {correct_b.shape}"
    )

  only_first = int(np.sum(correct_a & ~correct_b))
  only_second = int(np.sum(~correct_a & correct_b))
  discordant = only_first + only_second

  if discordant == 0:
    # The two models agree everywhere; there is nothing to distinguish them.
    return McNemarResult(only_first, only_second, 0.0, 1.0)

  if exact is None:
    exact = discordant < 25

  if exact:
    from scipy import stats

    p_value = float(min(1.0, 2.0 * stats.binom.cdf(min(only_first, only_second), discordant, 0.5)))
    statistic = float(min(only_first, only_second))
  else:
    from scipy import stats

    # Continuity-corrected chi-square with one degree of freedom.
    statistic = float((abs(only_first - only_second) - 1) ** 2 / discordant)
    p_value = float(stats.chi2.sf(statistic, df=1))

  return McNemarResult(only_first, only_second, statistic, p_value)
