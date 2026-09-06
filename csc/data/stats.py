"""Normalisation statistics, computed once over the training split.

Dataset-level statistics are the default because they give one fixed mapping from field to network
input, shared by train, validation and test.  Per-image scaling would instead give each frame its
own mapping, which destroys exactly the absolute-intensity information that scintillation-based
turbulence estimation depends on -- and that is the signal a conditional model is supposed to use.

Statistics are computed at the *target* resolution and before augmentation, matching where
:mod:`csc.data.pipeline` applies the normaliser.  Computing them at full resolution and applying
them after area-averaging would understate the standard deviation, because averaging reduces
variance.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from csc.data.sources import HDF5ShardSource
from csc.data.transforms import resize_area, to_observable

__all__ = ["NormalisationStats", "compute_stats", "stats_key"]


@dataclasses.dataclass(frozen=True)
class NormalisationStats:
  """Mean and standard deviation of the observable over a split."""

  mean: float
  std: float
  n_samples: int
  observable: str
  resolution: int

  def to_dict(self) -> dict[str, float | int | str]:
    return dataclasses.asdict(self)

  @classmethod
  def from_dict(cls, payload: dict) -> NormalisationStats:
    return cls(**payload)


def stats_key(dataset: str, observable: str, resolution: int) -> str:
  """Cache key under which a manifest stores one set of statistics.

  The statistics depend on all three: a different observable has a different scale entirely, and
  area-averaging to a lower resolution changes the standard deviation.
  """
  return f"{dataset}|{observable}|res{resolution}"


def compute_stats(
  source: HDF5ShardSource,
  *,
  observable: str = "intensity",
  resolution: int | None = None,
  max_samples: int = 2048,
  seed: int = 0,
) -> NormalisationStats:
  """Estimate the mean and standard deviation of the observable.

  Args:
      source: the training-split source.  Statistics are computed on train only, then applied
          unchanged to validation and test -- computing them per split would leak the test
          distribution into the mapping.
      observable: which observable to measure; the statistics are meaningless across observables.
      resolution: target resolution, matching where the normaliser sits in the pipeline.
      max_samples: cap on the number of frames read.  A few thousand frames pin down a mean and a
          standard deviation to far better than the precision that matters here, and reading the
          whole dataset to compute two numbers is not a good trade.
      seed: seed for the subsample, so the statistics are reproducible.

  Uses a single pass of sums and sums of squares rather than Welford: the values are
  well-conditioned intensities in a narrow range, and the arrays are small enough that
  accumulating in float64 is exact enough.
  """
  if max_samples < 1:
    raise ValueError(f"max_samples must be >= 1, got {max_samples}")

  total = len(source)
  rng = np.random.default_rng(seed)
  if total <= max_samples:
    indices = np.arange(total)
  else:
    indices = np.sort(rng.choice(total, size=max_samples, replace=False))

  count = 0
  accum = 0.0
  accum_sq = 0.0
  # A memmap-backed source already yields the observable at its packed resolution, so both
  # steps are skipped: deriving again would square an intensity, resizing again would coarsen
  # a second time, and the statistics would describe neither what was packed nor what is trained on.
  prepacked = getattr(source, "observable", None) is not None
  for index in indices:
    field = source[int(index)].field
    image = (field if prepacked else to_observable(field, observable)).astype(np.float64)
    if resolution is not None and not prepacked:
      image = resize_area(image.astype(np.float32), resolution).astype(np.float64)
    accum += float(image.sum())
    accum_sq += float(np.square(image).sum())
    count += image.size

  mean = accum / count
  variance = max(accum_sq / count - mean * mean, 0.0)
  std = float(np.sqrt(variance))

  if std == 0.0:
    raise ValueError(
      "the observable has zero variance over the sampled frames; every frame is identical, "
      "which almost certainly means the wrong dataset or a broken observable"
    )

  return NormalisationStats(
    mean=mean,
    std=std,
    n_samples=len(indices),
    observable=observable,
    resolution=int(resolution or source.resolution),
  )
