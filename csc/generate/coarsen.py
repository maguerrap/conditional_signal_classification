"""Detector binning.

**Coarsening produces a genuinely smaller array.**  Pooling and then interpolating back to the
original grid would leave the file the same size and the network seeing the same pixel count, with
only the high frequencies smoothed away -- a blur rather than a coarser sensor, and a "resolution"
experiment that measures something other than resolution.

Binning is the physical model of a detector: a pixel integrates the intensity falling on it.  It
destroys the phase and cannot be undone, so ``sensor_pool`` belongs to the dataset's identity.  A
model that simply wants fewer pixels should coarsen at load time instead, via
``data.array_resolution`` -- the same arithmetic, applied where it can be changed without
regenerating anything.
"""

from __future__ import annotations

import numpy as np

__all__ = ["bin_intensity", "coarsen"]


def coarsen(field: np.ndarray, pool: int) -> np.ndarray:
  """Average ``pool x pool`` blocks of the trailing two axes.

  Args:
    field: array whose last two axes are the transverse grid.
    pool: block size; must divide both trailing axes.

  Returns:
    The same array with its last two dimensions ``pool`` times smaller -- not the same shape.
  """
  if pool == 1:
    return field
  *lead, height, width = field.shape
  if height % pool or width % pool:
    raise ValueError(f"pool {pool} does not divide the {height}x{width} frame")
  reshaped = field.reshape(*lead, height // pool, pool, width // pool, pool)
  return reshaped.mean(axis=(-3, -1))


def bin_intensity(field: np.ndarray, pool: int) -> np.ndarray:
  """Detector response: integrate ``|psi|^2`` over each pixel.

  Intensity rather than field, because a detector is square-law and the phase is not
  observable.  Averaging the complex field first and squaring afterwards would let two
  out-of-phase lobes cancel inside one pixel, which is not what a camera does.

  Args:
    field: complex field, last two axes the transverse grid.
    pool: detector binning factor.

  Returns:
    Real intensity, ``pool`` times smaller in each transverse axis.
  """
  return coarsen(np.abs(field) ** 2, pool)
