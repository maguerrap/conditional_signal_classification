"""Writing v2 shards.

One file per ``(split, Cn2)``, which is what lets the loader mix turbulence levels by choosing
files rather than by re-generating anything, and what lets a new turbulence level be added without
touching the existing data.

Everything needed to regenerate the shard is written into it: the medium seed of every sample, the
coefficients actually transmitted, the mode list, the grid and the jitter widths.  A shard whose
provenance lives only in the script that made it is a shard nobody can reproduce in six months.

**On detector binning.**  With ``sensor_pool == 1`` the complex field is stored as the solver
produced it.  With ``sensor_pool > 1`` the shard records what a square-law detector would measure:
the intensity is integrated over each pixel and the *amplitude* is stored, with zero imaginary
part.  That is not a lossy encoding of the field -- it is the honest one.  A camera destroys the
phase, so a binned shard genuinely has none, and ``phase_preserved=False`` is written alongside so
that nothing later reads it as a complex field and believes the zeros.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from csc.generate.coarsen import bin_intensity
from csc.generate.config import GenerateConfig
from csc.utils.hdf5 import write_attrs

__all__ = ["ShardWriter", "detector_response"]


def detector_response(field: np.ndarray, pool: int) -> np.ndarray:
  """What lands on disk for a given detector binning.

  Args:
    field: complex field at the receiver.
    pool: binning factor; 1 stores the field as the solver produced it.

  Returns:
    Complex64.  Binned output carries the amplitude with zero imaginary part, because a
    square-law detector destroys the phase.
  """
  if pool == 1:
    return field.astype(np.complex64)
  return np.sqrt(bin_intensity(field, pool)).astype(np.complex64)


class ShardWriter:
  """Accumulates one shard in memory and writes it once.

  Shards are sized so this is reasonable -- a 500x500 shard of 200 realizations is a few
  gigabytes -- and writing once keeps a partially generated file from ever looking complete to
  the manifest builder.
  """

  def __init__(
    self,
    path: str | Path,
    config: GenerateConfig,
    *,
    split: str,
    cn2: float,
    n_realizations: int,
    seed_start: int,
    num_classes: int,
  ) -> None:
    """Allocate the shard's arrays.

    Args:
      path: destination file.
      config: the run this shard belongs to; supplies resolution, binning and pilot count.
      split: which split the shard belongs to.
      cn2: turbulence level of every sample in it.
      n_realizations: rows to allocate.
      seed_start: first seed of the shard's block, recorded as provenance.
      num_classes: columns to allocate.
    """
    self.path = Path(path)
    self.config = config
    self.split = split
    self.cn2 = cn2
    self.n_realizations = n_realizations
    self.seed_start = seed_start
    self.num_classes = num_classes

    n, res = n_realizations, config.output_resolution
    pilots = config.n_pilots
    self.symbols = np.zeros((n, num_classes, res, res), np.complex64)
    self.pilots = np.zeros((n, num_classes, pilots, res, res), np.complex64)
    self.seeds = np.zeros((n, num_classes), np.int64)
    self.coeffs = np.zeros((n, num_classes, config.num_modes), np.complex64)

  def set(self, row: int, class_index: int, sample) -> None:
    """Store one propagated sample, applying the detector binning.

    Args:
      row: realization index.
      class_index: symbol index within the realization.
      sample: the propagated fields, coefficients and seed.
    """
    pool = self.config.sensor_pool
    self.symbols[row, class_index] = detector_response(sample.symbol, pool)
    if self.config.n_pilots:
      self.pilots[row, class_index] = detector_response(sample.pilots, pool)
    self.seeds[row, class_index] = sample.seed
    self.coeffs[row, class_index] = sample.coefficients

  def write(self) -> Path:
    """Write the whole shard, datasets and provenance together.

    Writing once keeps a partially generated file from ever looking complete to the manifest
    builder, and ``psi_pilot`` is omitted entirely when no pilots were generated.

    Returns:
      The path written.
    """
    n_seeds = self.n_realizations * self.num_classes
    self.path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(self.path, "w") as handle:
      handle.create_dataset("psi_symbol", data=self.symbols, compression="gzip")
      handle.create_dataset("seeds", data=self.seeds)
      handle.create_dataset("coeffs", data=self.coeffs)
      if self.config.n_pilots:
        handle.create_dataset("psi_pilot", data=self.pilots, compression="gzip")
      write_attrs(
        handle,
        {
          "schema_version": 2,
          "cn2": self.cn2,
          "split": self.split,
          "resolution": self.config.output_resolution,
          "sensor_pool": self.config.sensor_pool,
          # One seed per sample, contiguous.  ``plan_shards`` numbers the blocks across
          # the whole dataset, so no two shards -- of any split or turbulence level --
          # can overlap, which is what ``check_seed_disjointness`` verifies on load.
          "seed_start": self.seed_start,
          "seed_end": self.seed_start + n_seeds,
          "n_realizations": self.n_realizations,
          "num_classes": self.num_classes,
          "n_pilots": self.config.n_pilots,
          "modes": [list(mode) for mode in self.config.modes],
          # The alphabet, recorded so the shard is self-describing about what a label
          # means.  Without it a dictionary dataset is indistinguishable from a subset
          # one with a coincidentally equal class count, and the confusion-matrix axes
          # would be wrong in a way nobody would notice.
          "alphabet_kind": self.config.symbols.kind,
          "class_labels": list(self.config.symbols.names),
          "class_coefficients": np.stack(
            [np.concatenate([row.real, row.imag]) for row in self.config.symbols.coefficients]
          ).tolist(),
          "coeff_amp_sigma": self.config.coeff_amp_sigma,
          "coeff_phase_sigma": self.config.coeff_phase_sigma,
          "phase_preserved": self.config.sensor_pool == 1,
          "sim_resolution": self.config.resolution,
          "dx": self.config.dx,
          "dz": self.config.dz,
          "nz": self.config.nz,
          "wavelength": self.config.wavelength,
          "n0": self.config.n0,
          "path_length": self.config.path_length,
          "w0": self.config.beam.w0,
          "power": self.config.beam.power,
          "L0": self.config.turbulence.L0,
          "l0": self.config.turbulence.l0,
          "synthetic": False,
        },
      )
    return self.path
