"""Writing v2 shards.

One file per ``(split, Cn2)``, which is what lets the loader mix turbulence levels by choosing
files rather than by re-generating anything, and what lets a new turbulence level be added without
touching the existing data.

Everything needed to regenerate the shard is written into it: the medium seed of every sample, the
coefficients actually transmitted, the mode list, the grid and the jitter widths.  A shard whose
provenance lives only in the script that made it is a shard nobody can reproduce in six months.

**On compression.**  Nothing is compressed by default, because on this data compression is
almost pure cost.  A propagated speckle field is high-entropy: gzip measures 1.08x on it while
writing at 46 MB/s, against 6 GB/s uncompressed.  That is 135x slower to save 7% -- and the cost
lands on the generator's critical path, where sixteen concurrent shard writers contend for CPU
while their GPUs idle.  ``compression="gzip"`` is still available for anyone who wants the 7%.

**On streaming.**  Rows are written as they are produced, into a ``.partial`` file that is renamed
into place only when the shard is complete.  Accumulating the whole shard in memory first cost a
6 GB resident array for a 200-realization study shard and serialised the entire write after the
last solve; streaming overlaps the write with the propagation and keeps peak memory at one row.
The rename is atomic, so the invariant that mattered survives: a file named ``*.h5`` is a finished
shard, and a crash leaves ``*.h5.partial``, which no glob picks up.

**On detector binning.**  With ``sensor_pool == 1`` the complex field is stored as the solver
produced it.  With ``sensor_pool > 1`` the shard records what a square-law detector would measure:
the intensity is integrated over each pixel and the *amplitude* is stored, with zero imaginary
part.  That is not a lossy encoding of the field -- it is the honest one.  A camera destroys the
phase, so a binned shard genuinely has none, and ``phase_preserved=False`` is written alongside so
that nothing later reads it as a complex field and believes the zeros.
"""

from __future__ import annotations

import os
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
  """Streams one shard to disk, renaming it into place when it is complete.

  Attributes:
    path: the final destination; only ever created by an atomic rename.
    config: the run this shard belongs to.
    split: which split the shard belongs to.
    cn2: turbulence level of every sample in it.
    n_realizations: rows.
    seed_start: first seed of the shard's block.
    num_classes: columns.
    compression: HDF5 filter for the field arrays, or ``None`` for none.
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
    compression: str | None = None,
  ) -> None:
    """Create the shard's datasets and write its provenance.

    Everything but the fields is known here, so the attributes go down immediately: a shard that
    dies mid-generation then leaves a ``.partial`` file that still says what it was trying to be.

    Args:
      path: destination file.  Written as ``<path>.partial`` until :meth:`write` renames it.
      config: the run this shard belongs to; supplies resolution, binning and pilot count.
      split: which split the shard belongs to.
      cn2: turbulence level of every sample in it.
      n_realizations: rows to allocate.
      seed_start: first seed of the shard's block, recorded as provenance.
      num_classes: columns to allocate.
      compression: HDF5 filter for ``psi_symbol`` and ``psi_pilot``.  ``None`` -- the default --
        writes contiguously, which is two orders of magnitude faster and costs 7% of the space.
    """
    self.path = Path(path)
    self.config = config
    self.split = split
    self.cn2 = cn2
    self.n_realizations = n_realizations
    self.seed_start = seed_start
    self.num_classes = num_classes
    self.compression = compression

    n, c, res = n_realizations, num_classes, config.output_resolution
    pilots = config.n_pilots

    self.path.parent.mkdir(parents=True, exist_ok=True)
    self._partial = self.path.with_name(self.path.name + ".partial")
    self._handle = h5py.File(self._partial, "w")

    # Chunk only when compressing: a filter needs a chunked layout, and a contiguous dataset is
    # what makes a whole-row assignment a single sequential write.
    field_kwargs: dict = {}
    if compression is not None:
      field_kwargs = {"compression": compression, "chunks": (1, 1, res, res)}

    self._symbols = self._handle.create_dataset(
      "psi_symbol", shape=(n, c, res, res), dtype=np.complex64, **field_kwargs
    )
    self._seeds = self._handle.create_dataset("seeds", shape=(n, c), dtype=np.int64)
    self._coeffs = self._handle.create_dataset(
      "coeffs", shape=(n, c, config.num_modes), dtype=np.complex64
    )
    self._pilots = None
    if pilots:
      pilot_kwargs: dict = {}
      if compression is not None:
        pilot_kwargs = {"compression": compression, "chunks": (1, 1, pilots, res, res)}
      self._pilots = self._handle.create_dataset(
        "psi_pilot", shape=(n, c, pilots, res, res), dtype=np.complex64, **pilot_kwargs
      )

    write_attrs(self._handle, self._attributes())

  def _attributes(self) -> dict:
    """Everything needed to regenerate this shard.

    Returns:
      The attribute mapping written at the root of the file.
    """
    n_seeds = self.n_realizations * self.num_classes
    return {
      "schema_version": 2,
      "cn2": self.cn2,
      "split": self.split,
      "resolution": self.config.output_resolution,
      "sensor_pool": self.config.sensor_pool,
      # One seed per sample, contiguous.  ``plan_shards`` numbers the blocks across the whole
      # dataset, so no two shards -- of any split or turbulence level -- can overlap, which is
      # what ``check_seed_disjointness`` verifies on load.
      "seed_start": self.seed_start,
      "seed_end": self.seed_start + n_seeds,
      "n_realizations": self.n_realizations,
      "num_classes": self.num_classes,
      "n_pilots": self.config.n_pilots,
      "modes": [list(mode) for mode in self.config.modes],
      # The alphabet, recorded so the shard is self-describing about what a label means.  Without
      # it a dictionary dataset is indistinguishable from a subset one with a coincidentally
      # equal class count, and the confusion-matrix axes would be wrong in a way nobody notices.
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
      "pilot_rho": self.config.pilot_rho,
      "synthetic": False,
    }

  def set(self, row: int, class_index: int, sample) -> None:
    """Write one propagated sample straight to disk, applying the detector binning.

    Args:
      row: realization index.
      class_index: symbol index within the realization.
      sample: the propagated fields, coefficients and seed.
    """
    pool = (
      1
      if sample.symbol.shape[-1] == self.config.output_resolution
      else self.config.sensor_pool
    )
    self._symbols[row, class_index] = detector_response(sample.symbol, pool)
    if self._pilots is not None:
      self._pilots[row, class_index] = detector_response(sample.pilots, pool)
    self._seeds[row, class_index] = sample.seed
    self._coeffs[row, class_index] = sample.coefficients

  def close(self) -> None:
    """Release the file without renaming it, leaving the ``.partial`` behind.

    Called when generation fails: the incomplete data stays on disk for inspection under a name
    nothing will mistake for a finished shard, and the handle does not leak.
    """
    if self._handle:
      self._handle.close()

  def __enter__(self) -> ShardWriter:
    """Enter a block that must not leak the file handle.

    Returns:
      This writer.
    """
    return self

  def __exit__(self, exc_type, exc, tb) -> None:
    """Close the file if the block failed before :meth:`write` renamed it.

    Args:
      exc_type: the exception class, or ``None`` on success.
      exc: the exception instance.
      tb: the traceback.
    """
    if exc_type is not None:
      self.close()

  def write(self) -> Path:
    """Close the shard and move it into place.

    The rename is what makes a ``*.h5`` file mean "finished": a run that dies partway leaves
    ``*.h5.partial``, which the manifest's glob does not match.

    Returns:
      The path written.
    """
    self._handle.close()
    os.replace(self._partial, self.path)
    return self.path
