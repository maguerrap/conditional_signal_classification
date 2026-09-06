"""Tiny synthetic datasets, so the test suite never needs the real 100 GB of shards.

Everything here produces files with the *shape and metadata* of the real thing at a scale that
runs in milliseconds: 8 realizations, 4 modes, 16x16 grids.  Correctness of the pipeline is a
property of shapes, indices, dtypes and bookkeeping, none of which care how big the arrays are.

Two formats are produced:

``v1``
    The legacy layout written by ``legacy/pre_processing/data_generation.py``: one
    ``psi_finals`` dataset of shape ``(N, 15, H, W)``, no attributes at all.  Needed so the
    migration can be validated against the data that already exists on disk.

``v2``
    The new layout: per-sample seeds, per-sample transmitter coefficients, optional pilot beams,
    and a complete attribute header.  See ``docs/plan`` section 5.2.

The synthetic fields are deterministic functions of the seed, and -- importantly -- they respect
the one physical invariant the pipeline relies on: **within a single medium the solver is linear**,
so a symbol equals the coefficient-weighted sum of its mode fields.  Tests that check symbol/pilot
consistency therefore exercise real logic rather than trivially passing.
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np

from csc.utils.hdf5 import write_attrs

if TYPE_CHECKING:  # pragma: no cover - the runtime import is deferred into fake_predictions
  from csc.eval.predict import Predictions

__all__ = [
  "CLASS_BITS",
  "MODES",
  "NUM_CLASSES",
  "SyntheticSpec",
  "class_bits",
  "fake_predictions",
  "make_v1_shard",
  "make_v2_shard",
  "synthetic_mode_fields",
]

#: The four Laguerre-Gaussian modes, as ``(p, l)`` pairs.  Mirrors ``data_generation.py``.
MODES: tuple[tuple[int, int], ...] = ((0, 1), (1, 4), (0, -6), (1, 9))

NUM_CLASSES = 15


def class_bits(class_index: int) -> tuple[int, int, int, int]:
  """Map a class index in ``[0, 15)`` to its ``(a1, a2, a3, a4)`` mode-presence bits.

  The ordering reproduces the generation loop exactly:
  ``itertools.product(range(2), repeat=4)`` over ``(a4, a3, a2, a1)``, skipping all-zero.  Class
  0 is therefore ``a1=1`` alone and class 14 is all four modes present.
  """
  if not 0 <= class_index < NUM_CLASSES:
    raise ValueError(f"class index must be in [0, {NUM_CLASSES}), got {class_index}")
  code = class_index + 1  # skip the all-zero combination
  a4, a3, a2, a1 = (code >> 3) & 1, (code >> 2) & 1, (code >> 1) & 1, code & 1
  return (a1, a2, a3, a4)


#: ``(15, 4)`` array of mode-presence bits, one row per class.
CLASS_BITS: np.ndarray = np.array([class_bits(c) for c in range(NUM_CLASSES)], dtype=np.int8)


def _rng(*parts: object) -> np.random.Generator:
  """A generator seeded by a stable hash of ``parts``.

  ``hash()`` is salted per process, so it cannot be used for anything reproducible.
  """
  digest = hashlib.sha256("|".join(map(repr, parts)).encode()).digest()
  return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def synthetic_mode_fields(
  seed: int, *, resolution: int = 16, modes: Sequence[tuple[int, int]] = MODES
) -> np.ndarray:
  """A deterministic stand-in for propagating each mode through one medium.

  Returns ``(M, H, W)`` complex64.  These are not physical beams -- they are smooth, complex,
  mode-dependent and seed-dependent, which is everything the data pipeline cares about.
  """
  rng = _rng("modes", seed, resolution)
  grid = np.linspace(-1.0, 1.0, resolution, dtype=np.float32)
  x, y = np.meshgrid(grid, grid, indexing="ij")
  r2 = x**2 + y**2
  phi = np.arctan2(y, x)

  fields = np.empty((len(modes), resolution, resolution), dtype=np.complex64)
  for i, (p, l) in enumerate(modes):
    envelope = np.exp(-r2 * (1.0 + 0.3 * p)) * (r2 ** (abs(l) / 8.0))
    # A per-mode phase plus a per-seed speckle-like perturbation stands in for turbulence.
    perturbation = 0.15 * rng.standard_normal((resolution, resolution)).astype(np.float32)
    fields[i] = (envelope * np.exp(1j * (l * phi + perturbation))).astype(np.complex64)
  return fields


def _symbol_from_modes(mode_fields: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
  """Superpose mode fields with complex coefficients -- linear, as the real solver is."""
  return np.tensordot(coeffs, mode_fields, axes=(0, 0)).astype(np.complex64)


@dataclasses.dataclass(frozen=True)
class SyntheticSpec:
  """Parameters of a synthetic shard."""

  n_realizations: int = 8
  resolution: int = 16
  cn2: float = 4.4e-10
  split: str = "train"
  seed_start: int = 0
  sensor_pool: int = 1
  n_pilots: int = 4
  coeff_amp_sigma: float = 0.0
  coeff_phase_sigma: float = 0.0

  @property
  def seed_end(self) -> int:
    """Exclusive upper bound of the seed range this shard consumes.

    One seed per (realization, class) pair, because in the v2 design every class gets its own
    turbulence realization.
    """
    return self.seed_start + self.n_realizations * NUM_CLASSES

  def seed_for(self, realization: int, class_index: int) -> int:
    """The medium seed for one sample.  Distinct for every (realization, class) pair."""
    return self.seed_start + realization * NUM_CLASSES + class_index


def make_v1_shard(path: str | Path, spec: SyntheticSpec | None = None) -> Path:
  """Write a legacy-format shard: ``psi_finals`` of shape ``(N, 15, H, W)``, no metadata.

  Reproduces the legacy defect faithfully -- a single medium shared by all 15 classes of a
  realization -- so tests that assert the *new* generator fixes it have something to compare to.
  """
  spec = spec or SyntheticSpec()
  path = Path(path)
  data = np.empty(
    (spec.n_realizations, NUM_CLASSES, spec.resolution, spec.resolution), dtype=np.complex64
  )
  for i in range(spec.n_realizations):
    # One medium for the whole realization: the legacy behaviour.
    mode_fields = synthetic_mode_fields(spec.seed_start + i, resolution=spec.resolution)
    for c in range(NUM_CLASSES):
      data[i, c] = _symbol_from_modes(mode_fields, CLASS_BITS[c].astype(np.complex64))

  path.parent.mkdir(parents=True, exist_ok=True)
  with h5py.File(path, "w") as f:
    f.create_dataset("psi_finals", data=data)
  return path


def make_v2_shard(
  path: str | Path, spec: SyntheticSpec | None = None, *, with_pilots: bool = True
) -> Path:
  """Write a v2 shard: independent media per (realization, class), plus provenance.

  Layout::

      /psi_symbol   (N, 15, H, W)      complex64  the transmitted symbol after propagation
      /psi_pilot    (N, 15, P, H, W)   complex64  reference beams through the same medium
      /seeds        (N, 15)            int64      the medium seed of every sample
      /coeffs       (N, 15, 4)         complex64  the transmitter coefficients actually used

  ``psi_pilot[i, c, k]`` is basis mode ``k`` propagated through the *same* medium as
  ``psi_symbol[i, c]``, which is what makes ``scope="same_realization"`` conditioning possible
  and what ``test_symbol_pilot_consistency`` checks.
  """
  spec = spec or SyntheticSpec()
  path = Path(path)
  n, res, m = spec.n_realizations, spec.resolution, len(MODES)

  symbols = np.empty((n, NUM_CLASSES, res, res), dtype=np.complex64)
  pilots = np.empty((n, NUM_CLASSES, spec.n_pilots, res, res), dtype=np.complex64)
  seeds = np.empty((n, NUM_CLASSES), dtype=np.int64)
  coeffs = np.empty((n, NUM_CLASSES, m), dtype=np.complex64)

  for i in range(n):
    for c in range(NUM_CLASSES):
      seed = spec.seed_for(i, c)
      seeds[i, c] = seed
      mode_fields = synthetic_mode_fields(seed, resolution=res)

      jitter_rng = _rng("coeff", seed)
      amp = 1.0 + spec.coeff_amp_sigma * jitter_rng.standard_normal(m)
      phase = spec.coeff_phase_sigma * jitter_rng.standard_normal(m)
      coeff = CLASS_BITS[c] * amp * np.exp(1j * phase)
      coeffs[i, c] = coeff.astype(np.complex64)

      symbols[i, c] = _symbol_from_modes(mode_fields, coeffs[i, c])
      pilots[i, c] = mode_fields[: spec.n_pilots]

  path.parent.mkdir(parents=True, exist_ok=True)
  with h5py.File(path, "w") as f:
    f.create_dataset("psi_symbol", data=symbols)
    f.create_dataset("seeds", data=seeds)
    f.create_dataset("coeffs", data=coeffs)
    if with_pilots:
      f.create_dataset("psi_pilot", data=pilots)
    write_attrs(
      f,
      {
        "schema_version": 2,
        "cn2": spec.cn2,
        "split": spec.split,
        "resolution": res,
        "sensor_pool": spec.sensor_pool,
        "seed_start": spec.seed_start,
        "seed_end": spec.seed_end,
        "n_realizations": n,
        "num_classes": NUM_CLASSES,
        "n_pilots": spec.n_pilots if with_pilots else 0,
        "modes": [list(mode) for mode in MODES],
        "coeff_amp_sigma": spec.coeff_amp_sigma,
        "coeff_phase_sigma": spec.coeff_phase_sigma,
        "synthetic": True,
      },
    )
  return path


def fake_predictions(
  seed: int = 0, n: int = 300, rate: float = 0.6, num_classes: int = 15
) -> Predictions:
  """A plausible ``Predictions`` block without running a model.

  ``rate`` is the fraction of samples the imaginary model gets right, and the logits are built by
  boosting the chosen class rather than sampled independently -- a metric test needs the argmax
  and the confidence to agree, or calibration numbers come out meaningless.
  """
  from csc.alphabet import class_bit_table
  from csc.eval.predict import Predictions

  rng = np.random.default_rng(seed)
  targets = rng.integers(0, num_classes, n).astype(np.int32)
  predicted = np.where(rng.random(n) < rate, targets, rng.integers(0, num_classes, n))
  logits = rng.normal(size=(n, num_classes)).astype(np.float32)
  logits[np.arange(n), predicted] += 4.0
  return Predictions(
    logits=logits,
    targets=targets,
    target_modes=class_bit_table(4)[targets].astype(np.int8),
    log_cn2=rng.choice([-9.4, -8.4, -7.1], n).astype(np.float32),
    shard_id=rng.integers(0, 3, n).astype(np.int32),
    realization_id=np.arange(n, dtype=np.int32),
  )
