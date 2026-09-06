"""What a dataset shard looks like on disk, and how to read one.

Two layouts are supported.

**v2** is the format :mod:`csc.generate` writes.  Every sample records the turbulence seed it was
propagated through, the transmitter coefficients actually used, and -- optionally -- the pilot
beams sent through that same medium::

    /psi_symbol  (N, C, H, W)      complex64   the received symbol
    /psi_pilot   (N, C, P, H, W)   complex64   reference beams, same medium as the symbol
    /seeds       (N, C)            int64       one medium seed per (realization, class)
    /coeffs      (N, C, M)         complex64   the transmitter coefficients
    attrs: schema_version, cn2, split, resolution, sensor_pool, seed range, modes, ...

**v1** is the legacy layout: a single ``psi_finals`` array and *no attributes at all*::

    /psi_finals  (N, C, H, W)      complex64

That absence is the problem this module makes explicit.  A v1 file cannot say which turbulence
strength it holds, which split it belongs to, or which seeds produced it -- so
:func:`read_shard_info` returns ``None`` for those fields rather than guessing, and the manifest
builder requires them to be supplied.  :data:`LEGACY_CN2_BY_STEM` records the filename-to-Cn2
mapping recovered from the original generation script, which is the only surviving record of it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from csc.alphabet import AlphabetSpec
from csc.utils.hdf5 import read_attrs

__all__ = [
  "LEGACY_CN2_BY_STEM",
  "SCHEMA_VERSION",
  "ShardInfo",
  "content_sha256",
  "infer_legacy_cn2",
  "read_shard_info",
  "validate_shard",
]

#: Version this package writes.
SCHEMA_VERSION = 2

#: v2 dataset names.
SYMBOL_DATASET = "psi_symbol"
PILOT_DATASET = "psi_pilot"
SEEDS_DATASET = "seeds"
COEFFS_DATASET = "coeffs"

#: v1 dataset name.
LEGACY_DATASET = "psi_finals"

#: The four Laguerre-Gaussian modes as ``(p, l)`` pairs, in the order the generator used them.
DEFAULT_MODES: tuple[tuple[int, int], ...] = ((0, 1), (1, 4), (0, -6), (1, 9))

#: Turbulence strength for each legacy filename stem, recovered from the call list at the bottom of
#: ``legacy/pre_processing/data_generation.py`` and cross-checked against the dataset table in
#: ``src/compare_all_models.py``.  The legacy files carry no metadata whatsoever, so this table is
#: the only surviving record of which file holds which Cn2 -- losing it would make the existing
#: data unreadable.
LEGACY_CN2_BY_STEM: dict[str, float] = {
  "easy": 4.4e-10,
  "e-m_1": 6e-10,
  "e-m_2": 8e-10,
  "e-m_3": 1e-9,
  "e-m_4": 3e-9,
  "medium": 4.4e-9,
  "m-h_1": 6e-9,
  "m-h_2": 8e-9,
  "m-h_3": 1e-8,
  "m-h_4": 3e-8,
  "hard": 4.4e-8,
  "v-hard": 6e-8,
  "v-hard_1": 8e-8,
}

_LEGACY_NAME = re.compile(
  r"^laguerre_gaussian_data_(?P<split>train|test|val)_(?P<level>.+)$", re.IGNORECASE
)


def infer_legacy_cn2(path: str | Path) -> tuple[str | None, float | None]:
  """Recover ``(split, cn2)`` from a legacy filename, or ``(None, None)``.

  Filename inference is a last resort, not a design.  It exists so the existing data can be read
  at all; every shard this package *writes* carries its metadata in the file.
  """
  match = _LEGACY_NAME.match(Path(path).stem)
  if match is None:
    return None, None
  level = match.group("level")
  return match.group("split").lower(), LEGACY_CN2_BY_STEM.get(level)


def content_sha256(path: str | Path, *, chunk_size: int = 1 << 22) -> str:
  """Hash a shard's bytes, so a manifest can detect data changing under a run."""
  digest = hashlib.sha256()
  with open(path, "rb") as handle:
    while block := handle.read(chunk_size):
      digest.update(block)
  return digest.hexdigest()


def _read_alphabet(
  attrs: dict, modes: tuple[tuple[int, int], ...], num_classes: int, path: Path
) -> AlphabetSpec:
  """The alphabet a shard was generated with.

  A v2 shard records its kind, labels and coefficients, so a dictionary dataset can never be
  mistaken for a subset one that happens to have the same class count.  A shard written before
  those attrs existed is assumed to be the subset code -- the only thing the generator could
  produce at the time -- and that assumption is checked against the class count rather than
  taken on faith.
  """
  kind = attrs.get("alphabet_kind", "subsets")
  if kind == "subsets":
    spec = AlphabetSpec(kind="subsets", modes=modes)
    if spec.num_classes != num_classes:
      raise ValueError(
        f"{path.name}: claims the subset code over {len(modes)} modes, which has "
        f"{spec.num_classes} symbols, but stores {num_classes}. Either the mode list or "
        "the alphabet kind is wrong, and the labels mean something other than they say."
      )
    return spec

  flat = np.asarray(attrs["class_coefficients"], dtype=np.float64)
  half = flat.shape[1] // 2
  entries = tuple(tuple((float(row[i]), float(row[half + i])) for i in range(half)) for row in flat)
  names = attrs.get("class_labels")
  return AlphabetSpec(
    kind="dictionary",
    modes=modes,
    entries=entries,
    names=tuple(str(n) for n in names) if names is not None else None,
  )


@dataclasses.dataclass(frozen=True)
class ShardInfo:
  """Everything a shard file can say about itself.

  Fields are ``None`` when the file does not record them, which for a v1 shard is most of the
  interesting ones.
  """

  path: Path
  schema_version: int
  n_realizations: int
  num_classes: int
  resolution: int
  dtype: str

  cn2: float | None = None
  split: str | None = None
  sensor_pool: int | None = None
  seed_start: int | None = None
  seed_end: int | None = None
  n_pilots: int = 0
  modes: tuple[tuple[int, int], ...] = DEFAULT_MODES
  #: What the shard's labels mean.  ``None`` for a v1 shard, which recorded nothing about its
  #: alphabet -- those are assumed to be the subset code, which is what the legacy generator
  #: wrote and the only thing they can be.
  alphabet: AlphabetSpec | None = None
  attrs: dict[str, Any] = dataclasses.field(default_factory=dict)

  @property
  def is_legacy(self) -> bool:
    return self.schema_version < SCHEMA_VERSION

  @property
  def has_pilots(self) -> bool:
    return self.n_pilots > 0

  @property
  def num_modes(self) -> int:
    return len(self.modes)

  @property
  def num_samples(self) -> int:
    """Total (realization, class) pairs in the shard."""
    return self.n_realizations * self.num_classes

  @property
  def seed_range(self) -> tuple[int, int] | None:
    """Half-open ``[start, end)`` seed interval, or ``None`` if unrecorded."""
    if self.seed_start is None or self.seed_end is None:
      return None
    return self.seed_start, self.seed_end

  def missing_metadata(self) -> list[str]:
    """Fields a manifest needs that this file does not record."""
    missing = []
    if self.cn2 is None:
      missing.append("cn2")
    if self.split is None:
      missing.append("split")
    if self.seed_range is None:
      missing.append("seed_range")
    return missing


def read_shard_info(path: str | Path) -> ShardInfo:
  """Read a shard's metadata without loading its arrays."""
  path = Path(path)
  if not path.is_file():
    raise FileNotFoundError(f"shard not found: {path}")

  with h5py.File(path, "r") as handle:
    if SYMBOL_DATASET in handle:
      return _read_v2(path, handle)
    if LEGACY_DATASET in handle:
      return _read_v1(path, handle)
    raise ValueError(
      f"{path.name} contains neither {SYMBOL_DATASET!r} (v2) nor {LEGACY_DATASET!r} (v1); "
      f"found {sorted(handle.keys())}"
    )


def _read_v2(path: Path, handle: h5py.File) -> ShardInfo:
  attrs = read_attrs(handle)
  symbols = handle[SYMBOL_DATASET]
  n_realizations, num_classes, height, width = symbols.shape
  if height != width:
    raise ValueError(f"{path.name}: expected square frames, got {height}x{width}")

  modes = attrs.get("modes")
  modes_tuple = tuple(tuple(int(v) for v in row) for row in modes) if modes else DEFAULT_MODES

  alphabet = _read_alphabet(attrs, modes_tuple, num_classes, path)

  n_pilots = int(attrs.get("n_pilots", 0))
  if PILOT_DATASET in handle:
    pilot_shape = handle[PILOT_DATASET].shape
    if pilot_shape[:2] != (n_realizations, num_classes):
      raise ValueError(
        f"{path.name}: pilots are indexed {pilot_shape[:2]} but symbols are "
        f"{(n_realizations, num_classes)}; every pilot must belong to a symbol"
      )
    n_pilots = int(pilot_shape[2])
  elif n_pilots:
    raise ValueError(
      f"{path.name}: attrs claim n_pilots={n_pilots} but there is no {PILOT_DATASET!r} dataset"
    )

  return ShardInfo(
    path=path,
    schema_version=int(attrs.get("schema_version", SCHEMA_VERSION)),
    n_realizations=int(n_realizations),
    num_classes=int(num_classes),
    resolution=int(height),
    dtype=str(symbols.dtype),
    cn2=float(attrs["cn2"]) if "cn2" in attrs else None,
    split=attrs.get("split"),
    sensor_pool=int(attrs["sensor_pool"]) if "sensor_pool" in attrs else None,
    seed_start=int(attrs["seed_start"]) if "seed_start" in attrs else None,
    seed_end=int(attrs["seed_end"]) if "seed_end" in attrs else None,
    n_pilots=n_pilots,
    modes=modes_tuple,
    alphabet=alphabet,
    attrs=attrs,
  )


def _read_v1(path: Path, handle: h5py.File) -> ShardInfo:
  data = handle[LEGACY_DATASET]
  n_realizations, num_classes, height, width = data.shape
  if height != width:
    raise ValueError(f"{path.name}: expected square frames, got {height}x{width}")

  # The legacy files record nothing, so the filename is all there is.  Recorded as inferred, and
  # the manifest builder will demand confirmation rather than trusting it silently.
  split, cn2 = infer_legacy_cn2(path)

  return ShardInfo(
    path=path,
    schema_version=1,
    n_realizations=int(n_realizations),
    num_classes=int(num_classes),
    resolution=int(height),
    dtype=str(data.dtype),
    cn2=cn2,
    split=split,
    n_pilots=0,
    modes=DEFAULT_MODES,
    attrs={"inferred_from_filename": bool(cn2 is not None or split is not None)},
  )


def validate_shard(path: str | Path) -> ShardInfo:
  """Read a shard's metadata and check its internal consistency.

  Deliberately cheap: shape, dtype and cross-field agreement only.  It runs on every shard when a
  manifest is built, which for a real dataset is a hundred files.
  """
  info = read_shard_info(path)

  # Checked against the shard's own alphabet rather than against the subset formula: a
  # dictionary dataset has as many classes as it has characters, which is not 2**M - 1, and
  # assuming otherwise would reject every dataset that is not a power set.
  expected = info.alphabet.num_classes if info.alphabet else 2**info.num_modes - 1
  if info.num_classes != expected:
    described = info.alphabet.describe() if info.alphabet else "the subset code"
    raise ValueError(
      f"{info.path.name}: stores {info.num_classes} classes but its alphabet is "
      f"{described}, which has {expected}. The labels mean something other than they say."
    )
  if info.n_realizations < 1:
    raise ValueError(f"{info.path.name}: no realizations")
  if not np.issubdtype(np.dtype(info.dtype), np.complexfloating):
    raise ValueError(
      f"{info.path.name}: field data is {info.dtype}, expected complex -- the stored field "
      "carries phase, and the observable is chosen at load time"
    )

  seeds = info.seed_range
  if seeds is not None:
    start, end = seeds
    if end <= start:
      raise ValueError(f"{info.path.name}: empty seed range [{start}, {end})")
    if end - start < info.num_samples:
      raise ValueError(
        f"{info.path.name}: seed range [{start}, {end}) holds {end - start} seeds but the "
        f"shard has {info.num_samples} samples; every (realization, class) pair needs its "
        "own turbulence realization"
      )
  return info
