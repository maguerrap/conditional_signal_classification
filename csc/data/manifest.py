"""The dataset manifest: what shards exist, and the invariants they must satisfy.

A manifest is built once by scanning a directory tree and is then the single source of truth about
the data.  Building it is where the checks live, because that is the last moment at which a problem
is cheap to fix.

The check that matters most is **seed disjointness**.  The legacy generator derived its turbulence
seed from a hand-edited literal (``for j in range(21, 22)``) and recorded it nowhere, so whether
train and test shared random media was unfalsifiable -- and a shared medium between splits is
train/test leakage of exactly the kind that inflates a result without ever looking wrong.
:func:`build_manifest` refuses to produce a manifest whose splits overlap in seed range.
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path

from csc.alphabet import AlphabetSpec
from csc.data.format import SCHEMA_VERSION, ShardInfo, content_sha256, validate_shard

__all__ = [
  "DatasetManifest",
  "ShardSpec",
  "build_manifest",
  "check_seed_disjointness",
]

#: Splits whose samples must never share a turbulence realization.
DISJOINT_SPLITS = ("train", "val", "test")


@dataclasses.dataclass(frozen=True, kw_only=True)
class ShardSpec:
  """One shard, fully described.

  Everything a pipeline needs to decide whether to include a shard, and everything an audit needs
  to reproduce it.
  """

  path: str
  split: str
  cn2: float
  resolution: int
  n_realizations: int
  num_classes: int
  schema_version: int = SCHEMA_VERSION
  sensor_pool: int = 1
  n_pilots: int = 0
  seed_start: int | None = None
  seed_end: int | None = None
  sha256: str | None = None
  #: What the shard's labels mean, carried so a model can be checked against it before training
  #: rather than after.  ``None`` for a legacy shard, which recorded nothing about its alphabet.
  alphabet: AlphabetSpec | None = None

  def __post_init__(self) -> None:
    if self.cn2 <= 0:
      raise ValueError(f"cn2 must be positive, got {self.cn2}")
    if self.resolution < 1 or self.n_realizations < 1 or self.num_classes < 1:
      raise ValueError(f"{self.path}: shard dimensions must be positive")
    if (self.seed_start is None) != (self.seed_end is None):
      raise ValueError(f"{self.path}: set both seed bounds or neither")
    if self.seed_start is not None and self.seed_end <= self.seed_start:  # type: ignore[operator]
      raise ValueError(f"{self.path}: empty seed range")

  @property
  def num_samples(self) -> int:
    return self.n_realizations * self.num_classes

  @property
  def has_pilots(self) -> bool:
    return self.n_pilots > 0

  @property
  def log_cn2(self) -> float:
    """``log10(Cn2)``.  The natural scale: the grid spans two and a half decades."""
    import math

    return math.log10(self.cn2)

  @property
  def seed_range(self) -> tuple[int, int] | None:
    if self.seed_start is None or self.seed_end is None:
      return None
    return self.seed_start, self.seed_end

  @classmethod
  def from_info(
    cls,
    info: ShardInfo,
    *,
    split: str | None = None,
    cn2: float | None = None,
    sensor_pool: int | None = None,
    sha256: str | None = None,
    root: Path | None = None,
  ) -> ShardSpec:
    """Build a spec from a shard's own metadata, with explicit overrides for what it lacks."""
    resolved_split = split or info.split
    resolved_cn2 = cn2 if cn2 is not None else info.cn2
    if resolved_split is None or resolved_cn2 is None:
      missing = ", ".join(info.missing_metadata())
      raise ValueError(
        f"{info.path.name} does not record [{missing}] and none was supplied. Legacy "
        "shards carry no metadata; pass split= and cn2= explicitly, or regenerate."
      )
    path = info.path.relative_to(root) if root is not None else info.path
    return cls(
      path=str(path),
      split=resolved_split,
      cn2=float(resolved_cn2),
      resolution=info.resolution,
      n_realizations=info.n_realizations,
      num_classes=info.num_classes,
      schema_version=info.schema_version,
      sensor_pool=sensor_pool if sensor_pool is not None else (info.sensor_pool or 1),
      n_pilots=info.n_pilots,
      seed_start=info.seed_start,
      seed_end=info.seed_end,
      sha256=sha256,
      alphabet=info.alphabet,
    )


def _shard_from_dict(entry: dict) -> ShardSpec:
  """Rebuild a shard spec, reviving the alphabet that ``to_dict`` flattened into plain types."""
  entry = dict(entry)
  alphabet = entry.pop("alphabet", None)
  if isinstance(alphabet, dict):
    alphabet = {k: v for k, v in alphabet.items() if k != "__type__"}
    alphabet = AlphabetSpec(
      kind=alphabet["kind"],
      modes=tuple(tuple(m) for m in alphabet["modes"]),
      entries=(
        tuple(tuple(tuple(pair) for pair in row) for row in alphabet["entries"])
        if alphabet.get("entries")
        else None
      ),
      names=tuple(alphabet["names"]) if alphabet.get("names") else None,
    )
  return ShardSpec(**entry, alphabet=alphabet)


def check_seed_disjointness(shards: Sequence[ShardSpec]) -> None:
  """Raise if two different splits claim overlapping turbulence seeds.

  **The regression test for the legacy leakage risk.**  Shards with no recorded seed range are
  skipped -- there is nothing to check -- but :func:`build_manifest` reports them separately so
  the gap is visible rather than silent.
  """
  by_split: dict[str, list[ShardSpec]] = {}
  for shard in shards:
    if shard.seed_range is not None:
      by_split.setdefault(shard.split, []).append(shard)

  splits = sorted(by_split)
  for i, left_split in enumerate(splits):
    for right_split in splits[i + 1 :]:
      for left in by_split[left_split]:
        for right in by_split[right_split]:
          a_start, a_end = left.seed_range  # type: ignore[misc]
          b_start, b_end = right.seed_range  # type: ignore[misc]
          if a_start < b_end and b_start < a_end:
            raise ValueError(
              f"seed ranges overlap between splits {left_split!r} and "
              f"{right_split!r}: {Path(left.path).name} covers "
              f"[{a_start}, {a_end}) and {Path(right.path).name} covers "
              f"[{b_start}, {b_end}). Samples generated from the same seed share a "
              "turbulence realization, so this is train/test leakage."
            )


@dataclasses.dataclass(frozen=True)
class DatasetManifest:
  """An indexed, validated collection of shards."""

  shards: tuple[ShardSpec, ...]
  root: str = "."
  #: Per-split normalisation statistics, filled in by :mod:`csc.data.stats`.
  stats: dict[str, dict[str, float]] = dataclasses.field(default_factory=dict)

  def __len__(self) -> int:
    return len(self.shards)

  def __iter__(self):
    return iter(self.shards)

  def resolve(self, shard: ShardSpec) -> Path:
    """Absolute path of a shard."""
    path = Path(shard.path)
    return path if path.is_absolute() else Path(self.root) / path

  def filter(
    self,
    *,
    split: str | None = None,
    resolution: int | None = None,
    sensor_pool: int | None = None,
    cn2: Iterable[float] | None = None,
    exclude_cn2: Iterable[float] | None = None,
    require_pilots: bool = False,
  ) -> tuple[ShardSpec, ...]:
    """Select shards, in a deterministic order.

    Cn2 values are matched with a relative tolerance: they are written as decimal literals in
    one place and read back as float64 in another, and an exact comparison between
    ``4.4e-10`` written and parsed twice is not something to rely on.
    """
    include = None if cn2 is None else tuple(cn2)
    exclude = () if exclude_cn2 is None else tuple(exclude_cn2)

    def matches(shard: ShardSpec) -> bool:
      if split is not None and shard.split != split:
        return False
      if resolution is not None and shard.resolution != resolution:
        return False
      if sensor_pool is not None and shard.sensor_pool != sensor_pool:
        return False
      if require_pilots and not shard.has_pilots:
        return False
      if include is not None and not any(_close(shard.cn2, v) for v in include):
        return False
      return not any(_close(shard.cn2, v) for v in exclude)

    # Sorted by turbulence strength then path, so a dataset's shard order -- and therefore any
    # weight vector indexed against it -- does not depend on filesystem iteration order.
    return tuple(sorted((s for s in self.shards if matches(s)), key=lambda s: (s.cn2, s.path)))

  def cn2_values(self, split: str | None = None) -> tuple[float, ...]:
    """The distinct turbulence strengths present, ascending."""
    values: list[float] = []
    for shard in self.filter(split=split):
      if not any(_close(shard.cn2, v) for v in values):
        values.append(shard.cn2)
    return tuple(sorted(values))

  def to_dict(self) -> dict:
    return {
      "schema_version": SCHEMA_VERSION,
      "root": self.root,
      "shards": [dataclasses.asdict(s) for s in self.shards],
      "stats": self.stats,
    }

  def save(self, path: str | Path) -> Path:
    """Write the manifest, with ``root`` expressed relative to the manifest file itself.

    That frame is not arbitrary -- it is the one :meth:`load` reads back, which is what makes a
    manifest portable: move the dataset directory, or mount it somewhere else, and the paths
    still resolve.  Storing the root in the *caller's* frame instead looks identical whenever
    the manifest is written from the directory above it, and doubles the path everywhere else
    (``data/v2/smoke/data/v2/smoke/train/...``).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = self.to_dict()
    root = Path(self.root).resolve()
    try:
      payload["root"] = os.path.relpath(root, path.parent.resolve())
    except ValueError:  # pragma: no cover - different drives on Windows
      payload["root"] = str(root)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path

  @classmethod
  def load(cls, path: str | Path) -> DatasetManifest:
    payload = json.loads(Path(path).read_text())
    root = payload.get("root", ".")
    if not Path(root).is_absolute():
      # A manifest is portable: paths are relative to it unless absolute.
      root = str((Path(path).parent / root).resolve())
    return cls(
      shards=tuple(_shard_from_dict(entry) for entry in payload["shards"]),
      root=root,
      stats=payload.get("stats", {}),
    )


def _close(a: float, b: float, *, rel: float = 1e-9) -> bool:
  return abs(a - b) <= rel * max(abs(a), abs(b))


def build_manifest(
  root: str | Path,
  *,
  pattern: str = "**/*.h5",
  overrides: dict[str, dict] | None = None,
  checksum: bool = False,
  require_seed_ranges: bool = False,
) -> DatasetManifest:
  """Scan ``root`` for shards, validate them, and index them.

  Args:
      root: directory to scan.
      pattern: glob relative to ``root``.
      overrides: per-shard metadata keyed by the path relative to ``root``.  This is how legacy
          shards get the split and Cn2 they do not record.
      checksum: hash every shard.  Off by default -- it reads the whole dataset -- but worth
          running once when a manifest is committed.
      require_seed_ranges: refuse shards that do not record their seeds.  Off for legacy data,
          which cannot satisfy it; on for anything this package generates.

  Raises:
      ValueError: if two splits overlap in seed range, or a shard is inconsistent.
  """
  root = Path(root)
  if not root.is_dir():
    raise NotADirectoryError(f"manifest root is not a directory: {root}")

  overrides = overrides or {}
  specs: list[ShardSpec] = []
  without_seeds: list[str] = []

  for path in sorted(root.glob(pattern)):
    info = validate_shard(path)
    relative = str(path.relative_to(root))
    extra = overrides.get(relative, {})
    spec = ShardSpec.from_info(
      info,
      root=root,
      sha256=content_sha256(path) if checksum else None,
      **extra,
    )
    if spec.seed_range is None:
      without_seeds.append(relative)
      if require_seed_ranges:
        raise ValueError(
          f"{relative} records no seed range, so overlap between splits cannot be "
          "checked. Regenerate it, or pass require_seed_ranges=False and accept that "
          "leakage is unverifiable for this shard."
        )
    specs.append(spec)

  if not specs:
    raise ValueError(f"no shards matched {pattern!r} under {root}")

  check_seed_disjointness(specs)
  manifest = DatasetManifest(shards=tuple(specs), root=str(root))

  if without_seeds:
    # Not an error when legacy data is in play, but it must not pass unremarked: these shards
    # are exactly the ones whose leakage status cannot be established.
    import warnings

    warnings.warn(
      f"{len(without_seeds)} shard(s) record no seed range, so train/test leakage cannot be "
      f"verified for them: {', '.join(sorted(without_seeds)[:5])}"
      + (" ..." if len(without_seeds) > 5 else ""),
      stacklevel=2,
    )
  return manifest
