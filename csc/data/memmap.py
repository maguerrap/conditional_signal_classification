"""Packing a dataset into a shared memory-mapped array.

Reading whole shards into RAM does not scale to this node: at 500x500, thirteen files of 200
realizations by 15 classes is about 156 GB of complex data *per process*, and sixteen concurrent
jobs exhaust the host before the first epoch.

A memmap fixes it for the reason that matters here: the pages are backed by one file, so the page
cache holds **one** copy no matter how many jobs read it.  Sixteen concurrent runs over a 40 GB
pack cost 40 GB of cache, not 640 GB of anonymous memory, and the second job onward starts warm.

The pack stores the **observable** -- real intensity or amplitude, not the complex field -- because
that is what the network consumes and it halves the file.  Anything that needs the phase reads the
HDF5 shards, which remain the source of truth; the pack is a cache, and ``verify`` exists so a
stale one is caught rather than silently trained on.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

from csc.data.transforms import resize_area, to_observable

__all__ = ["MemmapPack", "PackHeader", "pack_dataset"]

#: Bumped when the layout changes, so an old pack is rejected rather than misread.
PACK_VERSION = 1


@dataclasses.dataclass(frozen=True)
class PackHeader:
  """Everything needed to interpret ``data.npy`` and to know whether it is still valid."""

  version: int
  observable: str
  dtype: str
  shape: tuple[int, ...]
  #: Side length of a packed frame.  A pack may be coarser than its shards: the reduction is the
  #: one the pipeline would apply, done once here instead of per sample on every epoch.
  resolution: int
  #: One entry per source shard: path, sample count, and the content hash it had when packed.
  shards: tuple[dict, ...]
  #: ``(shard_index, realization, class_index)`` for every row, so a row is traceable.
  num_classes: int

  def to_dict(self) -> dict:
    return {
      "version": self.version,
      "observable": self.observable,
      "dtype": self.dtype,
      "shape": list(self.shape),
      "resolution": self.resolution,
      "shards": list(self.shards),
      "num_classes": self.num_classes,
    }

  @classmethod
  def from_dict(cls, payload: dict) -> PackHeader:
    return cls(
      version=int(payload["version"]),
      observable=payload["observable"],
      dtype=payload["dtype"],
      shape=tuple(payload["shape"]),
      resolution=int(payload["resolution"]),
      shards=tuple(payload["shards"]),
      num_classes=int(payload["num_classes"]),
    )


def pack_dataset(
  shards,
  root: str | Path,
  out_dir: str | Path,
  *,
  observable: str = "intensity",
  dtype: str = "float16",
  resolution: int | None = None,
  progress=None,
) -> Path:
  """Write ``shards`` into one memmap plus a JSON header, returning the directory.

  ``float16`` by default.  The intensities span a few orders of magnitude and the network
  normalises them anyway, so eleven bits of mantissa is far more than the physics justifies --
  and halving the file halves the page cache every concurrent job shares.

  Args:
    shards: the shards to pack, in the order the flat index visits them.
    root: directory the shard paths are relative to.
    out_dir: destination directory for ``data.npy`` and ``header.json``.
    observable: what to store; the pipeline then reads it directly rather than deriving it.
    dtype: storage type for the packed frames.
    resolution: pack at this side length instead of the shards' own.  Must divide it, because
      the reduction is an area average.  This is where a coarse training run stops paying for
      the full-resolution read: the box average happens once here, not per sample per epoch.
    progress: called as ``(done, total)`` after each shard.

  Returns:
    ``out_dir``.

  Raises:
    ValueError: if the shards disagree on geometry, or ``resolution`` does not divide theirs.
  """
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  root = Path(root)

  import h5py

  from csc.data.format import content_sha256

  entries: list[dict] = []
  total_rows = 0
  source_resolution = None
  num_classes = None
  for shard in shards:
    with h5py.File(root / shard.path, "r") as handle:
      symbols = handle["psi_symbol"]
      n_realizations, classes, height, width = symbols.shape
    if source_resolution is None:
      source_resolution, num_classes = height, classes
    elif (height, classes) != (source_resolution, num_classes):
      raise ValueError(
        f"{shard.path}: {height}x{width} with {classes} classes does not match the "
        f"{source_resolution}x{source_resolution} with {num_classes} of the shards before it; "
        "a pack holds one geometry"
      )
    rows = n_realizations * classes
    entries.append(
      {
        "path": str(shard.path),
        "rows": rows,
        "n_realizations": n_realizations,
        "cn2": float(shard.cn2),
        "split": shard.split,
        "sha256": content_sha256(root / shard.path),
      }
    )
    total_rows += rows

  target = resolution if resolution is not None else source_resolution
  if source_resolution % target:
    raise ValueError(
      f"cannot pack {source_resolution}px shards at {target}px: an area average needs an "
      f"integral ratio. Use a divisor of {source_resolution}."
    )

  shape = (total_rows, target, target, 1)
  array = np.lib.format.open_memmap(
    out_dir / "data.npy", mode="w+", dtype=np.dtype(dtype), shape=shape
  )

  offset = 0
  for index, (shard, entry) in enumerate(zip(shards, entries, strict=True)):
    with h5py.File(root / shard.path, "r") as handle:
      symbols = handle["psi_symbol"]
      for realization in range(entry["n_realizations"]):
        block = to_observable(symbols[realization], observable)
        if target != source_resolution:
          block = resize_area(block, target)
        array[offset : offset + block.shape[0]] = block.astype(dtype)
        offset += block.shape[0]
    if progress is not None:
      progress(index + 1, len(entries))
  array.flush()
  del array

  header = PackHeader(
    version=PACK_VERSION,
    observable=observable,
    dtype=dtype,
    shape=shape,
    resolution=int(target),
    shards=tuple(entries),
    num_classes=int(num_classes),
  )
  (out_dir / "header.json").write_text(json.dumps(header.to_dict(), indent=2) + "\n")
  return out_dir


class MemmapPack:
  """Read-only view of a pack.  Opening one costs no memory."""

  def __init__(self, directory: str | Path) -> None:
    self.directory = Path(directory)
    payload = json.loads((self.directory / "header.json").read_text())
    self.header = PackHeader.from_dict(payload)
    if self.header.version != PACK_VERSION:
      raise ValueError(
        f"{self.directory} was written by pack version {self.header.version}, "
        f"this is version {PACK_VERSION}; repack it"
      )
    self.array = np.load(self.directory / "data.npy", mmap_mode="r")

  def __len__(self) -> int:
    return int(self.array.shape[0])

  def __getitem__(self, index):
    return self.array[index]

  def row_of(self, shard_index: int, realization: int, class_index: int) -> int:
    """Where one sample lives, in the order the shards were packed."""
    offset = sum(entry["rows"] for entry in self.header.shards[:shard_index])
    return offset + realization * self.header.num_classes + class_index

  def verify(self, root: str | Path) -> list[str]:
    """Check every source shard still hashes to what it did when packed.

    A pack is a cache, and a stale cache is worse than none: the run completes, the numbers
    look plausible, and they describe data that no longer exists.  Returns the shards that
    changed; an empty list means the pack is current.
    """
    from csc.data.format import content_sha256

    root = Path(root)
    stale = []
    for entry in self.header.shards:
      path = root / entry["path"]
      if not path.is_file():
        stale.append(f"{entry['path']}: missing")
      elif content_sha256(path) != entry["sha256"]:
        stale.append(f"{entry['path']}: changed since packing")
    return stale
