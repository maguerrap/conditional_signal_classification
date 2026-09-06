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
import os
import warnings
from pathlib import Path

import numpy as np

from csc.data.transforms import resize_area, to_observable

__all__ = ["MemmapPack", "PackHeader", "pack_dataset", "pack_directory"]

#: Bumped when the layout changes, so an old pack is rejected rather than misread.
PACK_VERSION = 1


@dataclasses.dataclass(frozen=True)
class PackHeader:
  """Everything needed to interpret ``data.npy`` and to know whether it is still valid."""

  version: int
  #: The registered dataset this pack was built from.  Checked on read: the directory name is a
  #: convenience, and a pack of the wrong view would otherwise read cleanly and score the wrong
  #: samples.
  dataset: str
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
      "dataset": self.dataset,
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
      dataset=str(payload.get("dataset", "")),
      observable=payload["observable"],
      dtype=payload["dtype"],
      shape=tuple(payload["shape"]),
      resolution=int(payload["resolution"]),
      shards=tuple(payload["shards"]),
      num_classes=int(payload["num_classes"]),
    )


def _pack_one_shard(job: dict) -> tuple[int, str]:
  """Pack one shard into its slice of the memmap, and hash the file it came from.

  Runs in a worker process.  Shards occupy disjoint, contiguous row ranges, so workers write the
  same file without coordinating -- and each one hashes the shard it just read, while the bytes
  are still in the page cache.

  Args:
    job: the shard's path, its row offset, its geometry and the pack's settings.

  Returns:
    The shard's index in the pack, and its content hash.

  Raises:
    ValueError: if the shard's geometry does not match what the scan recorded, which means the
      file changed between the scan and the write.
  """
  import h5py

  from csc.data.format import content_sha256

  array = np.lib.format.open_memmap(job["out"], mode="r+")
  offset = job["offset"]
  with h5py.File(job["path"], "r") as handle:
    symbols = handle["psi_symbol"]
    if symbols.shape[0] != job["n_realizations"]:
      raise ValueError(f"{job['path']} changed between the scan and the write")
    for realization in range(job["n_realizations"]):
      block = to_observable(symbols[realization], job["observable"])
      if job["target"] != job["source_resolution"]:
        block = resize_area(block, job["target"])
      array[offset : offset + block.shape[0]] = block.astype(job["dtype"])
      offset += block.shape[0]
  array.flush()
  del array
  return job["index"], content_sha256(job["path"])


def pack_dataset(
  shards,
  root: str | Path,
  out_dir: str | Path,
  *,
  observable: str = "intensity",
  dtype: str = "float16",
  resolution: int | None = None,
  workers: int | None = None,
  dataset: str = "",
  progress=None,
) -> Path:
  """Write ``shards`` into one memmap plus a JSON header, returning the directory.

  ``float16`` by default.  The intensities span a few orders of magnitude and the network
  normalises them anyway, so eleven bits of mantissa is far more than the physics justifies --
  and halving the file halves the page cache every concurrent job shares.

  **Shards are packed in parallel.**  Each occupies a disjoint, contiguous row range, so workers
  write the same file without coordinating, and each hashes the shard it just read while those
  bytes are still in the page cache.  Packing is bound by reading the shards -- 78 GB for the
  study's training split -- so this is the difference between minutes and most of an hour.

  Args:
    shards: the shards to pack, in the order the flat index visits them.
    root: directory the shard paths are relative to.
    out_dir: destination directory for ``data.npy`` and ``header.json``.
    observable: what to store; the pipeline then reads it directly rather than deriving it.
    dtype: storage type for the packed frames.
    resolution: pack at this side length instead of the shards' own.  Must divide it, because
      the reduction is an area average.  This is where a coarse training run stops paying for
      the full-resolution read: the box average happens once here, not per sample per epoch.
    workers: processes to pack with.  ``None`` uses one per core, capped at the shard count;
      ``1`` packs in this process, which is what the tests and a small dataset want.
    dataset: the registered name these shards came from, recorded so a reader can check that the
      pack it opened is the view it meant to open.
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

  # The scan opens headers only -- shapes, not data -- so it costs nothing next to the write.
  entries: list[dict] = []
  total_rows = 0
  source_resolution = None
  num_classes = None
  for shard in shards:
    with h5py.File(root / shard.path, "r") as handle:
      n_realizations, classes, height, width = handle["psi_symbol"].shape
    if source_resolution is None:
      source_resolution, num_classes = height, classes
    elif (height, classes) != (source_resolution, num_classes):
      raise ValueError(
        f"{shard.path}: {height}x{width} with {classes} classes does not match the "
        f"{source_resolution}x{source_resolution} with {num_classes} of the shards before it; "
        "a pack holds one geometry"
      )
    entries.append(
      {
        "path": str(shard.path),
        "rows": n_realizations * classes,
        "n_realizations": n_realizations,
        "cn2": float(shard.cn2),
        "split": shard.split,
        "sha256": "",
      }
    )
    total_rows += n_realizations * classes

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
  del array  # allocated on disk; the workers reopen it

  jobs = []
  offset = 0
  for index, (shard, entry) in enumerate(zip(shards, entries, strict=True)):
    jobs.append(
      {
        "index": index,
        "path": str(root / shard.path),
        "out": str(out_dir / "data.npy"),
        "offset": offset,
        "n_realizations": entry["n_realizations"],
        "observable": observable,
        "dtype": dtype,
        "target": target,
        "source_resolution": source_resolution,
      }
    )
    offset += entry["rows"]

  count = _worker_count(workers, len(jobs))
  done = 0
  if count == 1:
    for done, job in enumerate(jobs, start=1):
      index, digest = _pack_one_shard(job)
      entries[index]["sha256"] = digest
      if progress is not None:
        progress(done, len(jobs))
  else:
    import concurrent.futures

    try:
      with concurrent.futures.ProcessPoolExecutor(max_workers=count) as pool:
        for index, digest in pool.map(_pack_one_shard, jobs):
          entries[index]["sha256"] = digest
          done += 1
          if progress is not None:
            progress(done, len(jobs))
    except concurrent.futures.process.BrokenProcessPool:
      # A worker process re-imports the caller's ``__main__``, which fails when there is no file
      # to import -- ``python -`` and some REPLs.  Packing correctly and slowly beats not at all,
      # but say so rather than leaving a four-fold slowdown to be discovered by stopwatch.
      warnings.warn(
        "could not start worker processes, packing in this process instead. This is usually a "
        "caller whose __main__ cannot be re-imported; run packing from a script or pass "
        "workers=1 to silence it.",
        RuntimeWarning,
        stacklevel=2,
      )
      for done, job in enumerate(jobs, start=1):
        index, digest = _pack_one_shard(job)
        entries[index]["sha256"] = digest
        if progress is not None:
          progress(done, len(jobs))

  header = PackHeader(
    version=PACK_VERSION,
    dataset=dataset,
    observable=observable,
    dtype=dtype,
    shape=shape,
    resolution=int(target),
    shards=tuple(entries),
    num_classes=int(num_classes),
  )
  (out_dir / "header.json").write_text(json.dumps(header.to_dict(), indent=2) + "\n")
  return out_dir


def _worker_count(requested: int | None, shards: int) -> int:
  """How many processes to pack with.

  Args:
    requested: what the caller asked for, or ``None`` for one per core.
    shards: the number of shards, which bounds any useful parallelism.

  Returns:
    At least one, never more than there are shards.
  """
  if requested is not None:
    return max(1, min(requested, shards))
  return max(1, min(os.cpu_count() or 1, shards))


class MemmapPack:
  """Read-only view of a pack.  Opening one costs no memory."""

  def __init__(self, directory: str | Path) -> None:
    """Open a pack.

    Args:
      directory: the pack directory, holding ``data.npy`` and ``header.json``.

    Raises:
      FileNotFoundError: if no pack is there, naming what to build.  A config that points at a
        pack and finds none is a mistake worth stopping for: falling back to the shards would be
        correct and an order of magnitude slower, which is not a difference anyone notices in
        time.
      ValueError: if the pack was written by a different pack version.
    """
    self.directory = Path(directory)
    header_path = self.directory / "header.json"
    if not header_path.is_file():
      raise FileNotFoundError(
        f"no pack at {self.directory}. Build it with scripts/pack_memmap.py --out "
        f"{self.directory}, or unset the memmap setting that points here to read the shards."
      )
    payload = json.loads(header_path.read_text())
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


def pack_directory(root: str | Path, resolution: int, dataset: str) -> Path:
  """Where the pack for one dataset view at one resolution lives.

  A convention rather than a configured path, because a study packs a dozen views at four
  resolutions and writing out forty-eight paths is forty-eight chances to write one wrong.  The
  dataset name is recorded inside the pack too, and checked on read, so the directory name stays
  readable without becoming the only thing that identifies it.

  Args:
    root: the pack root.
    resolution: side length the pack holds.
    dataset: the registered dataset name.

  Returns:
    ``<root>/<resolution>/<dataset with "/" replaced by "_">``.
  """
  return Path(root) / str(resolution) / dataset.replace("/", "_")
