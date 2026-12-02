"""Random-access reads over a set of HDF5 shards.

Grain expects a source with ``__len__`` and ``__getitem__``, and it will call that from worker
*processes*.  That makes h5py's threading and forking behaviour the central constraint here, and it
is worth being explicit about why the handle handling looks the way it does:

* **An HDF5 handle must not cross a fork.**  A file opened in the parent and inherited by a child
  shares file-descriptor offsets and libhdf5's internal cache; reads then return corrupt data or
  fail outright, intermittently, under load.  So handles are opened *lazily*, on first access, and
  cached against the owning process id -- a child never inherits a usable handle, it opens its own.
* **The source must pickle.**  Grain sends it to workers, and an open handle is not picklable.
  ``__getstate__`` drops the cache.

The flat index space is deliberately arithmetic rather than a materialised list: a real dataset is
thirteen shards of a few thousand samples each, and turning that into a Python list of tuples costs
memory in every worker for no benefit.
"""

from __future__ import annotations

import dataclasses
import math
import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from csc.data.format import LEGACY_DATASET, PILOT_DATASET, SYMBOL_DATASET
from csc.data.manifest import DatasetManifest, ShardSpec

__all__ = ["HDF5ShardSource", "MemmapShardSource", "ShardIndex", "SymbolRecord"]


@dataclasses.dataclass(frozen=True)
class SymbolRecord:
  """One received symbol, plus everything needed to label, slice and condition on it.

  Fields stay ``numpy`` and complex at this stage: choosing the observable (intensity, amplitude,
  phase) is a recorded experimental decision made by a transform, not something the reader should
  quietly decide.
  """

  field: np.ndarray  # (H, W) complex
  label: int
  log_cn2: float
  shard_id: int
  realization_id: int  # globally unique across shards
  class_index: int
  realization: int = -1
  seed: int = -1
  pilots: np.ndarray | None = None  # (P, H, W) complex, same medium as `field`

  @property
  def resolution(self) -> int:
    return int(self.field.shape[-1])


class ShardIndex:
  """Maps a flat index onto ``(shard, realization, class)``.

  Pure arithmetic, no I/O, so the index logic is testable on its own -- and the off-by-one that
  would silently mislabel every sample in a shard is caught without touching a file.
  """

  def __init__(self, shards: Sequence[ShardSpec]) -> None:
    if not shards:
      raise ValueError("a source needs at least one shard")
    self.shards = tuple(shards)
    self.sizes = tuple(s.num_samples for s in shards)
    # Exclusive prefix sums: `offsets[i]` is the flat index of shard i's first sample.
    offsets = [0]
    for size in self.sizes:
      offsets.append(offsets[-1] + size)
    self.offsets = tuple(offsets)
    self.total = offsets[-1]

    # Realization ids are made globally unique so that a leakage check can compare a target
    # against its references across shards, not just within one.
    realization_offsets = [0]
    for shard in shards:
      realization_offsets.append(realization_offsets[-1] + shard.n_realizations)
    self.realization_offsets = tuple(realization_offsets)

  def __len__(self) -> int:
    return self.total

  def locate(self, index: int) -> tuple[int, int, int]:
    """``flat index -> (shard_id, realization, class_index)``."""
    if not 0 <= index < self.total:
      raise IndexError(f"index {index} out of range for {self.total} samples")
    # Linear scan over shards: there are a dozen of them, and bisect would be slower for that.
    shard_id = 0
    while index >= self.offsets[shard_id + 1]:
      shard_id += 1
    local = index - self.offsets[shard_id]
    num_classes = self.shards[shard_id].num_classes
    return shard_id, local // num_classes, local % num_classes

  def flatten(self, shard_id: int, realization: int, class_index: int) -> int:
    """The inverse of :meth:`locate`."""
    shard = self.shards[shard_id]
    if not 0 <= realization < shard.n_realizations:
      raise IndexError(f"realization {realization} out of range for shard {shard_id}")
    if not 0 <= class_index < shard.num_classes:
      raise IndexError(f"class {class_index} out of range for shard {shard_id}")
    return self.offsets[shard_id] + realization * shard.num_classes + class_index

  def shard_slice(self, shard_id: int) -> tuple[int, int]:
    """Half-open flat-index range covering one shard."""
    return self.offsets[shard_id], self.offsets[shard_id + 1]

  def global_realization(self, shard_id: int, realization: int) -> int:
    return self.realization_offsets[shard_id] + realization


class HDF5ShardSource:
  """A grain ``RandomAccessDataSource`` over a list of shards."""

  def __init__(
    self,
    shards: Sequence[ShardSpec],
    *,
    root: str | Path = ".",
    load_pilots: bool = False,
    rdcc_nbytes: int = 64 << 20,
  ) -> None:
    self.index = ShardIndex(shards)
    self.root = str(root)
    self.load_pilots = load_pilots
    self.rdcc_nbytes = rdcc_nbytes

    if load_pilots:
      missing = [s.path for s in shards if not s.has_pilots]
      if missing:
        raise ValueError(
          "pilot beams were requested but these shards carry none: "
          f"{', '.join(missing[:3])}"
          + (" ..." if len(missing) > 3 else "")
          + ". Reference beams have to be simulated through the symbol's own medium at "
          "generation time; they cannot be recovered afterwards."
        )

    resolutions = {s.resolution for s in shards}
    if len(resolutions) > 1:
      raise ValueError(
        f"shards mix resolutions {sorted(resolutions)}; batching needs one shape. Filter "
        "the manifest to a single resolution, or downsample at generation time."
      )
    class_counts = {s.num_classes for s in shards}
    if len(class_counts) > 1:
      raise ValueError(f"shards mix class counts {sorted(class_counts)}")

    self.resolution = resolutions.pop()
    self.num_classes = class_counts.pop()

    # Opened lazily, per process.  See the module docstring.
    self._handles: dict[str, h5py.File] = {}
    self._mmap_cache: dict[int, dict[str, Any]] = {}
    self._owner_pid: int | None = None
    self._lock = threading.Lock()

  # -- lifecycle ---------------------------------------------------------

  def __getstate__(self) -> dict[str, Any]:
    """Drop open handles before pickling to a worker process."""
    state = self.__dict__.copy()
    state["_handles"] = {}
    state["_mmap_cache"] = {}
    state["_owner_pid"] = None
    state["_lock"] = None
    return state

  def __setstate__(self, state: dict[str, Any]) -> None:
    self.__dict__.update(state)
    self._mmap_cache = {}
    self._lock = threading.Lock()

  def close(self) -> None:
    for handle in self._handles.values():
      handle.close()
    self._handles = {}
    self._mmap_cache = {}
    self._owner_pid = None

  def _file(self, shard_id: int) -> h5py.File:
    """The open handle for a shard, opening it in this process if necessary."""
    pid = os.getpid()
    if self._owner_pid != pid:
      # A fork happened.  The inherited handles belong to the parent and are unsafe to use,
      # so abandon them without closing -- closing would corrupt the parent's own state.
      self._handles = {}
      self._mmap_cache = {}
      self._owner_pid = pid

    spec = self.index.shards[shard_id]
    path = spec.path if Path(spec.path).is_absolute() else str(Path(self.root) / spec.path)
    handle = self._handles.get(path)
    if handle is None:
      with self._lock:
        handle = self._handles.get(path)
        if handle is None:
          handle = h5py.File(path, "r", rdcc_nbytes=self.rdcc_nbytes)
          self._handles[path] = handle
    return handle

  def _arrays(self, shard_id: int) -> dict[str, Any]:
    """Return fast zero-copy memmap views (or h5py datasets if chunked) for ``shard_id``."""
    pid = os.getpid()
    if self._owner_pid != pid:
      self._handles = {}
      self._mmap_cache = {}
      self._owner_pid = pid
    cached = self._mmap_cache.get(shard_id)
    if cached is not None:
      return cached

    handle = self._file(shard_id)
    spec = self.index.shards[shard_id]
    path = spec.path if Path(spec.path).is_absolute() else str(Path(self.root) / spec.path)

    def _as_fast_view(ds: h5py.Dataset) -> Any:
      if ds.chunks is None and ds.compression is None:
        offset = ds.id.get_offset()
        if offset is not None and offset > 0:
          return np.memmap(path, dtype=ds.dtype, mode="r", offset=offset, shape=ds.shape)
      return ds

    with self._lock:
      cached = self._mmap_cache.get(shard_id)
      if cached is None:
        sym_name = SYMBOL_DATASET if SYMBOL_DATASET in handle else LEGACY_DATASET
        entry: dict[str, Any] = {
          "symbol": _as_fast_view(handle[sym_name]),
          "pilot": _as_fast_view(handle[PILOT_DATASET]) if PILOT_DATASET in handle else None,
          "seeds": np.asarray(handle["seeds"][:]) if "seeds" in handle else None,
        }
        self._mmap_cache[shard_id] = entry
        cached = entry
    return cached

  # -- source protocol ---------------------------------------------------

  def __len__(self) -> int:
    return len(self.index)

  def __repr__(self) -> str:
    # Grain uses `repr` as part of its checkpoint identity, so it must be stable and describe
    # the data rather than the object address.
    return (
      f"HDF5ShardSource(shards={len(self.index.shards)}, samples={len(self)}, "
      f"resolution={self.resolution}, pilots={self.load_pilots})"
    )

  def __getitem__(self, index: int) -> SymbolRecord:
    shard_id, realization, class_index = self.index.locate(int(index))
    return self._read(shard_id, realization, class_index)

  # -- reads -------------------------------------------------------------

  def _read(self, shard_id: int, realization: int, class_index: int) -> SymbolRecord:
    spec = self.index.shards[shard_id]
    views = self._arrays(shard_id)
    field = views["symbol"][realization, class_index]

    pilots = None
    if self.load_pilots and views["pilot"] is not None:
      pilots = views["pilot"][realization, class_index]

    seed = -1
    if views["seeds"] is not None:
      seed = int(views["seeds"][realization, class_index])

    return SymbolRecord(
      field=np.asarray(field),
      label=int(class_index),
      log_cn2=math.log10(spec.cn2),
      shard_id=int(shard_id),
      realization_id=self.index.global_realization(shard_id, realization),
      class_index=int(class_index),
      realization=int(realization),
      seed=seed,
      pilots=None if pilots is None else np.asarray(pilots),
    )

  def read_field(self, shard_id: int, realization: int, class_index: int) -> np.ndarray:
    """Read one field without building a record.

    Used by the conditioning sampler for the ``same_cn2`` and ``global`` scopes, which need an
    arbitrary symbol rather than a whole labelled record.
    """
    return np.asarray(self._arrays(shard_id)["symbol"][realization, class_index])

  def read_pilot(
    self, shard_id: int, realization: int, class_index: int, pilot_index: int
  ) -> np.ndarray:
    """Read one pilot beam from ``psi_pilot`` without building a full record."""
    return np.asarray(self._arrays(shard_id)["pilot"][realization, class_index, pilot_index])

  def shard_of(self, index: int) -> ShardSpec:
    return self.index.shards[self.index.locate(int(index))[0]]

  @classmethod
  def from_manifest(
    cls, manifest: DatasetManifest, shards: Sequence[ShardSpec], **kwargs: Any
  ) -> HDF5ShardSource:
    """Build a source for a manifest-selected subset of shards."""
    return cls(shards, root=manifest.root, **kwargs)


class MemmapShardSource:
  """A grain source over a packed memmap, exposing the same surface as :class:`HDF5ShardSource`.

  The pack already holds the observable, at the resolution it was packed for, so a pipeline
  reading one skips both ``ToObservable`` and ``Resize``.  That is the whole reason it exists:
  reading a 500px complex frame and area-averaging it to 100px costs about 0.8 ms per sample,
  against 0.001 ms to read a packed 100px float16 frame, and the difference is paid on every
  sample of every epoch of every job.

  The row order is the flat ``(shard, realization, class)`` order :class:`ShardIndex` computes, so
  an index means the same sample here as it does over the shards themselves.

  Attributes:
    index: the flat index over the packed shards.
    pack: the open pack.
    resolution: side length of a packed frame.
    num_classes: symbols per realization.
    observable: what the frames hold, so nothing derives it a second time.
    load_pilots: always ``False``; a pack stores no pilot beams.
  """

  def __init__(
    self,
    shards: Sequence[ShardSpec],
    pack,
    *,
    root: str | Path = ".",
    dataset: str | None = None,
  ) -> None:
    """Bind a pack to the shards it was built from.

    Args:
      shards: the shards the pack covers, in packing order.
      pack: an open :class:`csc.data.memmap.MemmapPack`.
      root: directory the shard paths are relative to, kept for parity with the HDF5 source.
      dataset: the registered view being read.  When both this and the pack record a name, they
        must agree -- a pack of the wrong view has the right shape and the wrong samples.

    Raises:
      ValueError: if the pack does not cover exactly these shards, in this order, or was built
        from a different dataset view.
    """
    self.index = ShardIndex(shards)
    self.root = str(root)
    self.pack = pack
    self.load_pilots = False
    self.resolution = int(pack.header.resolution)
    self.num_classes = int(pack.header.num_classes)
    self.observable = str(pack.header.observable)

    packed_dataset = getattr(pack.header, "dataset", "")
    if dataset and packed_dataset and packed_dataset != dataset:
      raise ValueError(
        f"the pack at {getattr(pack, 'directory', '?')} was built from {packed_dataset!r} but "
        f"{dataset!r} was requested. These select different samples; pack the view you mean."
      )

    packed = [entry["path"] for entry in pack.header.shards]
    wanted = [str(s.path) for s in shards]
    if packed != wanted:
      raise ValueError(
        f"the pack covers {len(packed)} shards and this dataset selects {len(wanted)}, or they "
        "are in a different order; a pack is a cache of one shard list. Repack for this "
        "dataset, or point at the pack that matches it."
      )
    if len(pack) != len(self.index):
      raise ValueError(
        f"pack holds {len(pack)} rows but the shards describe {len(self.index)} samples"
      )

  def __len__(self) -> int:
    """Number of samples.

    Returns:
      The flat sample count.
    """
    return len(self.index)

  def __repr__(self) -> str:
    """Stable description, used by grain as part of a checkpoint's identity.

    Returns:
      A string naming the shard count, sample count and geometry.
    """
    return (
      f"MemmapShardSource(shards={len(self.index.shards)}, samples={len(self)}, "
      f"resolution={self.resolution}, observable={self.observable})"
    )

  def __getitem__(self, index: int) -> SymbolRecord:
    """One sample.

    Args:
      index: flat sample index.

    Returns:
      The record, whose ``field`` is the stored observable rather than a complex field.
    """
    shard_id, realization, class_index = self.index.locate(int(index))
    spec = self.index.shards[shard_id]
    return SymbolRecord(
      field=self.read_field(shard_id, realization, class_index),
      label=int(class_index),
      log_cn2=math.log10(spec.cn2),
      shard_id=int(shard_id),
      realization_id=self.index.global_realization(shard_id, realization),
      class_index=int(class_index),
      realization=int(realization),
      seed=-1,
      pilots=None,
    )

  def read_field(self, shard_id: int, realization: int, class_index: int) -> np.ndarray:
    """One frame, without building a record.

    Args:
      shard_id: which shard.
      realization: realization within the shard.
      class_index: symbol within the realization.

    Returns:
      ``(H, W, 1)`` float32 -- the packed observable, widened from its storage dtype.
    """
    row = self.pack.row_of(shard_id, realization, class_index)
    return np.asarray(self.pack[row], dtype=np.float32)

  def shard_of(self, index: int) -> ShardSpec:
    """The shard a flat index falls in.

    Args:
      index: flat sample index.

    Returns:
      Its shard.
    """
    return self.index.shards[self.index.locate(int(index))[0]]

  def close(self) -> None:
    """Release the mapping.  Present for parity with the HDF5 source."""
    self.pack = None
