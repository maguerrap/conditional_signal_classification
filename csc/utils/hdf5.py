"""HDF5 conveniences shared by the dataset, curve and results writers.

Three problems recur across all three of them and are solved once here:

1. **Attribute round-tripping.**  HDF5 attributes are flat and typed; configs are nested and
   contain ``None``.  :func:`write_attrs` / :func:`read_attrs` flatten with a separator and encode
   the awkward cases, so ``read_attrs(write_attrs(d)) == d`` for any JSON-shaped ``d``.

2. **Strings.**  h5py returns ``bytes`` for variable-length strings, which silently poisons every
   downstream comparison (``labels[0] == "0001"`` is ``False``).  Reads decode.

3. **Concurrent readers.**  Training curves must be inspectable while the run is in progress, which
   means SWMR.  :func:`open_read` handles the case where the writer has not yet enabled it.

Only ``h5py`` and ``numpy`` are imported, so this module is usable from the offline analysis
notebook with no accelerator stack present.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np

__all__ = [
  "SEP",
  "append_to_dataset",
  "create_growable",
  "decode",
  "flatten",
  "open_read",
  "read_attrs",
  "unflatten",
  "write_attrs",
]

#: Separator used to flatten nested keys into HDF5 attribute names.
SEP = "/"

# HDF5 variable-length strings cannot contain embedded NULs, so the sentinels below use a
# printable prefix instead.  It is deliberately ugly to make an accidental collision with real
# metadata implausible.
_NONE = "__csc_none__"
_JSON = "__csc_json__:"


def flatten(data: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
  """Flatten nested mappings into ``a/b/c`` keys.

  Lists are left intact: HDF5 attributes hold sequences fine, and flattening them would turn a
  four-element list into four attributes nobody can reassemble.

  Args:
    data: the nested mapping to flatten.
    prefix: key prefix for recursion; callers pass nothing.

  Returns:
    A flat mapping whose keys are ``/``-joined paths.
  """
  out: dict[str, Any] = {}
  for key, value in data.items():
    if SEP in key:
      raise ValueError(f"attribute key {key!r} may not contain {SEP!r}")
    path = f"{prefix}{key}"
    if isinstance(value, Mapping):
      out.update(flatten(value, prefix=f"{path}{SEP}"))
    else:
      out[path] = value
  return out


def unflatten(data: Mapping[str, Any]) -> dict[str, Any]:
  """Inverse of :func:`flatten`.

  Args:
    data: a flat mapping with ``/``-joined keys.

  Returns:
    The nested mapping that produced it.
  """
  out: dict[str, Any] = {}
  for path, value in data.items():
    parts = path.split(SEP)
    cursor = out
    for part in parts[:-1]:
      cursor = cursor.setdefault(part, {})
      if not isinstance(cursor, dict):
        raise ValueError(f"conflicting attribute structure at {path!r}")
    cursor[parts[-1]] = value
  return out


def _encode(value: Any) -> Any:
  """Turn a Python value into something HDF5 attributes accept, losslessly.

  ``None`` and sequences get printable sentinels rather than NUL bytes, which h5py rejects, and
  JSON rather than numpy arrays, which make a dict comparison ambiguous.

  Args:
    value: the value to encode.

  Returns:
    A string, number or bool that h5py will store.
  """
  if value is None:
    return _NONE
  if isinstance(value, np.ndarray):
    return value
  if isinstance(value, (str, bool, int, float, np.generic)):
    return value
  if isinstance(value, Sequence):
    return _JSON + json.dumps(list(value))
  return _JSON + json.dumps(value)


def _decode(value: Any) -> Any:
  """Undo :func:`_encode` for one attribute value.

  Args:
    value: the raw value read back from h5py.

  Returns:
    The original Python value.
  """
  value = decode(value)
  if isinstance(value, str):
    if value == _NONE:
      return None
    if value.startswith(_JSON):
      return json.loads(value[len(_JSON) :])
  return value


def decode(value: Any) -> Any:
  """Recursively turn h5py ``bytes`` into ``str``, leaving everything else alone.

  Args:
    value: a value, list or mapping read back from HDF5.

  Returns:
    The same structure with byte strings decoded as UTF-8.
  """
  if isinstance(value, bytes):
    return value.decode("utf-8")
  if isinstance(value, np.ndarray):
    if value.dtype.kind in ("S", "O"):
      return np.array([decode(v) for v in value.tolist()], dtype=object)
    return value
  if isinstance(value, (list, tuple)):
    return type(value)(decode(v) for v in value)
  return value


def write_attrs(target: h5py.Group | h5py.Dataset, data: Mapping[str, Any]) -> None:
  """Write a nested mapping as flattened HDF5 attributes.

  Args:
    target: the group or dataset to annotate.
    data: the nested mapping to store.
  """
  for key, value in flatten(data).items():
    target.attrs[key] = _encode(value)


def read_attrs(source: h5py.Group | h5py.Dataset) -> dict[str, Any]:
  """Read HDF5 attributes back into the nested mapping that produced them.

  Args:
    source: the group or dataset to read.

  Returns:
    The nested mapping, with encodings undone.
  """
  return unflatten({key: _decode(value) for key, value in source.attrs.items()})


def open_read(path: str | Path, *, swmr: bool = True) -> h5py.File:
  """Open a file for reading, preferring SWMR.

  Single-writer/multiple-reader is what makes a training curve inspectable while the run that
  writes it is still going.  Files not written in SWMR mode open normally.

  Args:
    path: the file to open.
    swmr: request single-writer/multiple-reader mode.

  Returns:
    An open read-only file handle.
  """
  path = Path(path)
  if swmr:
    try:
      return h5py.File(path, "r", libver="latest", swmr=True)
    except (OSError, ValueError):
      pass
  return h5py.File(path, "r")


def create_growable(
  group: h5py.Group,
  name: str,
  *,
  shape: tuple[int, ...],
  dtype: Any,
  chunks: tuple[int, ...] | None = None,
  compression: str | None = None,
) -> h5py.Dataset:
  """Create a dataset that can grow along axis 0, for append-as-you-go writers.

  Args:
    group: where to create the dataset.
    name: dataset name within the group.
    shape: the shape of one row, excluding the growable axis.
    dtype: element type.
    chunks: chunk shape, or ``None`` to let h5py choose.
    compression: compression filter, or ``None``.

  Returns:
    The created dataset, resizable along axis 0.
  """
  return group.create_dataset(
    name,
    shape=(0, *shape),
    maxshape=(None, *shape),
    dtype=dtype,
    chunks=chunks or (1, *shape) if shape else (1024,),
    compression=compression,
  )


def append_to_dataset(dataset: h5py.Dataset, values: Any) -> None:
  """Append ``values`` along axis 0 of a growable dataset.

  Args:
    dataset: a dataset created by :func:`create_growable`.
    values: the rows to append.
  """
  values = np.asarray(values)
  if values.ndim == dataset.ndim - 1:
    values = values[None, ...]
  n = values.shape[0]
  dataset.resize(dataset.shape[0] + n, axis=0)
  dataset[-n:] = values
