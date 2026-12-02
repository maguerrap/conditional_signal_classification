"""Reading results back, offline.

This module imports **only** ``h5py`` and ``numpy``.  No JAX, no flax, no grain -- and no pandas --
so the analysis notebook runs on a laptop against a synced ``runs/`` directory, which is where the
plots for a paper actually get made.  ``tests/test_eval_io.py`` asserts the absence of all of them
in a fresh interpreter, because an accidental import here would break that quietly.

The tidy table is the interface.  :func:`load_results` returns one *column* per field and one row
per ``(run, dataset, metric)``, so comparing thirty runs is a mask over an array rather than thirty
traversals of a group hierarchy.  :func:`select` and :func:`pivot` cover the two things anyone
actually does with such a table -- filter it, and lay one metric out as runs against turbulence
level -- so plotting needs nothing beyond numpy and matplotlib.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import h5py
import numpy as np

__all__ = [
  "load_confusion",
  "load_curve",
  "load_meta",
  "load_per_class",
  "load_per_mode",
  "load_predictions",
  "load_results",
  "paired_correctness",
  "pivot",
  "read_attrs_of",
  "scan",
  "select",
]

#: A column-oriented table: equal-length arrays keyed by column name.  Filter it with a boolean
#: mask over any column, or use :func:`select` and :func:`pivot`.
Table = dict[str, np.ndarray]


def _decode(value: Any) -> Any:
  if isinstance(value, bytes):
    return value.decode("utf-8")
  return value


def read_attrs_of(path: str | Path) -> dict[str, Any]:
  """The run-identifying attributes of one ``results.h5``."""
  with h5py.File(path, "r") as handle:
    return {key: _decode(value) for key, value in handle.attrs.items()}


def _column_stack(blocks: list[Table]) -> Table:
  """Concatenate column tables that may not agree on their columns.

  Runs from different sweeps carry different attributes -- an older run has no ``scope``, a
  conditional one has no ``oracle`` -- and refusing to stack them would make the common case
  (point the notebook at ``runs/`` and compare everything) fail on the first mismatch.  Missing
  entries are filled with ``nan`` for numeric columns and ``""`` for text, which is what a
  a mask over the column expects.
  """
  if not blocks:
    return {}
  lengths = [len(next(iter(block.values()))) for block in blocks]
  names: list[str] = []
  for block in blocks:
    names.extend(name for name in block if name not in names)

  out: Table = {}
  for name in names:
    present = [block[name] for block in blocks if name in block]
    numeric = all(array.dtype.kind in "fiub" for array in present)
    pieces = []
    for block, length in zip(blocks, lengths, strict=True):
      if name in block:
        pieces.append(np.asarray(block[name]))
      else:
        pieces.append(np.full(length, np.nan if numeric else ""))
    out[name] = np.concatenate([np.asarray(piece) for piece in pieces])
  return out


def _sort_table(table: Table, by: str) -> Table:
  if by not in table:
    return table
  order = np.argsort(table[by], kind="stable")
  return {name: column[order] for name, column in table.items()}


def scan(root: str | Path, *, pattern: str = "**/results.h5") -> Table:
  """Find every results file under ``root`` and describe the runs.

  One row per file, with the attributes that identify it -- experiment, model, conditioning,
  seed, checkpoint step -- plus the path.  Masking this table is how the notebook narrows a
  directory of thirty runs to the six it wants to plot.
  """
  blocks: list[Table] = []
  for path in sorted(Path(root).glob(pattern)):
    try:
      attrs = read_attrs_of(path)
    except OSError:  # pragma: no cover - a partially written file mid-sweep
      continue
    row = {**attrs, "path": str(path)}
    blocks.append({key: np.asarray([value]) for key, value in row.items()})
  return _sort_table(_column_stack(blocks), "run_id")


def load_results(paths: str | Path | Iterable[str | Path], *, add_attrs: bool = True) -> Table:
  """Load one or many ``results.h5`` into a single tidy table.

  Columns: ``dataset``, ``cn2``, ``metric``, ``value``, ``ci_low``, ``ci_high``, ``path``, plus
  the run's identifying attributes when ``add_attrs`` is set.  Stacking across runs is what a
  comparison figure needs; :func:`select` and :func:`pivot` turn it into one.
  """
  if isinstance(paths, (str, Path)):
    paths = [paths]

  blocks: list[Table] = []
  for path in paths:
    with h5py.File(path, "r") as handle:
      if "table" not in handle:
        raise ValueError(f"{path} has no /table; it was written by an older version of the writer")
      table = handle["table"][:]
      attrs = {key: _decode(value) for key, value in handle.attrs.items()}

    n = len(table)
    block: Table = {
      "dataset": np.asarray([_decode(v) for v in table["dataset"]]),
      "cn2": np.asarray(table["cn2"]),
      "metric": np.asarray([_decode(v) for v in table["metric"]]),
      "value": np.asarray(table["value"]),
      "ci_low": np.asarray(table["ci_low"]),
      "ci_high": np.asarray(table["ci_high"]),
      "path": np.full(n, str(path)),
    }
    if add_attrs:
      for key, value in attrs.items():
        if key not in ("config_json",) and np.ndim(value) == 0:
          block[key] = np.full(n, value)
    blocks.append(block)

  if not blocks:
    raise ValueError("no results files were given")
  return _column_stack(blocks)


def load_confusion(path: str | Path, dataset: str) -> dict[str, np.ndarray]:
  """The raw and row-normalised confusion matrices for one dataset."""
  with h5py.File(path, "r") as handle:
    group = handle[f"confusion/{dataset}"]
    return {name: group[name][:] for name in group}


def load_curve(path: str | Path, kind: str, dataset: str) -> dict[str, np.ndarray]:
  """One stored curve -- ``reliability``, ``risk_coverage``, ``error_hamming``."""
  with h5py.File(path, "r") as handle:
    group = handle[f"curves/{kind}/{dataset}"]
    return {name: group[name][:] for name in group}


def load_per_class(path: str | Path, dataset: str) -> dict[str, np.ndarray]:
  with h5py.File(path, "r") as handle:
    group = handle[f"per_class/{dataset}"]
    return {name: group[name][:] for name in group}


def load_per_mode(path: str | Path, dataset: str) -> dict[str, np.ndarray]:
  with h5py.File(path, "r") as handle:
    group = handle[f"per_mode/{dataset}"]
    return {name: group[name][:] for name in group}


def load_meta(path: str | Path) -> dict[str, Any]:
  """Class labels, mode indices, dataset names and their turbulence strengths."""
  with h5py.File(path, "r") as handle:
    group = handle["meta"]
    return {
      "class_labels": [_decode(v) for v in group["class_labels"][:]],
      "mode_pl": group["mode_pl"][:],
      "dataset_names": [_decode(v) for v in group["dataset_names"][:]],
      "cn2": group["cn2"][:],
      "n_samples": group["n_samples"][:],
    }


def load_predictions(path: str | Path, dataset: str) -> dict[str, np.ndarray]:
  """Per-sample logits and targets for one dataset.

  This is what makes a paired significance test between two runs possible offline: load both,
  compare ``pred == targets`` element-wise, and run McNemar -- no model, no GPU.
  """
  with h5py.File(path, "r") as handle:
    group = handle[f"datasets/{dataset}"]
    return {name: group[name][:] for name in group}


def paired_correctness(
  path_a: str | Path, path_b: str | Path, dataset: str
) -> tuple[np.ndarray, np.ndarray]:
  """Per-sample correctness for two runs on the same dataset, ready for McNemar.

  Refuses to compare runs whose targets differ: the pairing is the whole point of the test, and
  silently comparing two different evaluation sets would produce a confident, meaningless
  p-value.
  """
  first = load_predictions(path_a, dataset)
  second = load_predictions(path_b, dataset)
  if not np.array_equal(first["targets"], second["targets"]):
    raise ValueError(
      f"the two runs were evaluated on different samples for {dataset!r}; a paired test "
      "needs the same evaluation set in the same order"
    )
  return first["pred"] == first["targets"], second["pred"] == second["targets"]


def select(table: Table, **equals: object) -> Table:
  """Rows where every named column equals the given value.

  ``select(results, metric="accuracy", run_id="cnn_baseline")`` is the whole query language, and
  it is enough: the table is already tidy, so every question is a conjunction of equalities
  followed by a sort.  Pass a list or tuple to match any of several values.
  """
  if not table:
    return {}
  length = len(next(iter(table.values())))
  mask = np.ones(length, dtype=bool)
  for name, wanted in equals.items():
    if name not in table:
      raise KeyError(f"no column {name!r}; the table has {sorted(table)}")
    column = table[name]
    if isinstance(wanted, (list, tuple, set)):
      mask &= np.isin(column, list(wanted))
    else:
      mask &= column == wanted
  return {name: column[mask] for name, column in table.items()}


def pivot(
  table: Table, *, index: str = "cn2", column: str = "run_id", value: str = "value"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Lay a tidy table out as a matrix: ``(index_values, column_values, matrix)``.

  The shape a comparison plot wants -- turbulence level down the rows, run across the columns.
  Missing combinations come back as ``nan`` rather than raising, because a sweep in progress
  genuinely has holes and a half-finished figure is more useful than an exception.

  Filter to one metric first; pivoting a table that still holds forty metrics would silently pick
  an arbitrary one per cell.

  Floating-point index columns are grouped with a relative tolerance rather than by exact bits.
  Turbulence levels are physical quantities that reach this table through several code paths --
  stored in a shard, averaged, written, read back -- and any of those can move the last digit.
  Grouping on exact equality then splits one level into two rows, each half empty, which looks
  like missing data rather than like a rounding difference.
  """
  rows = _unique_physical(table[index])
  cols = np.unique(table[column])
  matrix = np.full((len(rows), len(cols)), np.nan)
  col_of = {v: i for i, v in enumerate(cols.tolist())}
  numeric = rows.dtype.kind == "f"

  for r, c, v in zip(table[index], table[column], table[value], strict=True):
    row_index = int(np.argmin(np.abs(rows - r))) if numeric else int(np.flatnonzero(rows == r)[0])
    matrix[row_index][col_of[c.item() if hasattr(c, "item") else c]] = v
  return rows, cols, matrix


def _unique_physical(values: np.ndarray, *, rel: float = 1e-4) -> np.ndarray:
  """Distinct values, treating floats that agree to ``rel`` as one.

  Returns the mean of each cluster, so the label is not an arbitrary member of it.

  The tolerance is set by how close two *physically distinct* turbulence levels can be, not by
  float precision.  Adjacent levels on the Cn2 grid differ by a factor of about 1.4, so 1e-4 is
  four orders of magnitude below anything that could merge two real levels -- while being loose
  enough to absorb a float32 round trip, which through a log and back can move a value by 2e-6.
  An earlier 1e-6 was tight enough to split one level in two whenever results written before and
  after the float32 fix were compared in the same table.
  """
  if values.dtype.kind != "f":
    return np.unique(values)

  ordered = np.sort(values)
  clusters: list[list[float]] = []
  for value in ordered:
    if clusters and abs(value - clusters[-1][-1]) <= rel * max(abs(value), abs(clusters[-1][-1])):
      clusters[-1].append(float(value))
    else:
      clusters.append([float(value)])
  return np.array([float(np.mean(c)) for c in clusters])
