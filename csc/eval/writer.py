"""Writing evaluation results to HDF5.

Two files come out of an evaluation, and they answer different questions.

``results.h5`` is the *analysis* artefact: every metric, per turbulence level, with confidence
intervals, plus the curves a paper figure needs.  It carries a tidy long-format ``/table`` so the
offline notebook can load a hundred runs into one flat table without knowing anything about the
group layout.

``predictions.h5`` is the *raw* artefact: per-sample logits and targets.  It exists so that a new
metric, a new figure, or a McNemar test between two runs never requires re-running a model.  That
is what made the legacy evaluation need two full passes over the test set -- one script for the
accuracy, another for the confusion matrix -- and adding a third metric would have meant a third.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np

from csc.eval.metrics.bootstrap import ConfidenceInterval
from csc.eval.predict import Predictions
from csc.utils.hdf5 import write_attrs

__all__ = ["RESULTS_SCHEMA_VERSION", "ResultsWriter", "write_predictions"]

#: Bumped whenever the group layout changes incompatibly.  The reader checks it.
RESULTS_SCHEMA_VERSION = 1

#: Columns of the tidy ``/table``.  ``dataset`` and ``metric`` are variable-length strings.
_TABLE_DTYPE = np.dtype(
  [
    ("dataset", h5py.string_dtype()),
    ("cn2", np.float64),
    ("metric", h5py.string_dtype()),
    ("value", np.float64),
    ("ci_low", np.float64),
    ("ci_high", np.float64),
  ]
)


class ResultsWriter:
  """Builds a ``results.h5`` incrementally, one dataset at a time."""

  def __init__(self, path: str | Path, *, attrs: dict[str, Any] | None = None) -> None:
    self.path = Path(path)
    self.path.parent.mkdir(parents=True, exist_ok=True)
    self._file = h5py.File(self.path, "w")
    self._rows: list[tuple] = []
    write_attrs(self._file, {"schema_version": RESULTS_SCHEMA_VERSION, **(attrs or {})})

  # -- metadata ----------------------------------------------------------

  def write_meta(
    self,
    *,
    class_labels: list[str],
    mode_pl: np.ndarray,
    dataset_names: list[str],
    cn2: np.ndarray,
    n_samples: np.ndarray,
  ) -> None:
    """The facts every plot needs: what the classes are and what each dataset is."""
    group = self._file.require_group("meta")
    group.create_dataset(
      "class_labels", data=np.array(class_labels, dtype=object), dtype=h5py.string_dtype()
    )
    group.create_dataset("mode_pl", data=np.asarray(mode_pl, dtype=np.int32))
    group.create_dataset(
      "dataset_names", data=np.array(dataset_names, dtype=object), dtype=h5py.string_dtype()
    )
    group.create_dataset("cn2", data=np.asarray(cn2, dtype=np.float64))
    group.create_dataset("n_samples", data=np.asarray(n_samples, dtype=np.int64))

  # -- per dataset -------------------------------------------------------

  def write_scalars(
    self,
    dataset: str,
    cn2: float,
    scalars: dict[str, float | ConfidenceInterval],
  ) -> None:
    """Scalar metrics for one dataset, with intervals where they were computed."""
    group = self._file.require_group(f"scalars/{dataset}")
    for name, entry in scalars.items():
      key = name.replace("/", "_")
      if isinstance(entry, ConfidenceInterval):
        value, low, high, n = entry.value, entry.low, entry.high, entry.n_bootstrap
      else:
        value, low, high, n = float(entry), np.nan, np.nan, 0
      node = group.create_dataset(key, data=np.float64(value))
      write_attrs(node, {"ci_low": float(low), "ci_high": float(high), "n_bootstrap": int(n)})
      self._rows.append((dataset, float(cn2), name, float(value), float(low), float(high)))

  def write_per_class(self, dataset: str, scores: dict[str, np.ndarray]) -> None:
    group = self._file.require_group(f"per_class/{dataset}")
    for name, values in scores.items():
      group.create_dataset(name, data=np.asarray(values))

  def write_per_mode(self, dataset: str, scores: dict[str, np.ndarray]) -> None:
    group = self._file.require_group(f"per_mode/{dataset}")
    for name, values in scores.items():
      group.create_dataset(name, data=np.asarray(values, dtype=np.float64))

  def write_confusion(self, dataset: str, counts: np.ndarray, row_norm: np.ndarray) -> None:
    group = self._file.require_group(f"confusion/{dataset}")
    group.create_dataset("counts", data=np.asarray(counts, dtype=np.int64))
    group.create_dataset("row_norm", data=np.asarray(row_norm, dtype=np.float64))

  def write_curve(self, kind: str, dataset: str, curve: dict[str, np.ndarray]) -> None:
    """A named curve -- reliability, risk-coverage, error Hamming -- for one dataset."""
    group = self._file.require_group(f"curves/{kind}/{dataset}")
    for name, values in curve.items():
      group.create_dataset(name, data=np.asarray(values))

  def write_sweep(self, kind: str, dataset: str, sweep: dict[str, np.ndarray]) -> None:
    """A metric swept over an axis: K, or conditioning scope."""
    group = self._file.require_group(f"sweeps/{kind}/{dataset}")
    for name, values in sweep.items():
      data = (
        np.array(values, dtype=object)
        if np.asarray(values).dtype.kind in "US"
        else np.asarray(values)
      )
      dtype = h5py.string_dtype() if data.dtype == object else None
      group.create_dataset(name, data=data, dtype=dtype)

  # -- aggregate ---------------------------------------------------------

  def write_aggregate(self, scalars: dict[str, float | ConfidenceInterval]) -> None:
    """Metrics computed across turbulence levels rather than within one."""
    self.write_scalars_into("aggregate", scalars, dataset="__aggregate__", cn2=np.nan)

  def write_scalars_into(
    self,
    group_name: str,
    scalars: dict[str, float | ConfidenceInterval],
    *,
    dataset: str,
    cn2: float,
  ) -> None:
    group = self._file.require_group(group_name)
    for name, entry in scalars.items():
      key = name.replace("/", "_")
      if isinstance(entry, ConfidenceInterval):
        value, low, high, n = entry.value, entry.low, entry.high, entry.n_bootstrap
      else:
        value, low, high, n = float(entry), np.nan, np.nan, 0
      node = group.create_dataset(key, data=np.float64(value))
      write_attrs(node, {"ci_low": float(low), "ci_high": float(high), "n_bootstrap": int(n)})
      self._rows.append((dataset, float(cn2), name, float(value), float(low), float(high)))

  def write_timing(self, timing: dict[str, float]) -> None:
    group = self._file.require_group("timing")
    for name, value in timing.items():
      group.create_dataset(name, data=np.float64(value))

  # -- lifecycle ---------------------------------------------------------

  def close(self) -> None:
    """Write the tidy table and close.

    The table is the interface the notebook actually uses: one row per (dataset, metric), so a
    hundred runs concatenate into one table without anyone parsing the group hierarchy.
    """
    if self._file:
      table = np.array(self._rows, dtype=_TABLE_DTYPE)
      self._file.create_dataset("table", data=table)
      self._file.close()

  def __enter__(self) -> ResultsWriter:
    return self

  def __exit__(self, *exc: object) -> None:
    self.close()


def write_predictions(
  path: str | Path, by_dataset: dict[str, Predictions], *, attrs: dict[str, Any] | None = None
) -> Path:
  """Store per-sample logits and targets, one group per dataset.

  Logits are stored as float16.  They are only ever used to recompute metrics, a softmax is
  invariant to the precision at this scale, and halving the file size matters when a sweep
  produces thirty of them.
  """
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  with h5py.File(path, "w") as handle:
    write_attrs(handle, {"schema_version": RESULTS_SCHEMA_VERSION, **(attrs or {})})
    for name, predictions in by_dataset.items():
      group = handle.create_group(f"datasets/{name}")
      group.create_dataset("logits", data=predictions.logits.astype(np.float16), compression="gzip")
      group.create_dataset("targets", data=predictions.targets.astype(np.int16))
      group.create_dataset("target_modes", data=predictions.target_modes.astype(np.int8))
      group.create_dataset("pred", data=predictions.predictions.astype(np.int16))
      group.create_dataset("log_cn2", data=predictions.log_cn2.astype(np.float32))
      group.create_dataset("shard_id", data=predictions.shard_id.astype(np.int16))
      group.create_dataset("realization_id", data=predictions.realization_id.astype(np.int32))
      if predictions.cn2_pred is not None:
        group.create_dataset("cn2_pred", data=predictions.cn2_pred.astype(np.float32))
  return path
