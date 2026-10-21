"""Where a run's numbers go: stdout, JSONL, and an HDF5 curve file.

Three sinks because they answer three different questions.  Stdout is for watching a run; the JSONL
is for grepping one; ``curves.h5`` is for plotting many, offline, without importing JAX.

The curve file is written in SWMR mode, so it can be read *while the run is in progress*.  That is
the difference between noticing a diverging run in minute three and noticing it in hour four.

Throughput is logged alongside accuracy, deliberately.  A regression in examples-per-second shows up
in the same notebook as a regression in accuracy, instead of being discovered when a sweep
overruns.
"""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from csc.utils.hdf5 import append_to_dataset, create_growable, write_attrs

__all__ = ["CurveWriter", "JsonlWriter", "RunLogger"]


class JsonlWriter:
  """Append-only newline-delimited JSON.  One line per logged step."""

  def __init__(self, path: str | Path) -> None:
    self.path = Path(path)
    self.path.parent.mkdir(parents=True, exist_ok=True)
    self._handle = self.path.open("a", buffering=1)  # line buffered

  def write(self, record: dict[str, Any]) -> None:
    self._handle.write(json.dumps(record, sort_keys=True, default=float) + "\n")

  def close(self) -> None:
    if not self._handle.closed:
      self._handle.close()

  def __enter__(self) -> JsonlWriter:
    return self

  def __exit__(self, *exc: object) -> None:
    self.close()


class CurveWriter:
  """Training curves in HDF5, readable while the run is still going.

  Each metric becomes a growable 1-D dataset under its split's group, so a reader can pull
  ``/train/accuracy`` without parsing anything.  Metrics that appear only later in a run (a
  validation metric before the first evaluation, say) create their dataset on first write and are
  back-filled with NaN, so every series in a group stays index-aligned with ``step``.
  """

  def __init__(self, path: str | Path, *, attrs: dict[str, Any] | None = None) -> None:
    self.path = Path(path)
    self.path.parent.mkdir(parents=True, exist_ok=True)
    try:
      self._file = h5py.File(self.path, "a", libver="latest")
    except OSError:
      self.path.unlink(missing_ok=True)
      self._file = h5py.File(self.path, "w", libver="latest")
    if attrs:
      write_attrs(self._file, attrs)
    self._counts: dict[str, int] = {}
    # SWMR must be enabled after the structure exists but before any concurrent read.  Older
    # libhdf5 builds refuse it; a run without live-readable curves is still a valid run.
    with contextlib.suppress(ValueError, OSError):
      self._file.swmr_mode = True

  def _group(self, split: str) -> h5py.Group:
    if split not in self._file:
      self._file.create_group(split)
    return self._file[split]

  def write(self, split: str, step: int, metrics: dict[str, float]) -> None:
    group = self._group(split)
    row = self._counts.get(split, group["step"].shape[0] if "step" in group else 0)

    if "step" not in group:
      create_growable(group, "step", shape=(), dtype=np.int64)
    append_to_dataset(group["step"], np.int64(step))

    for name, value in metrics.items():
      key = name.replace("/", "_")
      if key not in group:
        dataset = create_growable(group, key, shape=(), dtype=np.float32)
        # Back-fill so this series lines up with `step` from index 0.
        if row:
          append_to_dataset(dataset, np.full(row, np.nan, dtype=np.float32))
      append_to_dataset(group[key], np.float32(value))

    # Any series that did not get a value this row is padded, keeping every column the same
    # length as `step`.  Ragged columns would make the offline reader's job guesswork.
    target = row + 1
    for key, dataset in group.items():
      if key != "step" and dataset.shape[0] < target:
        append_to_dataset(dataset, np.full(target - dataset.shape[0], np.nan, dtype=np.float32))

    self._counts[split] = target
    self._file.flush()

  def close(self) -> None:
    if self._file:
      self._file.close()

  def __enter__(self) -> CurveWriter:
    return self

  def __exit__(self, *exc: object) -> None:
    self.close()


class RunLogger:
  """Fans one set of metrics out to stdout, JSONL and the curve file."""

  def __init__(
    self,
    *,
    curves: Path,
    train_jsonl: Path,
    eval_jsonl: Path,
    attrs: dict[str, Any] | None = None,
    stdout: bool = True,
  ) -> None:
    self.curves = CurveWriter(curves, attrs=attrs)
    self.train_jsonl = JsonlWriter(train_jsonl)
    self.eval_jsonl = JsonlWriter(eval_jsonl)
    self.stdout = stdout
    self._started = time.perf_counter()

  def log(self, split: str, step: int, metrics: dict[str, float], **extra: Any) -> None:
    payload = {
      "step": int(step),
      "split": split,
      "wall_time_s": round(time.perf_counter() - self._started, 3),
      **{k: float(v) for k, v in metrics.items()},
      **extra,
    }
    writer = self.train_jsonl if split == "train" else self.eval_jsonl
    writer.write(payload)
    self.curves.write(
      split,
      step,
      {**metrics, **{k: v for k, v in extra.items() if isinstance(v, (int, float))}},
    )
    if self.stdout:
      body = " ".join(f"{k}={v:.4f}" for k, v in sorted(metrics.items()))
      print(f"[{split:5s}] step {step:>7d}  {body}", flush=True)

  def close(self) -> None:
    self.curves.close()
    self.train_jsonl.close()
    self.eval_jsonl.close()

  def __enter__(self) -> RunLogger:
    return self

  def __exit__(self, *exc: object) -> None:
    self.close()
