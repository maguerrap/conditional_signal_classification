"""Tests for the results writer.

The writer's contract is narrow on purpose: dictionaries of scalars, arrays and curves go in and
one self-describing HDF5 file comes out.  These tests build those payloads by hand rather than
running the scorer, so a failure here points at the writer and not at a metric definition.  That
the *real* payloads round-trip is covered end to end in ``test_eval_evaluator.py``.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from csc.eval.io import load_predictions, load_results
from csc.eval.metrics.bootstrap import ConfidenceInterval
from csc.eval.writer import ResultsWriter, write_predictions
from csc.testing.fixtures import fake_predictions

NUM_CLASSES = 15

#: One dataset's scored output, with an entry per shape the writer has to store: a bare float, an
#: interval, and a count.
SCALARS: dict[str, float | ConfidenceInterval] = {
  "accuracy": ConfidenceInterval(0.61, 0.55, 0.67, 50),
  "macro_f1": ConfidenceInterval(0.58, 0.52, 0.64, 50),
  "ser": 0.39,
  "ber": 0.17,
  "ece": 0.043,
  "n_samples": 300.0,
}
PER_CLASS = {
  "precision": np.linspace(0.4, 0.9, NUM_CLASSES),
  "recall": np.linspace(0.9, 0.4, NUM_CLASSES),
  "support": np.full(NUM_CLASSES, 20),
}
PER_MODE = {"ber": np.array([0.1, 0.2, 0.15, 0.25])}
CONFUSION = np.eye(NUM_CLASSES) * 12 + 0.5
RELIABILITY = {
  "confidence": np.linspace(0.1, 0.9, 10),
  "accuracy": np.linspace(0.05, 0.95, 10),
  "count": np.full(10, 30),
}


def test_results_file_layout(tmp_path: Path) -> None:
  path = tmp_path / "results.h5"
  with ResultsWriter(path, attrs={"experiment": "unit", "model": "cnn"}) as writer:
    writer.write_meta(
      class_labels=[f"{i:04b}" for i in range(1, 16)],
      mode_pl=np.array([[0, 1], [1, 4], [0, -6], [1, 9]]),
      dataset_names=["d0"],
      cn2=np.array([1e-9]),
      n_samples=np.array([300]),
    )
    writer.write_scalars("d0", 1e-9, SCALARS)
    writer.write_per_class("d0", PER_CLASS)
    writer.write_per_mode("d0", PER_MODE)
    writer.write_confusion("d0", CONFUSION, CONFUSION / CONFUSION.sum(1, keepdims=True))
    writer.write_curve("reliability", "d0", RELIABILITY)

  with h5py.File(path, "r") as handle:
    assert handle.attrs["schema_version"] == 1
    assert handle.attrs["experiment"] == "unit"
    for group in ("meta", "scalars/d0", "per_class/d0", "per_mode/d0", "confusion/d0"):
      assert group in handle
    assert "table" in handle
    node = handle["scalars/d0/accuracy"]
    assert "ci_low" in node.attrs and "n_bootstrap" in node.attrs


def test_tidy_table_has_one_row_per_metric(tmp_path: Path) -> None:
  """The table is the interface the notebook uses; the group hierarchy is an implementation."""
  path = tmp_path / "results.h5"
  with ResultsWriter(path) as writer:
    writer.write_scalars("d0", 1e-9, SCALARS)
    writer.write_scalars("d1", 1e-8, SCALARS)

  table = load_results(path)
  assert sorted(set(table["dataset"])) == ["d0", "d1"]
  assert len(table["value"]) == 2 * len(SCALARS)
  assert {"dataset", "cn2", "metric", "value", "ci_low", "ci_high"} <= set(table)
  assert len({len(column) for column in table.values()}) == 1


def test_a_metric_is_selected_with_a_mask(tmp_path: Path) -> None:
  """The table still has to answer the notebook's actual question, with numpy alone."""
  path = tmp_path / "results.h5"
  with ResultsWriter(path) as writer:
    writer.write_scalars("d0", 1e-9, {"accuracy": 0.5, "ser": 0.5})
    writer.write_scalars("d1", 1e-8, {"accuracy": 0.25, "ser": 0.75})

  table = load_results(path)
  accuracy = table["metric"] == "accuracy"
  order = np.argsort(table["cn2"][accuracy])
  assert table["value"][accuracy][order].tolist() == [0.5, 0.25]


def test_intervals_survive_the_round_trip(tmp_path: Path) -> None:
  path = tmp_path / "results.h5"
  with ResultsWriter(path) as writer:
    writer.write_scalars("d0", 1e-9, {"accuracy": ConfidenceInterval(0.7, 0.65, 0.75, 500)})

  table = load_results(path)
  assert table["value"][0] == pytest.approx(0.7)
  assert table["ci_low"][0] == pytest.approx(0.65)
  assert table["ci_high"][0] == pytest.approx(0.75)


def test_predictions_round_trip(tmp_path: Path) -> None:
  predictions = fake_predictions()
  path = write_predictions(tmp_path / "predictions.h5", {"d0": predictions})
  stored = load_predictions(path, "d0")

  np.testing.assert_array_equal(stored["targets"], predictions.targets)
  np.testing.assert_array_equal(stored["pred"], predictions.predictions)
  # Stored as float16: enough to recompute a softmax, half the disk.
  assert stored["logits"].dtype == np.float16
  np.testing.assert_allclose(stored["logits"], predictions.logits, atol=0.02)


def test_stored_logits_reproduce_the_metrics(tmp_path: Path) -> None:
  """The point of keeping them: a new metric never needs the model again."""
  from csc.eval.metrics.classification import accuracy

  predictions = fake_predictions()
  path = write_predictions(tmp_path / "predictions.h5", {"d0": predictions})
  stored = load_predictions(path, "d0")
  recomputed = accuracy(stored["targets"], stored["logits"].argmax(axis=1))
  assert recomputed == pytest.approx(accuracy(predictions.targets, predictions.predictions))
