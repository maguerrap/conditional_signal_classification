"""Executing the analysis notebooks.

A notebook that is never run is documentation that is never checked, and analysis notebooks rot
faster than anything else in a project: they are the last thing anyone touches after an API change,
and the first thing that silently stops working.  So these tests *execute* the notebooks, against a
fixture runs directory built the same way ``csc-eval`` builds a real one.

The kernel is a separate process, which is also the point: it proves the notebook's claim that the
analysis path runs without JAX, grain or pandas on the machine.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from csc.eval.evaluator import score_predictions
from csc.eval.metrics.classification import row_normalise
from csc.eval.predict import Predictions
from csc.eval.writer import ResultsWriter, write_predictions
from csc.testing.fixtures import fake_predictions

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"
NUM_CLASSES = 15
CN2_LEVELS = (4.4e-10, 4.4e-9, 4.4e-8)


def predictions_for(dataset_seed: int, *, n: int, rate: float, run_seed: int) -> Predictions:
  """Predictions on a *fixed* evaluation set, with run-specific decisions.

  The targets come from ``dataset_seed`` alone, so every run sees the same samples in the same
  order; only the logits depend on the run.  That is not a fixture detail -- ``paired_correctness``
  refuses to compare runs scored on different samples, because a paired significance test on
  unpaired data returns a confident, meaningless p-value.  A fixture that ignored this would make
  the notebook's McNemar section fail, exactly as it should.
  """
  base = fake_predictions(seed=dataset_seed, n=n)
  rng = np.random.default_rng(run_seed)
  decided = np.where(rng.random(n) < rate, base.targets, rng.integers(0, NUM_CLASSES, n)).astype(
    np.int32
  )
  logits = rng.normal(size=(n, NUM_CLASSES)).astype(np.float32)
  logits[np.arange(n), decided] += 4.0
  return Predictions(
    logits=logits,
    targets=base.targets,
    target_modes=base.target_modes,
    log_cn2=base.log_cn2,
    shard_id=base.shard_id,
    realization_id=base.realization_id,
  )


def write_fake_run(root: Path, run_id: str, *, seed: int, rate: float, n_params: int) -> Path:
  """A run directory holding exactly what ``csc-eval`` writes, without training anything."""
  eval_dir = root / run_id / "eval" / "best"
  per_dataset = {}
  names = []

  with ResultsWriter(
    eval_dir / "results.h5",
    attrs={
      "run_id": run_id,
      "experiment": run_id,
      "model": "cnn",
      "conditioning": "none",
      "scope": "-",
      "seed": seed,
      "n_params": n_params,
      "checkpoint": "best",
      "checkpoint_step": 100,
    },
  ) as writer:
    writer.write_meta(
      class_labels=[f"{i:04b}" for i in range(1, NUM_CLASSES + 1)],
      mode_pl=np.array([[0, 1], [1, 4], [0, -6], [1, 9]]),
      dataset_names=[f"fix/test/cn2_{c:.1e}" for c in CN2_LEVELS] + ["fix/test/all_cn2"],
      cn2=np.array([*CN2_LEVELS, float(np.mean(CN2_LEVELS))]),
      n_samples=np.array([200] * len(CN2_LEVELS) + [600]),
    )
    # Accuracy falls as turbulence rises, so the figures have a trend to draw.
    for level, cn2 in enumerate(CN2_LEVELS):
      name = f"fix/test/cn2_{cn2:.1e}"
      names.append(name)
      predictions = predictions_for(
        dataset_seed=level, n=200, rate=rate - 0.15 * level, run_seed=seed + level
      )
      per_dataset[name] = predictions
      scored = score_predictions(predictions, num_classes=NUM_CLASSES, bootstrap=32)
      writer.write_scalars(name, cn2, scored["scalars"])
      writer.write_per_class(name, scored["per_class"])
      writer.write_per_mode(name, scored["per_mode"])
      writer.write_confusion(name, scored["confusion"], row_normalise(scored["confusion"]))
      writer.write_curve("reliability", name, scored["reliability"])
      writer.write_curve("risk_coverage", name, scored["risk_coverage"])

    mixed = predictions_for(dataset_seed=50, n=600, rate=rate - 0.075, run_seed=seed + 50)
    per_dataset["fix/test/all_cn2"] = mixed
    scored = score_predictions(mixed, num_classes=NUM_CLASSES, bootstrap=32)
    writer.write_scalars("fix/test/all_cn2", float(np.mean(CN2_LEVELS)), scored["scalars"])
    writer.write_per_mode("fix/test/all_cn2", scored["per_mode"])
    writer.write_confusion(
      "fix/test/all_cn2", scored["confusion"], row_normalise(scored["confusion"])
    )
    writer.write_curve("reliability", "fix/test/all_cn2", scored["reliability"])
    writer.write_curve("risk_coverage", "fix/test/all_cn2", scored["risk_coverage"])

  write_predictions(eval_dir / "predictions.h5", per_dataset)
  return eval_dir


@pytest.fixture(scope="module")
def runs_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
  """Two runs, so the comparison and significance sections have something to compare."""
  root = tmp_path_factory.mktemp("runs")
  write_fake_run(root, "cnn_baseline", seed=0, rate=0.80, n_params=169_015)
  write_fake_run(root, "film_cnn", seed=100, rate=0.86, n_params=174_991)
  return root


@pytest.mark.slow
def test_the_analysis_notebook_runs(runs_root: Path, tmp_path: Path) -> None:
  """Execute every cell against fixture results.

  Any error -- a renamed reader, a metric that stopped being written, a helper that changed shape
  -- fails here rather than the next time somebody opens the notebook to make a figure.
  """
  path = NOTEBOOKS / "01_offline_analysis.ipynb"
  notebook = nbformat.read(path, as_version=4)

  environment = dict(
    os.environ,
    CSC_RUNS=str(runs_root),
    CSC_FIGURES=str(tmp_path / "figures"),
    MPLBACKEND="Agg",
  )
  client = nbclient.NotebookClient(
    notebook,
    timeout=600,
    kernel_name="python3",
    resources={"metadata": {"path": str(path.parent)}},
  )
  old = os.environ.copy()
  os.environ.update(environment)
  try:
    client.execute()
  finally:
    os.environ.clear()
    os.environ.update(old)

  assert (tmp_path / "figures" / "accuracy_vs_cn2.pdf").is_file()
  assert (tmp_path / "figures" / "accuracy_table.tex").is_file()
  latex = (tmp_path / "figures" / "accuracy_table.tex").read_text()
  assert r"\begin{tabular}" in latex and r"\pm" in latex


def test_the_dataset_notebook_runs(tmp_path: Path) -> None:
  """Execute the dataset explorer against the smallest generated dataset.

  Skipped when no dataset is present: it reads real shards rather than a fixture, because what it
  documents is the on-disk format -- the JSON-enveloped attributes, the optional ``psi_pilot``, and
  an alphabet that older shards do not record.
  """
  data = Path(__file__).resolve().parent.parent / "data" / "v2" / "smoke"
  if not any(data.rglob("*.h5")):
    pytest.skip(f"no dataset at {data}; generate smoke shards with csc-generate first")

  path = NOTEBOOKS / "02_dataset_explorer.ipynb"
  notebook = nbformat.read(path, as_version=4)
  environment = dict(
    os.environ,
    CSC_DATA=str(data),
    CSC_FIGURES=str(tmp_path / "figures"),
    MPLBACKEND="Agg",
  )
  client = nbclient.NotebookClient(
    notebook,
    timeout=900,
    kernel_name="python3",
    resources={"metadata": {"path": str(path.parent)}},
  )
  old = os.environ.copy()
  os.environ.update(environment)
  try:
    client.execute()
  finally:
    os.environ.clear()
    os.environ.update(old)

  assert (tmp_path / "figures" / "symbols_vs_cn2.pdf").is_file()
  assert (tmp_path / "figures" / "scintillation_index.pdf").is_file()


def test_every_notebook_is_stripped_of_output() -> None:
  """Committed notebooks carry no outputs: they are unreviewable diffs and leak absolute paths."""
  for path in sorted(NOTEBOOKS.glob("*.ipynb")):
    notebook = nbformat.read(path, as_version=4)
    for index, cell in enumerate(notebook.cells):
      if cell.cell_type == "code":
        assert not cell.get("outputs"), f"{path.name} cell {index} has stored output"
        assert cell.get("execution_count") is None, f"{path.name} cell {index} is numbered"
