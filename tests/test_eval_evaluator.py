"""Tests for scoring a checkpoint end to end.

``score_predictions`` turns one ``Predictions`` block into the full metric catalogue, and
``evaluate_checkpoint`` drives a model over every configured dataset and writes the result.  The
end-to-end test is what proves the real payloads survive the writer, which is why the writer's own
tests are free to use hand-built dictionaries.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from flax import nnx

from csc.configs.base import ConstantSchedule, OptimConfig, TrainConfig
from csc.configs.data import AugmentConfig, DataConfig, NormaliseConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.data.manifest import DatasetManifest, build_manifest
from csc.data.registry import DatasetSpec, register_dataset
from csc.eval.evaluator import evaluate_checkpoint, score_predictions
from csc.eval.io import (
  load_confusion,
  load_curve,
  load_meta,
  load_per_mode,
  load_predictions,
  load_results,
)
from csc.eval.metrics.bootstrap import ConfidenceInterval
from csc.models.backbones.cnn import CNNConfig
from csc.models.build import build_model
from csc.registry import DATASETS
from csc.testing.fixtures import SyntheticSpec, fake_predictions, make_v2_shard

RES = 64
NUM_CLASSES = 15


def test_score_produces_every_metric_family() -> None:
  scored = score_predictions(fake_predictions(), num_classes=NUM_CLASSES, bootstrap=100)
  scalars = scored["scalars"]
  for name in (
    "accuracy",
    "macro_f1",
    "ser",
    "ber",
    "mutual_information_bits",
    "ece",
    "brier",
    "aurc",
    "auroc_msp",
  ):
    assert name in scalars, f"{name} is missing from the metric catalogue"
  assert scored["confusion"].shape == (NUM_CLASSES, NUM_CLASSES)
  assert scored["per_mode"]["ber"].shape == (4,)
  assert scored["error_hamming"]["counts"].shape == (5,)


def test_headline_metrics_carry_intervals() -> None:
  scored = score_predictions(fake_predictions(), num_classes=NUM_CLASSES, bootstrap=100)
  for name in ("accuracy", "ser", "ber", "macro_f1", "mutual_information_bits"):
    assert isinstance(scored["scalars"][name], ConfidenceInterval)


def test_bootstrap_can_be_switched_off() -> None:
  scored = score_predictions(fake_predictions(), num_classes=NUM_CLASSES, bootstrap=0)
  assert isinstance(scored["scalars"]["accuracy"], float)


def test_temperature_scaling_is_reported_alongside_the_unscaled_metrics() -> None:
  """Reporting only the scaled version would overstate the model's own calibration."""
  predictions = fake_predictions()
  scored = score_predictions(predictions, num_classes=NUM_CLASSES, bootstrap=0, temperature=2.0)
  assert "ece" in scored["scalars"] and "ece_scaled" in scored["scalars"]
  assert scored["scalars"]["temperature"] == pytest.approx(2.0)


def test_per_mode_scores_are_marginalised_from_the_symbol_posterior() -> None:
  """Every run reports bit-level metrics, because they are properties of the channel.

  There is one head and one distribution; the per-mode bit error rate decodes the predicted
  symbol, and the soft detection score is the marginal log-likelihood ratio.  Neither depends on
  a modelling choice, so neither is ever missing.
  """
  scored = score_predictions(fake_predictions(), num_classes=NUM_CLASSES, bootstrap=0)
  assert np.isfinite(scored["scalars"]["ber"])
  for name in ("ber", "accuracy", "auroc"):
    assert scored["per_mode"][name].shape == (4,)
    assert np.isfinite(scored["per_mode"][name]).all()
  # A model better than chance ranks a present mode above an absent one.
  assert (scored["per_mode"]["auroc"] > 0.5).all()


# --------------------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def eval_dataset_name() -> str:
  name = "unit-eval/test"
  if name not in DATASETS:
    register_dataset(
      DatasetSpec(
        name=name,
        split="test",
        resolution=RES,
        sensor_pool=1,
        description="evaluation test fixture",
      )
    )
  return name


@pytest.fixture
def manifest(tmp_path: Path) -> DatasetManifest:
  seed = 0
  for cn2 in (4.4e-10, 4.4e-8):
    spec = SyntheticSpec(n_realizations=3, cn2=cn2, split="test", seed_start=seed, resolution=RES)
    make_v2_shard(tmp_path / "data" / f"cn2-{cn2:.1e}.h5", spec)
    seed = spec.seed_end
  return build_manifest(tmp_path / "data", require_seed_ranges=True)


def make_config(dataset: str) -> ExperimentConfig:
  return ExperimentConfig(
    name="unit_eval",
    model=CNNConfig(channels=(8, 16, 32), mlp_hidden=(16,), dropout=0.0),
    data=DataConfig(
      dataset=dataset,
      val_dataset=None,
      array_resolution=32,
      workers=0,
      augment=AugmentConfig.none(),
      normalise=NormaliseConfig(kind="dataset_zscore", mean=0.0, std=1.0),
    ),
    train=TrainConfig(
      num_epochs=None,
      num_steps=1,
      batch_size=8,
      best_metric="train/loss",
      best_metric_mode="min",
    ),
    optim=OptimConfig(schedule=ConstantSchedule(peak=1e-3)),
    eval=EvalConfig(datasets=(dataset,), bootstrap=50),
  )


def test_evaluate_writes_a_complete_results_file(
  manifest: DatasetManifest, eval_dataset_name: str, tmp_path: Path
) -> None:
  config = make_config(eval_dataset_name)
  model = build_model(config.model, rngs=nnx.Rngs(0))
  model.eval()

  result = evaluate_checkpoint(
    config, model, manifest=manifest, output_dir=tmp_path / "eval", attrs={"run_id": "unit"}
  )

  assert result.results_path.is_file()
  assert result.predictions_path is not None and result.predictions_path.is_file()

  table = load_results(result.results_path)
  assert len(table["value"]) > 30
  assert table["run_id"][0] == "unit"

  meta = load_meta(result.results_path)
  assert len(meta["class_labels"]) == NUM_CLASSES
  assert meta["n_samples"][0] == 6 * NUM_CLASSES

  confusion = load_confusion(result.results_path, eval_dataset_name)
  assert confusion["counts"].sum() == 6 * NUM_CLASSES
  assert load_curve(result.results_path, "risk_coverage", eval_dataset_name)["risk"].size > 0
  assert load_per_mode(result.results_path, eval_dataset_name)["ber"].shape == (4,)


def test_evaluation_covers_every_sample(
  manifest: DatasetManifest, eval_dataset_name: str, tmp_path: Path
) -> None:
  """A dropped final batch silently shrinks the test set -- exactly the kind of quiet bias the
  legacy per-batch averaging introduced."""
  config = make_config(eval_dataset_name)
  model = build_model(config.model, rngs=nnx.Rngs(0))
  model.eval()
  result = evaluate_checkpoint(config, model, manifest=manifest, output_dir=tmp_path / "eval")

  stored = load_predictions(result.predictions_path, eval_dataset_name)
  assert len(stored["targets"]) == 6 * NUM_CLASSES
  assert sorted(np.bincount(stored["targets"], minlength=NUM_CLASSES)) == [6] * NUM_CLASSES


def test_evaluation_is_reproducible(
  manifest: DatasetManifest, eval_dataset_name: str, tmp_path: Path
) -> None:
  """**Two evaluations of one checkpoint must agree exactly.**

  Conditioning references are drawn with a fixed seed; re-randomising them per call would make
  a run's headline number depend on when it was scored.
  """
  config = make_config(eval_dataset_name)
  model = build_model(config.model, rngs=nnx.Rngs(0))
  model.eval()

  first = evaluate_checkpoint(config, model, manifest=manifest, output_dir=tmp_path / "a")
  second = evaluate_checkpoint(config, model, manifest=manifest, output_dir=tmp_path / "b")

  left = first.per_dataset[eval_dataset_name]
  right = second.per_dataset[eval_dataset_name]
  for name, value in left.items():
    assert right[name] == pytest.approx(value), f"{name} moved between evaluations"


def test_evaluation_needs_at_least_one_dataset(
  manifest: DatasetManifest, eval_dataset_name: str, tmp_path: Path
) -> None:
  config = make_config(eval_dataset_name)
  model = build_model(config.model, rngs=nnx.Rngs(0))
  with pytest.raises(ValueError, match="no evaluation datasets"):
    evaluate_checkpoint(config, model, manifest=manifest, output_dir=tmp_path, datasets=())


def test_aggregate_excludes_multishard_views_when_single_level_shards_exist() -> None:
  """Multi-shard views like test/all_cn2 must not pollute the per-Cn2 robustness curve."""
  from csc.eval.evaluator import _aggregate

  scored = {
    "test/cn2_1e-10": {"scalars": {"accuracy": 0.90, "ser": 0.10}},
    "test/cn2_1e-8": {"scalars": {"accuracy": 0.50, "ser": 0.50}},
    "test/all_cn2": {"scalars": {"accuracy": 0.10, "ser": 0.90}},
  }
  cn2 = {
    "test/cn2_1e-10": 1e-10,
    "test/cn2_1e-8": 1e-8,
    "test/all_cn2": 1e-9,
  }
  shard_counts = {
    "test/cn2_1e-10": 1,
    "test/cn2_1e-8": 1,
    "test/all_cn2": 2,
  }
  agg = _aggregate(scored, cn2, shard_counts)
  assert agg["mean_accuracy"] == pytest.approx(0.70)
  assert agg["worst_accuracy"] == pytest.approx(0.50)
  assert agg["auac"] == pytest.approx(0.70)

