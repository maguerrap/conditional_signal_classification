"""End-to-end trainer tests: provenance, checkpointing, logging, and gradient sanity.

The last test in this file is the gate the whole rebuild rests on.  Everything else can be correct
in isolation and still fail to learn, so a run that cannot overfit thirty-two samples is a run with
a broken gradient path -- and that is worth knowing in ninety seconds rather than after a sweep.
"""

from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path

import h5py
import jax
import numpy as np
import pytest
from flax import nnx

from csc.configs.base import ConstantSchedule, OptimConfig, TrainConfig
from csc.configs.data import AugmentConfig, DataConfig, NormaliseConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.model import ConditioningConfig
from csc.data.manifest import DatasetManifest, build_manifest
from csc.data.registry import DatasetSpec, register_dataset
from csc.models.backbones.cnn import CNNConfig
from csc.registry import DATASETS
from csc.testing.fixtures import SyntheticSpec, make_v2_shard
from csc.train.logging import CurveWriter, JsonlWriter
from csc.train.trainer import Trainer
from csc.train.workdir import create_run_directory

RES = 64


@pytest.fixture(scope="module")
def dataset_names() -> tuple[str, str]:
  """Register the fixture's dataset views once for this module."""
  for split in ("train", "val"):
    name = f"unit-e2e/{split}"
    if name not in DATASETS:
      register_dataset(
        DatasetSpec(
          name=name,
          split=split,
          resolution=RES,
          sensor_pool=1,
          description="end-to-end test fixture",
        )
      )
  return "unit-e2e/train", "unit-e2e/val"


@pytest.fixture
def manifest(tmp_path: Path) -> DatasetManifest:
  seed = 0
  for split, n in (("train", 6), ("val", 3)):
    for cn2 in (4.4e-10, 4.4e-8):
      spec = SyntheticSpec(n_realizations=n, cn2=cn2, split=split, seed_start=seed, resolution=RES)
      make_v2_shard(tmp_path / "data" / split / f"cn2-{cn2:.1e}.h5", spec)
      seed = spec.seed_end
  return build_manifest(tmp_path / "data", require_seed_ranges=True)


def experiment(
  dataset_names: tuple[str, str],
  *,
  name: str = "unit_e2e",
  steps: int = 6,
  conditioning: ConditioningConfig | None = None,
  **train_overrides,
) -> ExperimentConfig:
  train, val = dataset_names
  return ExperimentConfig(
    name=name,
    model=CNNConfig(
      channels=(8, 16, 32),
      mlp_hidden=(16,),
      dropout=0.0,
      conditioning=conditioning or ConditioningConfig(mechanism="none"),
    ),
    data=DataConfig(
      dataset=train,
      val_dataset=val,
      array_resolution=32,
      workers=0,
      augment=AugmentConfig.none(),
      normalise=NormaliseConfig(kind="dataset_zscore", mean=0.0, std=1.0),
    ),
    train=TrainConfig(
      **{
        "num_epochs": None,
        "num_steps": steps,
        "batch_size": 8,
        "log_every_steps": max(steps // 2, 1),
        "eval_every_steps": steps,
        "checkpoint_every_steps": steps,
        **train_overrides,
      }
    ),
    optim=OptimConfig(schedule=ConstantSchedule(peak=1e-3)),
    eval=EvalConfig(datasets=()),
  )


def run_dir(config: ExperimentConfig, tmp_path: Path, **kwargs):
  return create_run_directory(
    config,
    workdir_root=tmp_path / "runs",
    run_id=kwargs.pop("run_id", "unit"),
    probe_gpus=False,
    freeze_requirements=False,
    **kwargs,
  )


# --------------------------------------------------------------------------- workdir


def test_provenance_is_written_before_training(
  manifest: DatasetManifest, dataset_names, tmp_path: Path
) -> None:
  """A run that crashes in its first epoch is exactly the one you need to diagnose."""
  config = experiment(dataset_names)
  run = run_dir(config, tmp_path)

  assert (run.root / "config.json").is_file()
  assert (run.root / "config_hash.txt").read_text().strip() == config.config_hash
  assert (run.root / "metadata.json").is_file()
  assert json.loads((run.root / "STATUS").read_text())["status"] == "RUNNING"
  for directory in (run.logs, run.checkpoints, run.artifacts, run.evaluations):
    assert directory.is_dir()


def test_resolved_config_round_trips(manifest, dataset_names, tmp_path: Path) -> None:
  from csc.configs.serialize import read_json

  config = experiment(dataset_names)
  run = run_dir(config, tmp_path)
  assert read_json(run.config_json) == config


def test_metadata_records_the_environment(manifest, dataset_names, tmp_path: Path) -> None:
  run = run_dir(experiment(dataset_names), tmp_path)
  metadata = json.loads((run.root / "metadata.json").read_text())
  assert metadata["config_hash"]
  assert "git" in metadata and "env" in metadata
  assert metadata["env"]["python_version"]


def test_config_file_is_copied_verbatim(manifest, dataset_names, tmp_path: Path) -> None:
  """The JSON is what the code reads back; the original is what a person reads."""
  source = tmp_path / "my_config.py"
  source.write_text("# a comment that only survives in the copy\ndef get_config(): ...\n")
  run = run_dir(experiment(dataset_names), tmp_path, config_source=source)
  assert (run.root / "config.py").read_text() == source.read_text()


def test_overrides_are_recorded_separately(manifest, dataset_names, tmp_path: Path) -> None:
  """ "What did I change?" should be answerable without diffing against a baseline."""
  run = run_dir(experiment(dataset_names), tmp_path, overrides={"optim.schedule.peak": "3e-4"})
  assert json.loads((run.root / "overrides.json").read_text()) == {"optim.schedule.peak": "3e-4"}


def test_a_non_empty_directory_is_not_silently_overwritten(
  manifest, dataset_names, tmp_path: Path
) -> None:
  config = experiment(dataset_names)
  run_dir(config, tmp_path)
  with pytest.raises(FileExistsError, match="would destroy the checkpoint"):
    run_dir(config, tmp_path)
  run_dir(config, tmp_path, resume=True)  # explicit resume is fine


def test_status_transitions(manifest, dataset_names, tmp_path: Path) -> None:
  run = run_dir(experiment(dataset_names), tmp_path)
  assert run.is_complete is False
  run.mark_failed("boom")
  assert json.loads((run.root / "STATUS").read_text())["reason"] == "boom"
  run.mark_done({"steps": 6})
  assert run.is_complete is True
  assert json.loads((run.root / "summary.json").read_text())["steps"] == 6


# --------------------------------------------------------------------------- logging


def test_jsonl_writes_one_line_per_record(tmp_path: Path) -> None:
  with JsonlWriter(tmp_path / "m.jsonl") as writer:
    writer.write({"step": 1, "loss": 2.0})
    writer.write({"step": 2, "loss": 1.0})
  lines = (tmp_path / "m.jsonl").read_text().strip().split("\n")
  assert [json.loads(line)["step"] for line in lines] == [1, 2]


def test_curves_keep_every_series_aligned_with_step(tmp_path: Path) -> None:
  """A metric that first appears later is back-filled, so columns stay index-aligned."""
  with CurveWriter(tmp_path / "c.h5") as writer:
    writer.write("train", 10, {"loss": 3.0})
    writer.write("train", 20, {"loss": 2.0, "accuracy": 0.5})
  with h5py.File(tmp_path / "c.h5", "r") as f:
    assert f["train"]["step"][:].tolist() == [10, 20]
    assert f["train"]["loss"][:].tolist() == [3.0, 2.0]
    accuracy = f["train"]["accuracy"][:]
    assert len(accuracy) == 2
    assert np.isnan(accuracy[0]) and accuracy[1] == pytest.approx(0.5)


def _read_curve(path: str, queue) -> None:
  try:
    with h5py.File(path, "r", libver="latest", swmr=True) as f:
      queue.put(f["train"]["loss"][:].tolist())
  except Exception as exc:  # pragma: no cover - only on failure
    queue.put(f"error: {exc!r}")


def test_curves_are_readable_while_the_run_is_in_progress(tmp_path: Path) -> None:
  """The difference between noticing a diverging run in minute three and in hour four."""
  path = tmp_path / "live.h5"
  writer = CurveWriter(path)
  writer.write("train", 10, {"loss": 3.0})
  writer.write("train", 20, {"loss": 2.0})

  context = mp.get_context("spawn")
  queue = context.Queue()
  process = context.Process(target=_read_curve, args=(str(path), queue))
  process.start()
  values = queue.get(timeout=120)
  process.join(timeout=120)
  writer.close()

  assert not isinstance(values, str), values
  assert values == [3.0, 2.0]


# --------------------------------------------------------------------------- the loop


def test_trainer_runs_and_reports(manifest, dataset_names, tmp_path: Path) -> None:
  config = experiment(dataset_names, steps=6)
  run = run_dir(config, tmp_path)
  result = Trainer(config, manifest=manifest, run=run, stdout=False).train()

  assert result.steps == 6
  assert result.parameters > 0
  assert np.isfinite(result.final_metrics["train/loss"])
  assert "val/accuracy" in result.final_metrics


def test_trainer_writes_curves_and_logs(manifest, dataset_names, tmp_path: Path) -> None:
  config = experiment(dataset_names, steps=6)
  run = run_dir(config, tmp_path)
  Trainer(config, manifest=manifest, run=run, stdout=False).train()

  assert run.curves.is_file()
  assert run.train_metrics.is_file()
  with h5py.File(run.curves, "r") as f:
    assert "train" in f and "val" in f
    assert f["train"]["step"].shape[0] >= 1
    # Throughput lives beside accuracy, so a speed regression shows up in the same plot.
    assert "examples_per_s" in f["train"]
  assert (run.artifacts / "model_summary.txt").is_file()


def test_trainer_reports_finite_losses(manifest, dataset_names, tmp_path: Path) -> None:
  """NaN was reachable through the DeepSets encoder; the trainer must surface it, not hide it."""
  conditioning = ConditioningConfig(
    mechanism="film",
    scope="same_realization",
    k_max=3,
    encoder="cnn_deepsets",
    encoder_channels=(8, 16),
    embed_dim=32,
    aux_cn2_weight=0.1,
  )
  config = experiment(dataset_names, name="unit_e2e_cond", steps=6, conditioning=conditioning)
  run = run_dir(config, tmp_path)
  result = Trainer(config, manifest=manifest, run=run, stdout=False).train()
  for name, value in result.final_metrics.items():
    assert np.isfinite(value), f"{name} was not finite"


def test_checkpoints_are_written(manifest, dataset_names, tmp_path: Path) -> None:
  config = experiment(dataset_names, steps=4)
  run = run_dir(config, tmp_path)
  Trainer(config, manifest=manifest, run=run, stdout=False).train()
  assert (run.checkpoints / "final" / "state").exists()
  assert (run.checkpoints / "best" / "state").exists()


def test_resume_continues_rather_than_restarting(manifest, dataset_names, tmp_path: Path) -> None:
  """**The property that makes resume honest.**

  Model, optimizer, step counter and data position all have to be restored; dropping any one
  gives a resume that looks like it worked and trains a different model.
  """

  def params(trainer: Trainer) -> list[np.ndarray]:
    return [np.asarray(p) for p in jax.tree.leaves(nnx.state(trainer.state.model, nnx.Param))]

  config = experiment(dataset_names, name="unit_resume", steps=8, checkpoint_every_steps=4)
  straight = Trainer(
    config, manifest=manifest, run=run_dir(config, tmp_path, run_id="straight"), stdout=False
  )
  straight.train()
  expected = params(straight)

  halved = experiment(dataset_names, name="unit_resume", steps=4, checkpoint_every_steps=4)
  first_run = run_dir(halved, tmp_path, run_id="split")
  Trainer(halved, manifest=manifest, run=first_run, stdout=False).train()

  second = Trainer(
    config,
    manifest=manifest,
    run=run_dir(config, tmp_path, run_id="split", resume=True),
    stdout=False,
  )
  second.train(resume=True)

  assert int(second.state.step[...]) == 8
  for a, b in zip(expected, params(second), strict=True):
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_early_stopping_halts_the_run(manifest, dataset_names, tmp_path: Path) -> None:
  config = experiment(
    dataset_names,
    name="unit_early",
    steps=40,
    eval_every_steps=2,
    early_stopping_patience=1,
  )
  run = run_dir(config, tmp_path)
  result = Trainer(config, manifest=manifest, run=run, stdout=False).train()
  assert result.steps < 40


# --------------------------------------------------------------------------- the gate


@pytest.mark.slow
def test_the_model_can_overfit_a_tiny_dataset(tmp_path: Path) -> None:
  """**The gradient-sanity gate.**

  Everything else can be individually correct and still not learn: a detached conditioning path,
  a label misalignment, an optimiser attached to a stale model.  A network that cannot drive its
  training accuracy up on a handful of samples has one of those, and this finds it in seconds.
  """
  name = "unit-overfit/train"
  if name not in DATASETS:
    register_dataset(
      DatasetSpec(
        name=name, split="train", resolution=RES, sensor_pool=1, description="overfit gate"
      )
    )

  make_v2_shard(
    tmp_path / "data" / "train.h5",
    SyntheticSpec(n_realizations=2, cn2=4.4e-9, split="train", seed_start=0, resolution=RES),
  )
  manifest = build_manifest(tmp_path / "data", require_seed_ranges=True)

  config = ExperimentConfig(
    name="unit_overfit",
    model=CNNConfig(channels=(16, 32, 64), mlp_hidden=(64,), dropout=0.0),
    data=DataConfig(
      dataset=name,
      val_dataset=None,
      array_resolution=32,
      workers=0,
      shuffle=False,
      augment=AugmentConfig.none(),
      normalise=NormaliseConfig(kind="per_image_zscore"),
      sampling="all_classes",
    ),
    train=TrainConfig(
      num_epochs=None,
      num_steps=300,
      batch_size=30,
      log_every_steps=100,
      eval_every_steps=10_000,
      checkpoint_every_steps=10_000,
      best_metric="train/accuracy",
    ),
    optim=OptimConfig(schedule=ConstantSchedule(peak=3e-3), weight_decay=0.0, grad_clip_norm=None),
    eval=EvalConfig(datasets=()),
  )
  run = run_dir(config, tmp_path, run_id="overfit")
  result = Trainer(config, manifest=manifest, run=run, stdout=False).train()

  accuracy = result.final_metrics["train/accuracy"]
  assert accuracy > 0.9, (
    f"the model reached only {accuracy:.2f} training accuracy on 30 samples in 300 steps; "
    "something in the gradient path is broken"
  )
