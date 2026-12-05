"""Tests for the ``csc-eval`` entrypoint.

The launcher's job is to make evaluation reproduce training by construction: it reads the run's own
recorded config rather than taking architecture flags, so the model it scores cannot disagree with
the model that was trained.  A second description of the network, carried by the evaluator, is the
thing that would eventually drift.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from csc.configs.base import ConstantSchedule, OptimConfig, TrainConfig
from csc.configs.data import AugmentConfig, DataConfig, NormaliseConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.serialize import write_json
from csc.launch.eval import build_parser, main
from csc.models.backbones.cnn import CNNConfig


def write_run(root: Path, *, config_py: str | None = None) -> Path:
  """A run directory shaped the way csc-train leaves one."""
  root.mkdir(parents=True, exist_ok=True)
  config = ExperimentConfig(
    name="unit",
    model=CNNConfig(channels=(8, 16), mlp_hidden=(16,), dropout=0.0),
    data=DataConfig(
      dataset="unit/test",
      val_dataset=None,
      array_resolution=32,
      workers=0,
      augment=AugmentConfig.none(),
      normalise=NormaliseConfig(kind="dataset_zscore", mean=0.0, std=1.0),
    ),
    train=TrainConfig(
      num_epochs=None,
      num_steps=1,
      batch_size=4,
      best_metric="train/loss",
      best_metric_mode="min",
    ),
    optim=OptimConfig(schedule=ConstantSchedule(peak=1e-3)),
    eval=EvalConfig(datasets=("unit/test",), bootstrap=0),
  )
  write_json(config, root / "config.json")
  if config_py is not None:
    (root / "config.py").write_text(config_py)
  return root


def test_the_checkpoint_defaults_to_best() -> None:
  args = build_parser().parse_args(["--run", "r", "--manifest", "m.json"])
  assert args.checkpoint == "best"
  assert args.datasets is None
  assert args.save_predictions is None, "unset means 'follow the run's eval config'"


def test_datasets_and_name_can_be_overridden() -> None:
  args = build_parser().parse_args(
    ["--run", "r", "--manifest", "m.json", "--datasets", "a", "b", "--name", "sweep"]
  )
  assert args.datasets == ["a", "b"]
  assert args.name == "sweep"


def test_predictions_can_be_switched_off_explicitly() -> None:
  parser = build_parser()
  base = ["--run", "r", "--manifest", "m.json"]
  assert parser.parse_args([*base, "--save-predictions"]).save_predictions is True
  assert parser.parse_args([*base, "--no-save-predictions"]).save_predictions is False


def test_pointing_at_a_checkpoint_instead_of_a_run_says_so(tmp_path: Path) -> None:
  """An easy mistake, and the resulting error should name the fix rather than a missing file."""
  (tmp_path / "checkpoints").mkdir()
  with pytest.raises(FileNotFoundError, match="run directory created by"):
    main(["--run", str(tmp_path / "checkpoints"), "--manifest", str(tmp_path / "m.json")])


def test_a_config_copy_that_fails_to_import_warns_and_carries_on(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """The copy is re-imported for the datasets it registers; a broken one must not lose the run.

  Evaluation should still get as far as the checkpoint, and fail there for the real reason.
  """
  run = write_run(tmp_path / "run", config_py="raise RuntimeError('boom')\n")
  with pytest.raises(FileNotFoundError):
    main(["--run", str(run), "--manifest", str(tmp_path / "m.json")])

  warning = capsys.readouterr().err
  assert "could not replay the config" in warning
  assert "RuntimeError: boom" in warning


def test_the_original_config_is_preferred_over_the_run_copy(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  """A config that imports a sibling only resolves from its own directory.

  The run keeps a verbatim copy, but a copy sitting in ``runs/<name>/<stamp>/`` cannot satisfy
  ``from _base import ...`` or ``load_module(CONFIG_ROOT / "data" / ...)``.  So the original
  source recorded in ``metadata.json`` is tried first, and the copy is the fallback for when the
  checkout has moved on.
  """
  from csc.launch.eval import _replay_config_side_effects

  original = tmp_path / "source"
  original.mkdir()
  marker = tmp_path / "loaded-from"
  # Registration happens at module scope, which is why replaying has to *call* the entrypoint
  # rather than merely import: in a real config the registrations live in the data module that
  # get_config() loads.
  (original / "config.py").write_text(
    f"open({str(marker)!r}, 'w').write('original')\ndef get_config():\n    return None\n"
  )

  run = tmp_path / "run"
  run.mkdir()
  (run / "config.py").write_text(f"open({str(marker)!r}, 'w').write('copy')\n")
  (run / "metadata.json").write_text(json.dumps({"config_source": str(original / "config.py")}))

  _replay_config_side_effects(run, metadata_path=run / "metadata.json")
  assert marker.read_text() == "original"


def test_the_run_copy_is_used_when_the_original_is_gone(tmp_path: Path) -> None:
  """A run directory has to stay evaluable after the checkout moves on."""
  from csc.launch.eval import _replay_config_side_effects

  marker = tmp_path / "loaded-from"
  run = tmp_path / "run"
  run.mkdir()
  (run / "config.py").write_text(
    f"open({str(marker)!r}, 'w').write('copy')\ndef get_config():\n    return None\n"
  )
  (run / "metadata.json").write_text(
    json.dumps({"config_source": str(tmp_path / "deleted" / "config.py")})
  )

  _replay_config_side_effects(run, metadata_path=run / "metadata.json")
  assert marker.read_text() == "copy"


def test_eval_loads_norm_stats_from_artifacts(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """csc-eval must pass the training split's recorded norm_stats.json to evaluate_checkpoint."""
  import csc.eval.evaluator as evaluator_mod
  import csc.models.build as build_mod
  import csc.train.checkpoint as ckpt_mod
  from csc.data.stats import NormalisationStats
  from csc.eval.evaluator import EvaluationResult

  run = write_run(tmp_path / "run")
  (run / "artifacts").mkdir(parents=True, exist_ok=True)
  expected_stats = NormalisationStats(
    mean=1.7079, std=7.7154, n_samples=1000, observable="intensity", resolution=32
  )
  (run / "artifacts" / "norm_stats.json").write_text(json.dumps(expected_stats.to_dict()))

  manifest_path = tmp_path / "manifest.json"
  manifest_path.write_text(json.dumps({"root": str(tmp_path), "shards": [], "stats": {}}))

  class DummyModel:
    def eval(self) -> None:
      pass

  class DummyManager:
    def __init__(self, path: Path) -> None:
      pass

    def restore_named(self, model, name: str) -> dict:
      return {"step": 100}

  captured_stats = []

  def fake_evaluate_checkpoint(config, model, *, manifest, output_dir, stats=None, **kwargs):
    captured_stats.append(stats)
    return EvaluationResult(
      results_path=Path(output_dir) / "results.h5",
      predictions_path=None,
      per_dataset={},
      aggregate={},
    )

  monkeypatch.setattr(build_mod, "build_model", lambda cfg, rngs: DummyModel())
  monkeypatch.setattr(build_mod, "parameter_count", lambda m: 42)
  monkeypatch.setattr(ckpt_mod, "CheckpointManager", DummyManager)
  monkeypatch.setattr(evaluator_mod, "evaluate_checkpoint", fake_evaluate_checkpoint)

  main(["--run", str(run), "--manifest", str(manifest_path), "--quiet"])
  assert len(captured_stats) == 1
  assert captured_stats[0] == expected_stats
