"""Tests for csc-sweep-eval and exhaustive conditioning sweep."""

from __future__ import annotations

from pathlib import Path

import pytest

from csc.launch.sweep_eval import build_eval_jobs, build_parser, find_completed_runs, main
from configs.sweeps.exhaustive_conditioning import get_sweep


def test_exhaustive_sweep_produces_118_valid_jobs() -> None:
  """The exhaustive conditioning sweep must produce 118 experiments across 2 seeds."""
  sweep = get_sweep()
  assert len(sweep) == 118
  for config in sweep:
    # Experiment name format
    assert config.name.startswith("exhaustive/coarse50/")
    # Validate each model against the input geometry
    config.model.validate_for_input(50, 50)
    assert config.train.num_steps == 10000
    assert config.eval.save_predictions is True
    assert "same_cn2" in config.eval.scope_sweep
    assert "shuffled" in config.eval.scope_sweep


def test_build_parser() -> None:
  parser = build_parser()
  args = parser.parse_args(["--manifest", "manifest.json", "--gpus", "0-3"])
  assert args.manifest == "manifest.json"
  assert args.gpus == "0-3"
  assert args.jobs_per_gpu == 4
  assert args.checkpoint == "best"


def test_find_completed_runs_and_build_eval_jobs(tmp_path: Path) -> None:
  # Create mock run directory that is DONE
  run1 = tmp_path / "run1"
  run1.mkdir(parents=True)
  (run1 / "STATUS").write_text('{"status": "DONE"}')
  (run1 / "config.json").write_text('{}')

  # Create mock run directory that already has results.h5
  run2 = tmp_path / "run2"
  (run2 / "eval" / "best").mkdir(parents=True)
  (run2 / "STATUS").write_text('{"status": "DONE"}')
  (run2 / "config.json").write_text('{}')
  (run2 / "eval" / "best" / "results.h5").write_text("data")

  # Create run directory that is NOT done
  run3 = tmp_path / "run3"
  run3.mkdir(parents=True)

  unscored = find_completed_runs(tmp_path, checkpoint="best")
  assert len(unscored) == 1
  assert unscored[0] == run1

  jobs = build_eval_jobs(unscored, manifest=Path("manifest.json"), checkpoint="best")
  assert len(jobs) == 1
  assert jobs[0].name == "eval_run1"
  assert "--checkpoint" in jobs[0].command
  assert "best" in jobs[0].command


def test_sweep_eval_dry_run(tmp_path: Path) -> None:
  run1 = tmp_path / "run1"
  run1.mkdir(parents=True)
  (run1 / "STATUS").write_text('{"status": "DONE"}')
  (run1 / "config.json").write_text('{}')

  ret = main(["--workdir", str(tmp_path), "--manifest", "m.json", "--dry-run"])
  assert ret == 0

