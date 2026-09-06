"""Tests for the provenance and timing helpers."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pytest

from csc.utils.env import env_info, package_versions, utc_now_iso
from csc.utils.git import GitInfo, git_info
from csc.utils.timing import StepTimer, Stopwatch

# --------------------------------------------------------------------------- git


@pytest.fixture
def repo(tmp_path: Path) -> Path:
  """A throwaway git repository with exactly one commit."""
  run = lambda *a: subprocess.run(a, cwd=tmp_path, check=True, capture_output=True)  # noqa: E731
  run("git", "init", "-q", "-b", "main")
  run("git", "config", "user.email", "test@example.invalid")
  run("git", "config", "user.name", "Test")
  (tmp_path / "file.txt").write_text("original\n")
  run("git", "add", "file.txt")
  run("git", "commit", "-q", "-m", "initial")
  return tmp_path


def test_clean_repo(repo: Path) -> None:
  info = git_info(repo)
  assert info.available
  assert len(info.sha or "") == 40
  assert info.short_sha == (info.sha or "")[:10]
  assert info.branch == "main"
  assert info.dirty is False
  assert info.patch is None
  assert info.describe() == f"main@{info.short_sha}"


def test_dirty_repo_captures_a_patch(repo: Path) -> None:
  (repo / "file.txt").write_text("modified\n")
  info = git_info(repo)
  assert info.dirty is True
  assert info.patch is not None
  assert "-original" in info.patch and "+modified" in info.patch
  assert info.describe().endswith("(dirty)")


def test_untracked_file_counts_as_dirty(repo: Path) -> None:
  """An untracked file can absolutely change a run, so it must mark the tree dirty."""
  (repo / "sneaky_override.py").write_text("LR = 999\n")
  assert git_info(repo).dirty is True


def test_outside_a_repo_degrades_gracefully(tmp_path: Path) -> None:
  info = git_info(tmp_path)
  assert info == GitInfo()
  assert info.available is False
  assert info.describe() == "no git information available"


def test_to_dict_excludes_the_patch_and_is_json_safe(repo: Path) -> None:
  (repo / "file.txt").write_text("modified\n")
  payload = git_info(repo).to_dict()
  assert "patch" not in payload, "the patch goes to its own file, not into metadata.json"
  assert payload["dirty"] is True
  json.dumps(payload)  # must not raise


def test_accepts_a_file_path_not_just_a_directory(repo: Path) -> None:
  assert git_info(repo / "file.txt").available


# --------------------------------------------------------------------------- env


def test_package_versions_finds_csc() -> None:
  versions = package_versions()
  assert versions["csc"] == "0.1.0"


def test_package_versions_ignores_absent_packages() -> None:
  assert package_versions(("definitely-not-installed-xyz",)) == {}


def test_env_info_is_json_serialisable() -> None:
  payload = env_info(probe_gpus=False).to_dict()
  json.dumps(payload)
  assert payload["hostname"]
  assert payload["pid"] > 0
  assert isinstance(payload["argv"], list)
  assert payload["gpus"] == []


def test_env_info_records_tracked_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,4")
  monkeypatch.delenv("XLA_FLAGS", raising=False)
  recorded = env_info(probe_gpus=False).env
  assert recorded["CUDA_VISIBLE_DEVICES"] == "3,4"
  assert "XLA_FLAGS" not in recorded, "unset variables must be omitted, not stored as None"


def test_utc_now_iso_format() -> None:
  stamp = utc_now_iso()
  assert stamp.endswith("Z")
  assert len(stamp) == 20  # YYYY-MM-DDTHH:MM:SSZ
  assert "." not in stamp


# --------------------------------------------------------------------------- timing


def test_stopwatch_accumulates() -> None:
  watch = Stopwatch()
  for _ in range(3):
    with watch():
      time.sleep(0.005)
  assert watch.count == 3
  assert watch.total_s >= 0.015


def test_stopwatch_records_time_even_when_the_body_raises() -> None:
  watch = Stopwatch()
  with pytest.raises(RuntimeError), watch():
    time.sleep(0.005)
    raise RuntimeError("boom")
  assert watch.count == 1
  assert watch.total_s >= 0.005


def test_step_timer_separates_data_wait_from_compute() -> None:
  timer = StepTimer()
  for _ in range(4):
    with timer.data():
      time.sleep(0.010)
    with timer.compute():
      time.sleep(0.002)
    timer.end_step(batch_size=8)

  summary = timer.summarise_and_reset()
  assert summary.steps == 4
  assert summary.data_wait_ms > summary.compute_ms
  assert 0.5 < summary.data_wait_fraction < 1.0, "data-bound loop must report a high fraction"
  assert summary.examples_per_s > 0
  assert summary.step_ms >= summary.data_wait_ms + summary.compute_ms - 1.0


def test_step_timer_resets_between_windows() -> None:
  timer = StepTimer()
  with timer.data():
    time.sleep(0.005)
  timer.end_step(4)
  timer.summarise_and_reset()

  second = timer.summarise_and_reset()
  assert second.steps == 0
  assert second.data_wait_ms == pytest.approx(0.0, abs=1e-6)


def test_timing_summary_is_json_safe() -> None:
  timer = StepTimer()
  timer.end_step(1)
  json.dumps(timer.summarise_and_reset().to_dict())
