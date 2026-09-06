"""Tests for the SLURM backend.

The script is the artefact somebody reads at 2 a.m. when a cell has been queued for six hours, so
it is compared against a golden file: any change to what gets submitted should be a deliberate,
reviewable diff rather than something noticed after a thousand jobs ran with the wrong time limit.

Nothing here submits anything.  ``sbatch`` is not on this machine, and the parts that need it are
the two thin ones -- ``sbatch --parsable`` in, job id out.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from csc.parallel.scheduler import Job
from csc.parallel.slurm import SlurmBackend, SlurmConfig, SlurmHandle, render_script

GOLDEN = Path(__file__).parent / "golden" / "job.sbatch"


def a_job() -> Job:
  return Job(
    name="cond_ablation_cnn_film_seed0-a1b2c3d4",
    command=[
      "python",
      "-m",
      "csc.launch.train",
      "--config",
      "/runs/configs/cond_ablation_cnn_film_seed0-a1b2c3d4.json",
      "--manifest",
      "/data/v2/study/manifest.json",
      "--workdir",
      "/runs",
    ],
  )


def a_config() -> SlurmConfig:
  return SlurmConfig(
    partition="a100",
    gpus_per_job=1,
    cpus_per_task=8,
    memory="64G",
    time_limit="12:00:00",
    account="optics",
    setup=("module load cuda/12.2", "source /opt/venv/bin/activate"),
  )


# --------------------------------------------------------------------------- the script


def test_the_script_matches_the_golden_file() -> None:
  """A change to what gets submitted should be a reviewable diff, not a surprise."""
  rendered = render_script(a_job(), a_config(), log_dir=Path("/runs/slurm_logs"))
  if not GOLDEN.is_file():  # pragma: no cover - first run writes the golden
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(rendered)
  assert rendered == GOLDEN.read_text()


def test_the_script_does_not_set_cuda_visible_devices() -> None:
  """**The difference from the local backend.**

  SLURM already restricts the job to its allocation.  Setting the variable again on top of that
  is how a job ends up unable to see the card it was given.
  """
  assert "CUDA_VISIBLE_DEVICES" not in render_script(a_job(), a_config(), log_dir=Path("/logs"))


def test_the_command_appears_fully_expanded() -> None:
  """No shell loops or variable indirection: the script should not need running in your head."""
  script = render_script(a_job(), a_config(), log_dir=Path("/logs"))
  assert "python -m csc.launch.train --config" in script

  body = script.split("set -euo pipefail", 1)[1]
  command_line = body.strip().splitlines()[-1]
  assert "$" not in command_line, f"the command interpolates a shell variable: {command_line}"
  assert not any(line.strip().startswith(("for ", "while ")) for line in body.splitlines())


def test_setup_lines_run_before_the_job() -> None:
  script = render_script(a_job(), a_config(), log_dir=Path("/logs"))
  assert script.index("module load cuda/12.2") < script.index("csc.launch.train")


def test_optional_directives_are_omitted_when_unset() -> None:
  script = render_script(a_job(), SlurmConfig(), log_dir=Path("/logs"))
  assert "--account" not in script
  assert "--qos" not in script


def test_resources_reach_the_directives() -> None:
  config = SlurmConfig(partition="debug", gpus_per_job=4, cpus_per_task=32, memory="256G")
  script = render_script(a_job(), config, log_dir=Path("/logs"))
  assert "#SBATCH --partition=debug" in script
  assert "#SBATCH --gres=gpu:4" in script
  assert "#SBATCH --cpus-per-task=32" in script
  assert "#SBATCH --mem=256G" in script


def test_logs_are_per_job() -> None:
  script = render_script(a_job(), a_config(), log_dir=Path("/runs/slurm_logs"))
  assert "/runs/slurm_logs/cond_ablation_cnn_film_seed0-a1b2c3d4.out" in script
  assert "/runs/slurm_logs/cond_ablation_cnn_film_seed0-a1b2c3d4.err" in script


@pytest.mark.parametrize("kwargs", [{"gpus_per_job": 0}, {"cpus_per_task": 0}])
def test_impossible_requests_are_refused(kwargs: dict) -> None:
  with pytest.raises(ValueError):
    SlurmConfig(**kwargs)


def test_the_script_is_written_and_executable(tmp_path: Path) -> None:
  backend = SlurmBackend(a_config(), tmp_path / "scripts", tmp_path / "logs")
  path = backend.write_script(a_job())

  assert path.is_file()
  assert path.stat().st_mode & 0o111, "sbatch scripts should be executable"
  assert path.read_text().startswith("#!/bin/bash")


# --------------------------------------------------------------------------- state mapping


@pytest.mark.parametrize(
  ("state", "returncode"),
  [("COMPLETED", 0), ("FAILED", 1), ("CANCELLED", 2), ("TIMEOUT", 3), ("OUT_OF_MEMORY", 4)],
)
def test_terminal_states_map_to_exit_codes(state: str, returncode: int, monkeypatch) -> None:
  handle = SlurmHandle("12345")
  monkeypatch.setattr(handle, "state", lambda: state)
  assert handle.poll() == returncode


@pytest.mark.parametrize("state", ["PENDING", "RUNNING", "CONFIGURING", "COMPLETING"])
def test_non_terminal_states_read_as_still_running(state: str, monkeypatch) -> None:
  handle = SlurmHandle("12345")
  monkeypatch.setattr(handle, "state", lambda: state)
  assert handle.poll() is None


def test_a_settled_result_is_not_requeried(monkeypatch) -> None:
  """One sacct call per job, not one per poll: a sweep polls a lot and the controller is shared."""
  handle = SlurmHandle("12345")
  calls = 0

  def counting_state() -> str:
    nonlocal calls
    calls += 1
    return "COMPLETED"

  monkeypatch.setattr(handle, "state", counting_state)
  assert handle.poll() == 0
  assert handle.poll() == 0
  assert calls == 1


def test_launching_without_slurm_is_a_clear_error(tmp_path: Path, monkeypatch) -> None:
  monkeypatch.setattr("csc.parallel.slurm.shutil.which", lambda _: None)
  backend = SlurmBackend(a_config(), tmp_path / "s", tmp_path / "l")
  with pytest.raises(RuntimeError, match="sbatch is not on PATH"):
    backend.launch(a_job(), (0,))
