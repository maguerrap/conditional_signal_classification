"""A SLURM backend.

The local backend owns one node.  This one hands jobs to a scheduler that owns many, which changes
two things: the job is described by a script rather than launched directly, and "has it finished?"
becomes a query against the controller instead of a wait on a child process.

The generated script is deliberately plain and fully expanded -- no shell loops, no variable
indirection, one job per submission.  A batch script is the artefact somebody reads at 2 a.m. when
a cell has been queued for six hours, and one that computes its own arguments is one they have to
run in their head first.
"""

from __future__ import annotations

import dataclasses
import shutil
import subprocess
from pathlib import Path
from typing import ClassVar

from csc.parallel.scheduler import Job

__all__ = ["SlurmBackend", "SlurmConfig", "render_script"]


@dataclasses.dataclass(frozen=True)
class SlurmConfig:
  """The resource request.  Everything here appears verbatim in the script."""

  partition: str = "gpu"
  gpus_per_job: int = 1
  cpus_per_task: int = 8
  memory: str = "64G"
  time_limit: str = "12:00:00"
  account: str | None = None
  qos: str | None = None
  #: Lines run before the job, e.g. ``module load cuda`` or ``source ~/.venv/bin/activate``.
  setup: tuple[str, ...] = ()

  def __post_init__(self) -> None:
    if self.gpus_per_job < 1:
      raise ValueError(f"gpus_per_job must be >= 1, got {self.gpus_per_job}")
    if self.cpus_per_task < 1:
      raise ValueError(f"cpus_per_task must be >= 1, got {self.cpus_per_task}")


def render_script(job: Job, config: SlurmConfig, *, log_dir: Path) -> str:
  """The sbatch script for one job.

  ``CUDA_VISIBLE_DEVICES`` is *not* set: SLURM already restricts the job to its allocation, and
  setting it again on top of that allocation is how a job ends up unable to see the card it was
  given.  The memory fraction is left at the default for the same reason -- a SLURM job has the
  whole GPU it asked for.
  """
  lines = [
    "#!/bin/bash",
    f"#SBATCH --job-name={job.name}",
    f"#SBATCH --partition={config.partition}",
    f"#SBATCH --gres=gpu:{config.gpus_per_job}",
    f"#SBATCH --cpus-per-task={config.cpus_per_task}",
    f"#SBATCH --mem={config.memory}",
    f"#SBATCH --time={config.time_limit}",
    f"#SBATCH --output={log_dir / (job.name + '.out')}",
    f"#SBATCH --error={log_dir / (job.name + '.err')}",
  ]
  if config.account:
    lines.append(f"#SBATCH --account={config.account}")
  if config.qos:
    lines.append(f"#SBATCH --qos={config.qos}")

  lines += ["", "set -euo pipefail", ""]
  lines += list(config.setup)
  if config.setup:
    lines.append("")
  lines.append(" ".join(job.command))
  lines.append("")
  return "\n".join(lines)


class SlurmHandle:
  """One submitted job.  ``poll`` asks the controller, not a child process."""

  #: States that mean the job is over.  Anything else is still queued or running.
  TERMINAL: ClassVar[dict[str, int]] = {
    "COMPLETED": 0,
    "FAILED": 1,
    "CANCELLED": 2,
    "TIMEOUT": 3,
    "OUT_OF_MEMORY": 4,
    "NODE_FAIL": 5,
    "PREEMPTED": 6,
  }

  def __init__(self, job_id: str) -> None:
    self.job_id = job_id
    self._returncode: int | None = None

  def state(self) -> str:
    result = subprocess.run(
      ["sacct", "-j", self.job_id, "--format=State", "--noheader", "--parsable2"],
      capture_output=True,
      text=True,
      check=False,
    )
    for line in result.stdout.splitlines():
      state = line.strip().split()[0] if line.strip() else ""
      if state:
        return state
    return "PENDING"

  def poll(self) -> int | None:
    if self._returncode is not None:
      return self._returncode
    state = self.state()
    if state in self.TERMINAL:
      self._returncode = self.TERMINAL[state]
    return self._returncode

  def terminate(self) -> None:
    subprocess.run(["scancel", self.job_id], check=False)


class SlurmBackend:
  """Submits each job with ``sbatch`` and tracks it through ``sacct``."""

  def __init__(self, config: SlurmConfig, script_dir: str | Path, log_dir: str | Path) -> None:
    self.config = config
    self.script_dir = Path(script_dir)
    self.log_dir = Path(log_dir)
    self.script_dir.mkdir(parents=True, exist_ok=True)
    self.log_dir.mkdir(parents=True, exist_ok=True)

  def script_path(self, job: Job) -> Path:
    return self.script_dir / f"{job.name}.sbatch"

  def write_script(self, job: Job) -> Path:
    path = self.script_path(job)
    path.write_text(render_script(job, self.config, log_dir=self.log_dir))
    path.chmod(0o755)
    return path

  def launch(self, job: Job, devices: tuple[int, ...]) -> SlurmHandle:
    # Devices are the cluster's business, not ours: the pool that produced this tuple was sized
    # to limit *concurrency*, and SLURM assigns the actual cards.
    del devices
    if shutil.which("sbatch") is None:
      raise RuntimeError("sbatch is not on PATH; this backend needs a SLURM controller")

    path = self.write_script(job)
    result = subprocess.run(
      ["sbatch", "--parsable", str(path)], capture_output=True, text=True, check=True
    )
    return SlurmHandle(result.stdout.strip().split(";")[0])
