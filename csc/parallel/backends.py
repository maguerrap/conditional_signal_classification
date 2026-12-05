"""How a job is actually started.

**Device selection belongs here, not in the library.**  Setting ``CUDA_VISIBLE_DEVICES`` at import
time inside library modules makes every other card unreachable and stops a script being run twice
on one host.  The backend sets it per job, in the child's environment, and nothing in ``csc`` ever
reads it.

Two more environment settings matter as much and are easier to forget:

``XLA_PYTHON_CLIENT_MEM_FRACTION``
    JAX preallocates ~75% of a card by default.  Two jobs per card then fail on the second one's
    first allocation, and the failure looks like a model that is too big rather than like a
    scheduling mistake.  The backend divides the card between the jobs sharing it.

``XLA_PYTHON_CLIENT_PREALLOCATE``
    Left on.  Preallocation is what keeps a long run from fragmenting, and turning it off to make
    co-tenancy work trades a reliable failure for an unpredictable one.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from csc.parallel.scheduler import Job

__all__ = ["LocalBackend", "job_environment"]


def job_environment(
  devices: tuple[int, ...],
  *,
  jobs_per_gpu: int = 1,
  memory_headroom: float = 0.9,
  base: dict[str, str] | None = None,
) -> dict[str, str]:
  """The environment one job runs in.

  ``memory_headroom`` leaves a little of the card unclaimed: XLA's fraction is of *total* memory,
  and the CUDA context, cuDNN workspaces and the driver itself are not part of the fraction.
  Asking for exactly ``1 / jobs_per_gpu`` each is how two jobs that should fit both fail.
  """
  if not devices:
    raise ValueError("a job needs at least one device")
  if jobs_per_gpu < 1:
    raise ValueError(f"jobs_per_gpu must be >= 1, got {jobs_per_gpu}")

  environment = dict(os.environ if base is None else base)
  environment["CUDA_VISIBLE_DEVICES"] = ",".join(str(d) for d in devices)
  environment["XLA_PYTHON_CLIENT_MEM_FRACTION"] = f"{memory_headroom / jobs_per_gpu:.4f}"
  environment.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
  # The job sees its devices renumbered from zero by CUDA_VISIBLE_DEVICES, so anything that
  # wants to know which physical cards it got has to be told separately.
  environment["CSC_PHYSICAL_DEVICES"] = ",".join(str(d) for d in devices)
  return environment


import contextlib
import signal


class ProcessHandle:
  """A process handle that terminates the entire process group upon cancellation."""

  def __init__(self, process: subprocess.Popen) -> None:
    self.process = process

  @property
  def pid(self) -> int:
    return self.process.pid

  def poll(self) -> int | None:
    return self.process.poll()

  def wait(self, timeout: float | None = None) -> int:
    return self.process.wait(timeout=timeout)

  def __getattr__(self, name: str):
    return getattr(self.process, name)

  def terminate(self) -> None:
    if self.process.poll() is not None:
      return
    try:
      os.killpg(self.process.pid, signal.SIGTERM)
      self.process.wait(timeout=3.0)
    except (ProcessLookupError, subprocess.TimeoutExpired):
      with contextlib.suppress(ProcessLookupError):
        os.killpg(self.process.pid, signal.SIGKILL)
    except Exception:
      self.process.terminate()


class LocalBackend:
  """Runs each job as a subprocess on this node, with its own log file.

  Output goes to a file rather than to the sweep's stdout: sixteen concurrent jobs interleaving
  their progress bars is unreadable, and the one job that failed is the one whose output you
  need in full.
  """

  def __init__(
    self,
    log_dir: str | Path,
    *,
    jobs_per_gpu: int = 1,
    memory_headroom: float = 0.9,
    env: dict[str, str] | None = None,
  ) -> None:
    self.log_dir = Path(log_dir)
    self.log_dir.mkdir(parents=True, exist_ok=True)
    self.jobs_per_gpu = jobs_per_gpu
    self.memory_headroom = memory_headroom
    self.env = env

  def log_path(self, job: Job) -> Path:
    return self.log_dir / f"{job.name}.log"

  def launch(self, job: Job, devices: tuple[int, ...]) -> ProcessHandle:
    environment = job_environment(
      devices,
      jobs_per_gpu=self.jobs_per_gpu,
      memory_headroom=self.memory_headroom,
      base=self.env,
    )
    handle = self.log_path(job).open("w")
    handle.write(
      f"# {job.name}\n# devices: {','.join(map(str, devices))}\n"
      f"# command: {' '.join(job.command)}\n\n"
    )
    handle.flush()
    process = subprocess.Popen(
      list(job.command),
      stdout=handle,
      stderr=subprocess.STDOUT,
      env=environment,
      start_new_session=True,
    )
    # Closing our copy leaves the child holding the only handle, so the file is released as
    # soon as the job exits rather than when the sweep does.
    handle.close()
    return ProcessHandle(process)
