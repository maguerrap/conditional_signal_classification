"""Environment provenance: what machine, what libraries, what command.

Written into every run directory as ``metadata.json`` *before* training starts, so a job that
crashes in epoch 1 is still diagnosable.  Nothing here imports JAX at module level -- the version
probe imports lazily and tolerates absence, because this module is also used by the offline
analysis tooling on machines with no accelerator stack installed.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import os
import platform
import shutil
import socket
import subprocess
import sys
from datetime import UTC, datetime

__all__ = ["EnvInfo", "env_info", "gpu_names", "package_versions", "utc_now_iso"]

#: Packages whose exact version can change numerical results.  Recorded verbatim.
_TRACKED_PACKAGES = (
  "jax",
  "jaxlib",
  "flax",
  "optax",
  "orbax-checkpoint",
  "grain",
  "numpy",
  "h5py",
  "einops",
  "chex",
  "csc",
)

#: Environment variables that alter accelerator behaviour.  Recorded so a run can be replayed.
_TRACKED_ENV = (
  "CUDA_VISIBLE_DEVICES",
  "JAX_PLATFORMS",
  "XLA_FLAGS",
  "XLA_PYTHON_CLIENT_PREALLOCATE",
  "XLA_PYTHON_CLIENT_MEM_FRACTION",
  "OMP_NUM_THREADS",
  "MKL_NUM_THREADS",
  "SLURM_JOB_ID",
  "SLURM_ARRAY_TASK_ID",
  "SLURM_NODELIST",
)


def utc_now_iso() -> str:
  """Current UTC time, second resolution, ISO-8601 with an explicit ``Z``.

  Returns:
    A timestamp like ``2026-09-05T18:04:11Z``.
  """
  return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def package_versions(names: tuple[str, ...] = _TRACKED_PACKAGES) -> dict[str, str]:
  """Installed versions of the packages that can affect numerical results.

  Args:
    names: distribution names to look up; defaults to the tracked set.

  Returns:
    Name to version, omitting anything not installed.
  """
  out: dict[str, str] = {}
  for name in names:
    try:
      out[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
      continue
  return out


def gpu_names() -> list[str]:
  """GPU model names via ``nvidia-smi``, or ``[]`` when unavailable.

  Deliberately shells out rather than importing JAX: this runs in the sweep parent process,
  which must stay free of an initialised accelerator backend so its children can each claim a
  different device.

  Returns:
    One name per visible GPU, or an empty list when there is no ``nvidia-smi``.
  """
  if shutil.which("nvidia-smi") is None:
    return []
  try:
    result = subprocess.run(
      ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
      capture_output=True,
      text=True,
      timeout=15,
      check=False,
    )
  except (OSError, subprocess.SubprocessError):
    return []
  if result.returncode != 0:
    return []
  return [line.strip() for line in result.stdout.splitlines() if line.strip()]


@dataclasses.dataclass(frozen=True)
class EnvInfo:
  """Everything about the execution environment worth keeping.

  Attributes:
    hostname: the machine the run started on.
    platform: OS and release string.
    python_version: interpreter version.
    executable: path to the interpreter, which identifies the environment.
    argv: the command line, verbatim.
    cwd: working directory at launch, which relative paths resolve against.
    pid: process id, for matching against scheduler logs.
    started_utc: launch time, ISO-8601.
    packages: versions of the libraries that can change numerical results.
    gpus: model name per visible GPU.
    env: the tracked accelerator environment variables that were set.
  """

  hostname: str
  platform: str
  python_version: str
  executable: str
  argv: tuple[str, ...]
  cwd: str
  pid: int
  started_utc: str
  packages: dict[str, str]
  gpus: tuple[str, ...]
  env: dict[str, str]

  def to_dict(self) -> dict[str, object]:
    """JSON-serialisable form.

    Returns:
      The fields, with tuples flattened to lists.
    """
    payload = dataclasses.asdict(self)
    payload["argv"] = list(self.argv)
    payload["gpus"] = list(self.gpus)
    return payload


def env_info(*, probe_gpus: bool = True) -> EnvInfo:
  """Collect the execution environment.

  Args:
    probe_gpus: set ``False`` in tests and in tight loops; the ``nvidia-smi`` call costs
      roughly 100 ms.

  Returns:
    A snapshot of the machine, the libraries and the command.
  """
  return EnvInfo(
    hostname=socket.gethostname(),
    platform=platform.platform(),
    python_version=sys.version.split()[0],
    executable=sys.executable,
    argv=tuple(sys.argv),
    cwd=os.getcwd(),
    pid=os.getpid(),
    started_utc=utc_now_iso(),
    packages=package_versions(),
    gpus=tuple(gpu_names()) if probe_gpus else (),
    env={k: v for k in _TRACKED_ENV if (v := os.environ.get(k)) is not None},
  )
