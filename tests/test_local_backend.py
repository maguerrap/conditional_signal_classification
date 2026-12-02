"""Tests for the local subprocess backend.

The environment a child gets is the whole contract, and it is invisible from the parent: a wrong
``CUDA_VISIBLE_DEVICES`` produces a job that trains perfectly well on the wrong card, and a wrong
memory fraction produces a job that dies on its first allocation with an error about model size.
So these tests read the environment back out of a real child process.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from csc.parallel.backends import LocalBackend, job_environment
from csc.parallel.scheduler import GpuPool, Job, JobStatus, Scheduler

DUMP_ENV = (
  "import json, os, sys; "
  "print(json.dumps({k: os.environ.get(k) for k in "
  "('CUDA_VISIBLE_DEVICES','XLA_PYTHON_CLIENT_MEM_FRACTION',"
  "'XLA_PYTHON_CLIENT_PREALLOCATE','CSC_PHYSICAL_DEVICES')}))"
)


def dump_job(name: str) -> Job:
  return Job(name=name, command=[sys.executable, "-c", DUMP_ENV])


def wait(process, timeout: float = 60.0) -> int:
  return process.wait(timeout=timeout)


# --------------------------------------------------------------------------- the environment


def test_devices_are_named_in_the_child_environment() -> None:
  """Each job is told which cards it owns, in its own environment.

  Setting ``CUDA_VISIBLE_DEVICES`` in the parent, or at import time in a library, would make
  every other card unreachable and stop two jobs sharing a host.
  """
  environment = job_environment((4, 5), base={})
  assert environment["CUDA_VISIBLE_DEVICES"] == "4,5"


def test_memory_is_divided_between_co_tenants() -> None:
  """JAX preallocates ~75% of a card, so two jobs per card fail without this."""
  alone = float(job_environment((0,), jobs_per_gpu=1, base={})["XLA_PYTHON_CLIENT_MEM_FRACTION"])
  shared = float(job_environment((0,), jobs_per_gpu=2, base={})["XLA_PYTHON_CLIENT_MEM_FRACTION"])
  quarter = float(job_environment((0,), jobs_per_gpu=4, base={})["XLA_PYTHON_CLIENT_MEM_FRACTION"])

  assert shared == pytest.approx(alone / 2)
  assert quarter == pytest.approx(alone / 4)
  assert 2 * shared < 1.0, "two jobs must not between them claim the whole card"


def test_headroom_is_left_for_the_driver() -> None:
  """The fraction is of *total* memory; the CUDA context is not inside it."""
  assert float(job_environment((0,), base={})["XLA_PYTHON_CLIENT_MEM_FRACTION"]) < 1.0


def test_preallocation_stays_on() -> None:
  """Turning it off to make co-tenancy work trades a reliable failure for an erratic one."""
  assert job_environment((0,), base={})["XLA_PYTHON_CLIENT_PREALLOCATE"] == "true"


def test_the_caller_can_still_override_preallocation() -> None:
  environment = job_environment((0,), base={"XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
  assert environment["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"


def test_physical_devices_are_recorded_separately() -> None:
  """CUDA renumbers the visible devices from zero, so the real ids have to be passed alongside."""
  environment = job_environment((12, 13), base={})
  assert environment["CUDA_VISIBLE_DEVICES"] == "12,13"
  assert environment["CSC_PHYSICAL_DEVICES"] == "12,13"


def test_the_surrounding_environment_is_inherited() -> None:
  environment = job_environment((0,), base={"PATH": "/usr/bin", "MY_TOKEN": "abc"})
  assert environment["PATH"] == "/usr/bin"
  assert environment["MY_TOKEN"] == "abc"


@pytest.mark.parametrize(("devices", "jobs_per_gpu"), [((), 1), ((0,), 0)])
def test_impossible_environments_are_refused(devices: tuple, jobs_per_gpu: int) -> None:
  with pytest.raises(ValueError):
    job_environment(devices, jobs_per_gpu=jobs_per_gpu, base={})


# --------------------------------------------------------------------------- launching


def test_the_child_really_sees_its_devices(tmp_path: Path) -> None:
  """Read back from a live subprocess, because that is the only thing that proves it."""
  backend = LocalBackend(tmp_path / "logs", jobs_per_gpu=2)
  job = dump_job("probe")
  process = backend.launch(job, (7,))
  assert wait(process) == 0

  body = backend.log_path(job).read_text()
  payload = json.loads(body.splitlines()[-1])
  assert payload["CUDA_VISIBLE_DEVICES"] == "7"
  assert float(payload["XLA_PYTHON_CLIENT_MEM_FRACTION"]) == pytest.approx(0.45)
  assert payload["CSC_PHYSICAL_DEVICES"] == "7"


def test_each_job_gets_its_own_log(tmp_path: Path) -> None:
  """Sixteen concurrent progress bars interleaved into one stream are unreadable."""
  backend = LocalBackend(tmp_path / "logs")
  for name in ("alpha", "beta"):
    assert wait(backend.launch(dump_job(name), (0,))) == 0

  assert (tmp_path / "logs" / "alpha.log").is_file()
  assert (tmp_path / "logs" / "beta.log").is_file()


def test_the_log_records_the_command_and_devices(tmp_path: Path) -> None:
  """Reproducing a failed cell should not require reconstructing the sweep's argument building."""
  backend = LocalBackend(tmp_path / "logs")
  job = dump_job("gamma")
  wait(backend.launch(job, (3, 4)))

  header = backend.log_path(job).read_text()
  assert "# devices: 3,4" in header
  assert "# command:" in header


# --------------------------------------------------------------------------- under the scheduler


def test_a_sweep_of_real_subprocesses_completes(tmp_path: Path) -> None:
  backend = LocalBackend(tmp_path / "logs")
  jobs = [Job(name=f"j{i}", command=[sys.executable, "-c", "print('ok')"]) for i in range(6)]

  results = Scheduler(GpuPool([0, 1]), backend, poll_interval=0.01).run(jobs)
  assert len(results) == 6
  assert all(r.status == JobStatus.DONE for r in results)


def test_one_crashing_job_does_not_stop_the_sweep(tmp_path: Path) -> None:
  """The surviving cells are usually what the afternoon was for."""
  backend = LocalBackend(tmp_path / "logs")
  jobs = [
    Job(name="good0", command=[sys.executable, "-c", "print('ok')"]),
    Job(name="bad", command=[sys.executable, "-c", "raise SystemExit(3)"]),
    Job(name="good1", command=[sys.executable, "-c", "print('ok')"]),
  ]

  results = Scheduler(GpuPool([0]), backend, poll_interval=0.01).run(jobs)
  by_name = {r.name: r for r in results}

  assert by_name["good0"].status == JobStatus.DONE
  assert by_name["good1"].status == JobStatus.DONE
  assert by_name["bad"].status == JobStatus.FAILED
  assert by_name["bad"].returncode == 3


def test_a_crashing_job_leaves_its_traceback_in_its_own_log(tmp_path: Path) -> None:
  backend = LocalBackend(tmp_path / "logs")
  job = Job(name="boom", command=[sys.executable, "-c", "raise RuntimeError('the reason')"])
  Scheduler(GpuPool([0]), backend, poll_interval=0.01).run([job])

  assert "RuntimeError: the reason" in backend.log_path(job).read_text()


def test_a_missing_executable_is_a_failed_job_not_a_crashed_sweep(tmp_path: Path) -> None:
  backend = LocalBackend(tmp_path / "logs")
  jobs = [
    Job(name="nonexistent", command=["/nonexistent/binary"]),
    Job(name="fine", command=[sys.executable, "-c", "print('ok')"]),
  ]

  results = Scheduler(GpuPool([0]), backend, poll_interval=0.01).run(jobs)
  by_name = {r.name: r.status for r in results}
  assert by_name == {"nonexistent": JobStatus.FAILED, "fine": JobStatus.DONE}
