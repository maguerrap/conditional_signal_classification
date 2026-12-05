"""A GPU-pool job scheduler.

The node has sixteen A100s and the study has a few hundred short runs, so the scheduling problem is
the easy one: no job needs more memory than a card, most need far less, and none of them talk to
each other.  What matters is that the pool is *saturated* and never *over-booked* -- two jobs that
each expect a whole card will both slow to a crawl and may OOM, and an idle card is a wasted hour.

So the pool is modelled as a fixed list of **slots** rather than as a set of devices.  A slot is the
tuple of devices one job gets, and the number of slots is decided once, up front:

    slots = (len(devices) // devices_per_job) * jobs_per_gpu

Sixteen cards with one device per job and two jobs per card is thirty-two slots; four cards per job
is four slots of four contiguous devices.  Contiguity is not cosmetic -- NVLink islands and NUMA
domains follow the device order, so a job given devices 0, 5, 9, 14 pays for every collective.

Nothing here launches anything.  The scheduler drives a :class:`Backend`, which is what makes it
testable without a GPU and what lets the same loop drive local subprocesses or SLURM.
"""

from __future__ import annotations

import contextlib
import dataclasses
import time
from collections.abc import Callable, Iterable, Sequence
from typing import Protocol

__all__ = [
  "Backend",
  "GpuPool",
  "Job",
  "JobResult",
  "JobStatus",
  "Scheduler",
]


class JobStatus:
  """Terminal states a job can reach.  Strings, because they are also SQLite column values."""

  PENDING = "pending"
  RUNNING = "running"
  DONE = "done"
  FAILED = "failed"
  CANCELLED = "cancelled"


@dataclasses.dataclass(frozen=True)
class Job:
  """One unit of work: a command, and enough identity to resume a sweep."""

  #: Stable identity.  A resumed sweep matches on this, so it must not depend on run order.
  name: str
  #: argv, already fully resolved.  The scheduler adds no arguments of its own.
  command: Sequence[str]
  #: Free-form, recorded in the sweep state for reporting: config hash, seed, tags.
  metadata: dict[str, object] = dataclasses.field(default_factory=dict)

  def __post_init__(self) -> None:
    if not self.name:
      raise ValueError("a job needs a name; it is how a resumed sweep identifies it")
    if not self.command:
      raise ValueError(f"job {self.name!r} has an empty command")


@dataclasses.dataclass(frozen=True)
class JobResult:
  name: str
  status: str
  returncode: int | None
  devices: tuple[int, ...]
  seconds: float


class Handle(Protocol):
  """A launched job.  ``poll`` returns ``None`` while it runs, else its exit code."""

  def poll(self) -> int | None: ...

  def terminate(self) -> None: ...


class Backend(Protocol):
  """How a job is actually started.  Local subprocesses, SLURM, or a fake one in tests."""

  def launch(self, job: Job, devices: tuple[int, ...]) -> Handle: ...


class GpuPool:
  """Fixed slots over an ordered list of devices.

  Sizing the pool once, up front, is what makes over-booking impossible: there is no code path
  that hands out a slot that does not exist.  The alternative -- tracking per-device free memory
  and deciding at launch time -- reads as more flexible and is how a sweep ends up with three
  jobs on one card at 3 a.m.
  """

  def __init__(
    self,
    devices: Sequence[int],
    *,
    jobs_per_gpu: int = 1,
    devices_per_job: int = 1,
  ) -> None:
    if not devices:
      raise ValueError("the pool needs at least one device")
    if jobs_per_gpu < 1:
      raise ValueError(f"jobs_per_gpu must be >= 1, got {jobs_per_gpu}")
    if devices_per_job < 1:
      raise ValueError(f"devices_per_job must be >= 1, got {devices_per_job}")
    if devices_per_job > len(devices):
      raise ValueError(
        f"devices_per_job ({devices_per_job}) exceeds the {len(devices)} devices available"
      )

    self.devices = tuple(devices)
    self.jobs_per_gpu = jobs_per_gpu
    self.devices_per_job = devices_per_job

    blocks = [
      self.devices[i : i + devices_per_job]
      for i in range(0, len(self.devices) - devices_per_job + 1, devices_per_job)
    ]
    # Every block gets `jobs_per_gpu` slots.  Ordering the slots block-major means a partly
    # loaded pool spreads across cards before doubling up on one, which matters when the sweep
    # is smaller than the pool.
    self._slots: list[tuple[int, ...]] = [block for _ in range(jobs_per_gpu) for block in blocks]
    self._free: list[int] = list(range(len(self._slots)))
    self._held: dict[int, tuple[int, ...]] = {}

  def __len__(self) -> int:
    return len(self._slots)

  @property
  def free_slots(self) -> int:
    return len(self._free)

  @property
  def busy_devices(self) -> tuple[int, ...]:
    return tuple(sorted(d for devices in self._held.values() for d in devices))

  def acquire(self) -> tuple[int, tuple[int, ...]] | None:
    """Take a slot, returning ``(slot_id, devices)``, or ``None`` when the pool is full."""
    if not self._free:
      return None
    slot = self._free.pop(0)
    devices = self._slots[slot]
    self._held[slot] = devices
    return slot, devices

  def release(self, slot: int) -> None:
    if slot not in self._held:
      raise KeyError(f"slot {slot} is not held; releasing it twice would over-book the pool")
    del self._held[slot]
    self._free.append(slot)
    self._free.sort()


class Scheduler:
  """Runs a list of jobs over a pool, keeping every slot busy until the queue drains."""

  def __init__(
    self,
    pool: GpuPool,
    backend: Backend,
    *,
    poll_interval: float = 1.0,
    launch_delay: float = 0.0,
    on_event: Callable[[str, Job, JobResult | None], None] | None = None,
  ) -> None:
    self.pool = pool
    self.backend = backend
    self.poll_interval = poll_interval
    self.launch_delay = launch_delay
    self.on_event = on_event or (lambda *_: None)

  def run(self, jobs: Iterable[Job]) -> list[JobResult]:
    """Run every job, returning one result each, in completion order.

    A job that fails does not stop the sweep.  Twenty configurations where one has a typo
    should produce nineteen results and one error, not nothing -- and the surviving nineteen
    are usually what the afternoon was for.
    """
    pending = list(jobs)
    running: dict[int, tuple[Job, Handle, float, tuple[int, ...]]] = {}
    results: list[JobResult] = []

    try:
      while pending or running:
        while pending:
          taken = self.pool.acquire()
          if taken is None:
            break
          slot, devices = taken
          job = pending.pop(0)
          try:
            handle = self.backend.launch(job, devices)
          except Exception as exc:  # a backend that cannot start is a failed job, not a crash
            self.pool.release(slot)
            results.append(JobResult(job.name, JobStatus.FAILED, None, devices, 0.0))
            self.on_event("failed", job, results[-1])
            del exc
            continue
          running[slot] = (job, handle, time.monotonic(), devices)
          self.on_event("launched", job, None)
          if self.launch_delay > 0 and pending:
            time.sleep(self.launch_delay)

        finished = [(slot, entry) for slot, entry in running.items() if entry[1].poll() is not None]
        for slot, (job, handle, started, devices) in finished:
          returncode = handle.poll()
          del running[slot]
          self.pool.release(slot)
          result = JobResult(
            name=job.name,
            status=JobStatus.DONE if returncode == 0 else JobStatus.FAILED,
            returncode=returncode,
            devices=devices,
            seconds=time.monotonic() - started,
          )
          results.append(result)
          self.on_event(result.status, job, result)

        if running and not finished:
          time.sleep(self.poll_interval)
    except (KeyboardInterrupt, SystemExit):
      for _slot, (_job, handle, _started, _devices) in list(running.items()):
        with contextlib.suppress(Exception):
          handle.terminate()
      raise

    return results
