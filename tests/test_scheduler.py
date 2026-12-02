"""Tests for the GPU-pool scheduler.

The property under test is that the pool is saturated but never over-booked.  Both halves matter:
an idle card is a wasted hour, and two jobs that each expect a whole card will both crawl and may
run out of memory -- at 3 a.m., a third of the way into a sweep.

Nothing here needs a GPU.  The pool is arithmetic over device indices, and jobs run through a fake
backend that records what it was given, which is also the only way to assert the *maximum*
concurrency a real backend would have hidden behind timing.
"""

from __future__ import annotations

import pytest

from csc.parallel.scheduler import GpuPool, Job, JobStatus, Scheduler

A100_NODE = list(range(16))


class FakeHandle:
  """Completes after ``ticks`` polls, so several jobs can be in flight at once."""

  def __init__(self, returncode: int = 0, ticks: int = 1) -> None:
    self.returncode = returncode
    self.remaining = ticks
    self.terminated = False

  def poll(self) -> int | None:
    if self.remaining > 0:
      self.remaining -= 1
      return None
    return self.returncode

  def terminate(self) -> None:
    self.terminated = True


class FakeBackend:
  """Records every launch, and tracks how many jobs were ever in flight simultaneously."""

  def __init__(self, *, ticks: int = 1, fail: set[str] | None = None, raise_on: str | None = None):
    self.ticks = ticks
    self.fail = fail or set()
    self.raise_on = raise_on
    self.launched: list[tuple[str, tuple[int, ...]]] = []
    self.live: set[str] = set()
    self.peak_live = 0
    self.device_load: dict[int, int] = {}
    self.peak_device_load = 0

  def launch(self, job: Job, devices: tuple[int, ...]) -> FakeHandle:
    if self.raise_on == job.name:
      raise RuntimeError("backend refused to start this job")
    self.launched.append((job.name, devices))
    self.live.add(job.name)
    self.peak_live = max(self.peak_live, len(self.live))
    for device in devices:
      self.device_load[device] = self.device_load.get(device, 0) + 1
      self.peak_device_load = max(self.peak_device_load, self.device_load[device])

    returncode = 1 if job.name in self.fail else 0
    handle = FakeHandle(returncode, self.ticks)
    outer = self

    class Tracked(FakeHandle):
      def poll(self_inner):
        code = handle.poll()
        if code is not None and job.name in outer.live:
          outer.live.discard(job.name)
          for device in devices:
            outer.device_load[device] -= 1
        return code

      def terminate(self_inner) -> None:
        handle.terminate()

    return Tracked(returncode, self.ticks)


def jobs(n: int, prefix: str = "job") -> list[Job]:
  return [Job(name=f"{prefix}{i}", command=["true", str(i)]) for i in range(n)]


# --------------------------------------------------------------------------- the pool


def test_sixteen_gpus_two_jobs_each_is_thirty_two_slots() -> None:
  pool = GpuPool(A100_NODE, jobs_per_gpu=2)
  assert len(pool) == 32
  assert pool.free_slots == 32


def test_the_pool_hands_out_every_slot_and_then_refuses() -> None:
  """The refusal is the whole safety property: there is no path to a slot that does not exist."""
  pool = GpuPool(A100_NODE, jobs_per_gpu=2)
  taken = [pool.acquire() for _ in range(32)]
  assert all(t is not None for t in taken)
  assert pool.acquire() is None, "the pool handed out a 33rd slot"


def test_released_slots_come_back() -> None:
  pool = GpuPool([0, 1], jobs_per_gpu=1)
  first = pool.acquire()
  assert first is not None
  pool.acquire()
  assert pool.acquire() is None
  pool.release(first[0])
  assert pool.acquire() is not None


def test_releasing_a_slot_twice_is_refused() -> None:
  """Double release is how a pool quietly over-books itself."""
  pool = GpuPool([0])
  slot, _ = pool.acquire()  # type: ignore[misc]
  pool.release(slot)
  with pytest.raises(KeyError, match="over-book"):
    pool.release(slot)


def test_multi_device_jobs_get_contiguous_blocks() -> None:
  """NVLink islands and NUMA domains follow the device order.

  A job handed devices 0, 5, 9, 14 pays for that on every collective, so blocks are contiguous
  rather than merely disjoint.
  """
  pool = GpuPool(A100_NODE, devices_per_job=4)
  assert len(pool) == 4
  blocks = [pool.acquire()[1] for _ in range(4)]  # type: ignore[index]
  assert blocks == [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15)]
  assert pool.acquire() is None


def test_multi_device_blocks_can_also_be_shared() -> None:
  pool = GpuPool(A100_NODE, devices_per_job=4, jobs_per_gpu=2)
  assert len(pool) == 8
  devices = [pool.acquire()[1] for _ in range(8)]  # type: ignore[index]
  assert sorted(set(devices)) == [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15)]
  assert all(devices.count(block) == 2 for block in set(devices))


def test_slots_spread_across_cards_before_doubling_up() -> None:
  """A sweep smaller than the pool should not put two jobs on one card while others idle."""
  pool = GpuPool([0, 1, 2, 3], jobs_per_gpu=2)
  first_four = [pool.acquire()[1] for _ in range(4)]  # type: ignore[index]
  assert sorted(first_four) == [(0,), (1,), (2,), (3,)]


def test_a_partial_trailing_block_is_not_handed_out() -> None:
  """Six cards with four per job is one block, not one-and-a-half."""
  pool = GpuPool(list(range(6)), devices_per_job=4)
  assert len(pool) == 1
  assert pool.acquire()[1] == (0, 1, 2, 3)  # type: ignore[index]


@pytest.mark.parametrize(
  ("kwargs", "message"),
  [
    ({"jobs_per_gpu": 0}, "jobs_per_gpu"),
    ({"devices_per_job": 0}, "devices_per_job"),
    ({"devices_per_job": 99}, "exceeds"),
  ],
)
def test_impossible_pools_are_refused(kwargs: dict, message: str) -> None:
  with pytest.raises(ValueError, match=message):
    GpuPool([0, 1], **kwargs)


def test_an_empty_pool_is_refused() -> None:
  with pytest.raises(ValueError, match="at least one device"):
    GpuPool([])


# --------------------------------------------------------------------------- the scheduler


def test_every_job_runs_exactly_once() -> None:
  backend = FakeBackend()
  scheduler = Scheduler(GpuPool([0, 1]), backend, poll_interval=0)
  results = scheduler.run(jobs(10))

  assert len(results) == 10
  assert sorted(r.name for r in results) == sorted(j.name for j in jobs(10))
  assert len(backend.launched) == 10
  assert all(r.status == JobStatus.DONE for r in results)


def test_concurrency_never_exceeds_the_pool() -> None:
  """**The property the whole module exists for.**

  Measured from the backend rather than inferred from the scheduler's own bookkeeping, because
  the bookkeeping is exactly what would be wrong.
  """
  backend = FakeBackend(ticks=3)
  Scheduler(GpuPool(A100_NODE, jobs_per_gpu=2), backend, poll_interval=0).run(jobs(200))

  assert backend.peak_live <= 32, f"{backend.peak_live} jobs were in flight on 32 slots"
  assert backend.peak_device_load <= 2, "a card was given more jobs than jobs_per_gpu"


def test_the_pool_is_actually_saturated() -> None:
  """An idle card is a wasted hour; the loop must fill the pool before waiting on anything."""
  backend = FakeBackend(ticks=5)
  Scheduler(GpuPool(A100_NODE, jobs_per_gpu=2), backend, poll_interval=0).run(jobs(200))
  assert backend.peak_live == 32


def test_a_failing_job_does_not_stop_the_sweep() -> None:
  """Twenty configs where one has a typo should give nineteen results and one error."""
  backend = FakeBackend(fail={"job7"})
  results = Scheduler(GpuPool([0, 1]), backend, poll_interval=0).run(jobs(20))

  assert len(results) == 20
  failed = [r for r in results if r.status == JobStatus.FAILED]
  assert [r.name for r in failed] == ["job7"]
  assert failed[0].returncode == 1


def test_a_backend_that_cannot_start_a_job_is_a_failure_not_a_crash() -> None:
  backend = FakeBackend(raise_on="job3")
  results = Scheduler(GpuPool([0, 1]), backend, poll_interval=0).run(jobs(6))

  assert len(results) == 6
  assert [r.name for r in results if r.status == JobStatus.FAILED] == ["job3"]


def test_a_slot_is_returned_when_a_launch_raises() -> None:
  """Otherwise one bad config permanently shrinks the pool for the rest of the sweep."""
  backend = FakeBackend(raise_on="job0")
  pool = GpuPool([0])
  Scheduler(pool, backend, poll_interval=0).run(jobs(4))
  assert pool.free_slots == len(pool)


def test_every_slot_is_returned_at_the_end() -> None:
  pool = GpuPool(A100_NODE, jobs_per_gpu=2)
  Scheduler(pool, FakeBackend(ticks=2), poll_interval=0).run(jobs(50))
  assert pool.free_slots == 32
  assert pool.busy_devices == ()


def test_events_are_reported_as_they_happen() -> None:
  seen: list[tuple[str, str]] = []
  scheduler = Scheduler(
    GpuPool([0]),
    FakeBackend(),
    poll_interval=0,
    on_event=lambda kind, job, _: seen.append((kind, job.name)),
  )
  scheduler.run(jobs(3))

  assert [k for k, _ in seen].count("launched") == 3
  assert [k for k, _ in seen].count(JobStatus.DONE) == 3


def test_no_jobs_is_not_an_error() -> None:
  assert Scheduler(GpuPool([0]), FakeBackend(), poll_interval=0).run([]) == []


def test_a_job_needs_a_name_and_a_command() -> None:
  with pytest.raises(ValueError, match="needs a name"):
    Job(name="", command=["true"])
  with pytest.raises(ValueError, match="empty command"):
    Job(name="x", command=[])


def test_results_report_the_devices_the_job_actually_used() -> None:
  """The devices come from the launch, not from re-reading the pool after the slot was freed."""
  pool = GpuPool(A100_NODE, devices_per_job=4)
  results = Scheduler(pool, FakeBackend(), poll_interval=0).run(jobs(4))
  assert sorted(r.devices for r in results) == [
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (8, 9, 10, 11),
    (12, 13, 14, 15),
  ]
