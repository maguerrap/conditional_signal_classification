"""Tests for persistent sweep state and resuming.

A sweep of three hundred runs outlives a login session and any given node's uptime, so ``--resume``
is the normal way to invoke one rather than a recovery path.  These tests pin the two decisions
that make resuming trustworthy: completed cells are never re-run, and failed cells are *not*
retried unless asked -- otherwise a sweep with one bad config becomes an infinite loop.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from csc.parallel.scheduler import Job, JobResult, JobStatus
from csc.parallel.state import SweepState


def jobs(n: int) -> list[Job]:
  return [Job(name=f"cell{i}", command=["true"], metadata={"seed": i}) for i in range(n)]


def done(name: str) -> JobResult:
  return JobResult(name, JobStatus.DONE, 0, (0,), 1.5)


def failed(name: str, returncode: int = 1) -> JobResult:
  return JobResult(name, JobStatus.FAILED, returncode, (0,), 0.2)


@pytest.fixture
def state(tmp_path: Path) -> SweepState:
  with SweepState(tmp_path / "sweep.db") as opened:
    yield opened


# --------------------------------------------------------------------------- registering


def test_registering_is_idempotent(state: SweepState) -> None:
  """Resuming re-registers every cell; that must not reset the ones already finished."""
  state.register(jobs(5))
  state.record(done("cell2"))
  state.register(jobs(5))

  assert state.summary() == {JobStatus.PENDING: 4, JobStatus.DONE: 1}


def test_a_new_cell_joins_an_existing_sweep(state: SweepState) -> None:
  """Adding a configuration should run the new cell and leave the rest alone."""
  state.register(jobs(3))
  for name in ("cell0", "cell1", "cell2"):
    state.record(done(name))

  state.register(jobs(5))
  assert [j.name for j in state.pending(jobs(5))] == ["cell3", "cell4"]


def test_metadata_survives_the_round_trip(state: SweepState) -> None:
  state.register(jobs(2))
  assert {r.name: r.metadata["seed"] for r in state.all()} == {"cell0": 0, "cell1": 1}


# --------------------------------------------------------------------------- resuming


def test_completed_cells_are_skipped(state: SweepState) -> None:
  state.register(jobs(4))
  state.record(done("cell0"))
  state.record(done("cell2"))

  assert [j.name for j in state.pending(jobs(4))] == ["cell1", "cell3"]


def test_failed_cells_are_not_retried_by_default(state: SweepState) -> None:
  """**The decision this test exists to pin.**

  Re-running failures automatically turns a sweep with one bad config into an infinite loop, and a
  bad config is the *more* common reason for a red cell -- more common than a transient node
  failure. So retrying is opt-in.
  """
  state.register(jobs(3))
  state.record(failed("cell1"))

  assert [j.name for j in state.pending(jobs(3))] == ["cell0", "cell2"]


def test_failed_cells_are_retried_when_asked(state: SweepState) -> None:
  state.register(jobs(3))
  state.record(done("cell0"))
  state.record(failed("cell1"))

  assert [j.name for j in state.pending(jobs(3), retry_failed=True)] == ["cell1", "cell2"]


def test_a_cell_killed_mid_flight_is_queued_again(state: SweepState) -> None:
  """A row still marked running cannot be running -- this process just started."""
  state.register(jobs(3))
  state.mark_running("cell1")

  assert [j.name for j in state.pending(jobs(3))] == ["cell0", "cell1", "cell2"]


def test_resuming_preserves_the_given_order(state: SweepState) -> None:
  state.register(jobs(6))
  state.record(done("cell3"))
  assert [j.name for j in state.pending(jobs(6))] == ["cell0", "cell1", "cell2", "cell4", "cell5"]


def test_attempts_are_counted_across_resumes(state: SweepState) -> None:
  """How a flaky cell is told apart from a broken one."""
  state.register(jobs(1))
  for _ in range(3):
    state.mark_running("cell0")
    state.record(failed("cell0"))

  assert state.all()[0].attempts == 3


def test_reset_puts_cells_back_in_the_queue(state: SweepState) -> None:
  state.register(jobs(3))
  state.record(failed("cell0"))
  state.record(done("cell1"))

  assert state.reset(["cell0"]) == 1
  assert [j.name for j in state.pending(jobs(3))] == ["cell0", "cell2"]


def test_resetting_nothing_is_not_an_error(state: SweepState) -> None:
  state.register(jobs(2))
  assert state.reset([]) == 0


# --------------------------------------------------------------------------- reporting


def test_the_summary_counts_every_status(state: SweepState) -> None:
  state.register(jobs(5))
  state.record(done("cell0"))
  state.record(done("cell1"))
  state.record(failed("cell2"))

  assert state.summary() == {JobStatus.DONE: 2, JobStatus.FAILED: 1, JobStatus.PENDING: 2}


def test_failures_report_their_exit_code(state: SweepState) -> None:
  """ "Which cells failed and why" should be a query, not a walk over a thousand log files."""
  state.register(jobs(3))
  state.record(failed("cell1", returncode=137))

  rows = state.by_status(JobStatus.FAILED)
  assert [(r.name, r.returncode) for r in rows] == [("cell1", 137)]


def test_results_record_the_devices_and_duration(state: SweepState) -> None:
  state.register(jobs(1))
  state.record(JobResult("cell0", JobStatus.DONE, 0, (4, 5, 6, 7), 12.5))

  row = state.all()[0]
  assert row.devices == (4, 5, 6, 7)
  assert row.seconds == pytest.approx(12.5)


# --------------------------------------------------------------------------- persistence


def test_state_survives_the_process(tmp_path: Path) -> None:
  """The whole point: a sweep outlives the shell that started it."""
  path = tmp_path / "sweep.db"
  with SweepState(path) as first:
    first.register(jobs(4))
    first.record(done("cell0"))
    first.record(failed("cell1"))

  with SweepState(path) as second:
    assert second.summary() == {JobStatus.DONE: 1, JobStatus.FAILED: 1, JobStatus.PENDING: 2}
    assert [j.name for j in second.pending(jobs(4))] == ["cell2", "cell3"]


def test_a_second_reader_can_watch_a_sweep_in_progress(tmp_path: Path) -> None:
  """WAL mode: a status command must not block the sweep or see a torn row."""
  path = tmp_path / "sweep.db"
  with SweepState(path) as writer, SweepState(path) as reader:
    writer.register(jobs(3))
    writer.record(done("cell0"))
    assert reader.summary()[JobStatus.DONE] == 1
