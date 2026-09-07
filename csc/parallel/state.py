"""Persistent sweep state.

A sweep of three hundred runs takes longer than a login session, an uninterruptible-power window,
or anyone's patience with a flaky node.  So the sweep's progress lives in a SQLite file next to the
runs, and ``--resume`` is the normal way to invoke it rather than the recovery path.

**SQLite rather than a directory of sentinel files.** Sentinels are the obvious design and they are
fine until two things happen at once: a partially written sentinel looks exactly like a complete
one, and reporting "which cells failed and why" means stat-ing a thousand paths.  A single
transactional file gives atomic status updates for free and turns the report into a query.

**The job name is the key, and it is derived from the config hash**, so resuming after editing the
sweep file re-runs exactly the cells whose configuration changed and leaves the rest alone.  A
sweep keyed on enumeration order would silently re-run everything the moment a cell was inserted.
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

from csc.parallel.scheduler import Job, JobResult, JobStatus

__all__ = ["SweepState"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    name        TEXT PRIMARY KEY,
    status      TEXT NOT NULL,
    returncode  INTEGER,
    devices     TEXT,
    seconds     REAL,
    attempts    INTEGER NOT NULL DEFAULT 0,
    metadata    TEXT,
    updated_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs (status);
"""


@dataclasses.dataclass(frozen=True)
class Record:
  name: str
  status: str
  returncode: int | None
  devices: tuple[int, ...]
  seconds: float
  attempts: int
  metadata: dict


class SweepState:
  """The status of every cell of a sweep, on disk."""

  def __init__(self, path: str | Path) -> None:
    self.path = Path(path)
    self.path.parent.mkdir(parents=True, exist_ok=True)
    self._connection = sqlite3.connect(self.path, timeout=60.0, isolation_level=None)
    self._connection.row_factory = sqlite3.Row
    # WAL so a reader -- a status command, a notebook -- can look at a sweep in progress
    # without blocking the writer or seeing a torn row.
    self._connection.execute("PRAGMA journal_mode=WAL")
    self._connection.execute("PRAGMA busy_timeout = 60000")
    self._connection.executescript(_SCHEMA)

  # -- lifecycle ---------------------------------------------------------

  def close(self) -> None:
    self._connection.close()

  def __enter__(self) -> SweepState:
    return self

  def __exit__(self, *exc: object) -> None:
    self.close()

  # -- writing -----------------------------------------------------------

  def register(self, jobs: Iterable[Job]) -> None:
    """Add any job not already known, leaving existing rows -- and their status -- alone."""
    now = time.time()
    with self._connection:
      for job in jobs:
        self._connection.execute(
          "INSERT OR IGNORE INTO jobs (name, status, metadata, updated_at) VALUES (?, ?, ?, ?)",
          (job.name, JobStatus.PENDING, json.dumps(job.metadata, default=str), now),
        )

  def mark_running(self, name: str) -> None:
    with self._connection:
      self._connection.execute(
        "UPDATE jobs SET status = ?, attempts = attempts + 1, updated_at = ? WHERE name = ?",
        (JobStatus.RUNNING, time.time(), name),
      )

  def record(self, result: JobResult) -> None:
    with self._connection:
      self._connection.execute(
        "UPDATE jobs SET status = ?, returncode = ?, devices = ?, seconds = ?, "
        "updated_at = ? WHERE name = ?",
        (
          result.status,
          result.returncode,
          json.dumps(list(result.devices)),
          result.seconds,
          time.time(),
          result.name,
        ),
      )

  def reset(self, names: Iterable[str]) -> int:
    """Put jobs back in the queue.  Returns how many rows changed."""
    names = list(names)
    if not names:
      return 0
    with self._connection:
      cursor = self._connection.execute(
        f"UPDATE jobs SET status = ?, returncode = NULL, updated_at = ? "
        f"WHERE name IN ({','.join('?' * len(names))})",
        (JobStatus.PENDING, time.time(), *names),
      )
    return cursor.rowcount

  # -- reading -----------------------------------------------------------

  def _rows(self, where: str = "", parameters: Sequence = ()) -> list[Record]:
    query = "SELECT * FROM jobs" + (f" WHERE {where}" if where else "") + " ORDER BY name"
    return [
      Record(
        name=row["name"],
        status=row["status"],
        returncode=row["returncode"],
        devices=tuple(json.loads(row["devices"])) if row["devices"] else (),
        seconds=row["seconds"] or 0.0,
        attempts=row["attempts"],
        metadata=json.loads(row["metadata"]) if row["metadata"] else {},
      )
      for row in self._connection.execute(query, parameters)
    ]

  def all(self) -> list[Record]:
    return self._rows()

  def by_status(self, status: str) -> list[Record]:
    return self._rows("status = ?", (status,))

  def summary(self) -> dict[str, int]:
    return {
      row["status"]: row["n"]
      for row in self._connection.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status")
    }

  def pending(self, jobs: Sequence[Job], *, retry_failed: bool = False) -> list[Job]:
    """The jobs still to run, in the order they were given.

    Completed cells are skipped, which is what makes ``--resume`` cheap.  Failures are skipped
    too unless ``retry_failed`` is set: re-running them by default would put a sweep that fails
    on a bad config into an infinite loop, and a transient node failure is the *less* common
    reason for a red cell.

    A job left ``running`` is treated as pending.  It cannot actually be running -- this process
    just started -- so it is the signature of a sweep that was killed mid-flight.
    """
    finished = {
      record.name
      for record in self.all()
      if record.status == JobStatus.DONE or (record.status == JobStatus.FAILED and not retry_failed)
    }
    return [job for job in jobs if job.name not in finished]
