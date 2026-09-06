"""Step timing, split into compute and data wait.

The distinction matters: a slow epoch caused by the model needs a different fix from a slow epoch
caused by the input pipeline, and the previous codebase could not tell them apart because loading
was synchronous with the step (``num_workers=0``).  :class:`StepTimer` separates the two and the
trainer warns when the data wait exceeds a threshold, naming the likely remedy.

Deliberately free of JAX: the caller is responsible for whatever synchronisation makes a
measurement meaningful.  Timing an asynchronous dispatch measures nothing, so the trainer blocks
on a metric read once per logging interval and attributes the elapsed time to that whole window.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Iterator
from contextlib import contextmanager

__all__ = ["StepTimer", "Stopwatch", "TimingSummary"]


@dataclasses.dataclass(frozen=True)
class TimingSummary:
  """Aggregated timings over one logging window.

  Attributes:
    steps: how many steps the window covered.
    step_ms: mean wall time per step, milliseconds.
    data_wait_ms: mean time per step spent waiting on the input pipeline.
    compute_ms: mean time per step spent in the step function.
    examples_per_s: throughput over the window.
    data_wait_fraction: share of wall time spent waiting for data, in ``[0, 1]``.
  """

  steps: int
  step_ms: float
  data_wait_ms: float
  compute_ms: float
  examples_per_s: float
  data_wait_fraction: float

  def to_dict(self) -> dict[str, float | int]:
    """Flatten for logging.

    Returns:
      The fields as a plain dict, ready for a metrics line.
    """
    return dataclasses.asdict(self)


class Stopwatch:
  """A minimal accumulating timer.

  Attributes:
    total: seconds accumulated since the last reset.
    calls: how many intervals have been timed.
  """

  __slots__ = ("_count", "_start", "_total")

  def __init__(self) -> None:
    """Start at zero."""
    self._total = 0.0
    self._start: float | None = None
    self._count = 0

  @contextmanager
  def __call__(self) -> Iterator[None]:
    """Time a block.

    Returns:
      A context manager that adds the block's duration to the total.
    """
    self._start = time.perf_counter()
    try:
      yield
    finally:
      assert self._start is not None
      self._total += time.perf_counter() - self._start
      self._count += 1
      self._start = None

  @property
  def total_s(self) -> float:
    """Seconds accumulated since the last reset."""
    return self._total

  @property
  def count(self) -> int:
    """How many intervals have been timed."""
    return self._count

  def reset(self) -> None:
    """Clear the accumulated total and call count."""
    self._total = 0.0
    self._count = 0
    self._start = None


class StepTimer:
  """Accumulates per-step wall time, separating data wait from compute.

  Usage mirrors the shape of a training loop::

      timer = StepTimer()
      for step in ...:
          with timer.data():
              batch = next(iterator)
          with timer.compute():
              state = train_step(state, batch)
          timer.end_step(batch_size)
      summary = timer.summarise_and_reset()
  """

  def __init__(self) -> None:
    """Start an empty window."""
    self._data = Stopwatch()
    self._compute = Stopwatch()
    self._steps = 0
    self._examples = 0
    self._window_start = time.perf_counter()

  def data(self):
    """Time spent waiting for the next batch."""
    return self._data()

  def compute(self):
    """Time spent in the (dispatched) training step."""
    return self._compute()

  def end_step(self, batch_size: int) -> None:
    """Close a step and count the examples it covered.

    Args:
      batch_size: examples in the step just finished, for the throughput figure.
    """
    self._steps += 1
    self._examples += batch_size

  def summarise_and_reset(self) -> TimingSummary:
    """Summarise the window since the last call, then start a new window.

    Returns:
      Means over the window; zero steps yields zeroed per-step figures rather than a
      division error.
    """
    elapsed = max(time.perf_counter() - self._window_start, 1e-9)
    steps = max(self._steps, 1)
    data_s = self._data.total_s
    summary = TimingSummary(
      steps=self._steps,
      step_ms=1000.0 * elapsed / steps,
      data_wait_ms=1000.0 * data_s / steps,
      compute_ms=1000.0 * self._compute.total_s / steps,
      examples_per_s=self._examples / elapsed,
      data_wait_fraction=data_s / elapsed,
    )
    self._data.reset()
    self._compute.reset()
    self._steps = 0
    self._examples = 0
    self._window_start = time.perf_counter()
    return summary
