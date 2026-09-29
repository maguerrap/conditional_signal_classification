"""Optimiser, schedule and training configuration.

Every config in this package is a **frozen dataclass**: hashable, comparable, trivially
serialisable, and checked by the type checker at the point of construction rather than at the point
of use.  A misspelled field is a ``TypeError`` when the config file is imported, not a
``KeyError`` forty minutes into a run.

Configs are also *builders*: :meth:`ScheduleConfig.build` and :func:`build_optimizer` turn a
description into the optax object it describes.  Those methods import optax **lazily**, so that
importing ``csc.configs`` stays free of JAX.  This matters twice over: the sweep parent process
loads every config in a sweep and must not initialise an accelerator backend before forking, and
the offline analysis tooling reads run configs on machines with no JAX installed at all.
"""

from __future__ import annotations

import abc
import dataclasses
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
  import optax

__all__ = [
  "ConstantSchedule",
  "CosineSchedule",
  "ExponentialSchedule",
  "OptimConfig",
  "ScheduleConfig",
  "TrainConfig",
  "WarmupConstantSchedule",
  "build_optimizer",
  "build_schedule",
]


# --------------------------------------------------------------------------- schedules


@dataclasses.dataclass(frozen=True, kw_only=True)
class ScheduleConfig(abc.ABC):
  """Base class for learning-rate schedules.

  ``total_steps`` is not a field: it is only known once the dataset length and epoch count are
  resolved, so it is passed to :meth:`build` instead.  Storing a stale copy of it in the config
  is a classic source of "why did the LR decay to zero halfway through?".
  """

  #: Peak learning rate.  All schedules are expressed relative to this.
  peak: float = 1e-3
  #: Linear warmup from ``peak * warmup_init_frac`` over this many steps.
  warmup_steps: int = 0
  warmup_init_frac: float = 0.0

  def __post_init__(self) -> None:
    if self.peak <= 0:
      raise ValueError(f"schedule peak must be positive, got {self.peak}")
    if self.warmup_steps < 0:
      raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
    if not 0.0 <= self.warmup_init_frac < 1.0:
      raise ValueError(f"warmup_init_frac must be in [0, 1), got {self.warmup_init_frac}")

  @abc.abstractmethod
  def _main(self, total_steps: int) -> optax.Schedule:
    """The post-warmup schedule, over ``total_steps`` steps."""

  def build(self, total_steps: int) -> optax.Schedule:
    """Materialise the optax schedule.

    Args:
        total_steps: the total number of optimizer steps in the run, warmup included.
    """
    import optax

    if total_steps <= 0:
      raise ValueError(f"total_steps must be positive, got {total_steps}")
    if self.warmup_steps >= total_steps:
      raise ValueError(
        f"warmup_steps ({self.warmup_steps}) must be < total_steps ({total_steps}); "
        "the schedule would never leave warmup"
      )
    main = self._main(total_steps - self.warmup_steps)
    if self.warmup_steps == 0:
      return main
    warmup = optax.linear_schedule(
      init_value=self.peak * self.warmup_init_frac,
      end_value=self.peak,
      transition_steps=self.warmup_steps,
    )
    return optax.join_schedules([warmup, main], boundaries=[self.warmup_steps])


@dataclasses.dataclass(frozen=True, kw_only=True)
class ConstantSchedule(ScheduleConfig):
  """Hold the peak learning rate.  Useful as a control and for short debugging runs."""

  def _main(self, total_steps: int) -> optax.Schedule:
    import optax

    return optax.constant_schedule(self.peak)


@dataclasses.dataclass(frozen=True, kw_only=True)
class CosineSchedule(ScheduleConfig):
  """Cosine decay to ``peak * end_frac``.  The default schedule."""

  end_frac: float = 0.0

  def __post_init__(self) -> None:
    super().__post_init__()
    if not 0.0 <= self.end_frac < 1.0:
      raise ValueError(f"end_frac must be in [0, 1), got {self.end_frac}")

  def _main(self, total_steps: int) -> optax.Schedule:
    import optax

    return optax.cosine_decay_schedule(
      init_value=self.peak, decay_steps=total_steps, alpha=self.end_frac
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class ExponentialSchedule(ScheduleConfig):
  """Staircase exponential decay."""

  decay_rate: float = 0.5
  decay_every_steps: int = 1000

  def __post_init__(self) -> None:
    super().__post_init__()
    if not 0.0 < self.decay_rate <= 1.0:
      raise ValueError(f"decay_rate must be in (0, 1], got {self.decay_rate}")
    if self.decay_every_steps <= 0:
      raise ValueError("decay_every_steps must be positive")

  def _main(self, total_steps: int) -> optax.Schedule:
    import optax

    return optax.exponential_decay(
      init_value=self.peak,
      transition_steps=self.decay_every_steps,
      decay_rate=self.decay_rate,
      staircase=True,
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class WarmupConstantSchedule(ScheduleConfig):
  """Warm up, then hold.  Convenient when comparing runs of different lengths."""

  def _main(self, total_steps: int) -> optax.Schedule:
    import optax

    return optax.constant_schedule(self.peak)


def build_schedule(config: ScheduleConfig, total_steps: int) -> optax.Schedule:
  """Free-function form of :meth:`ScheduleConfig.build`."""
  return config.build(total_steps)


# --------------------------------------------------------------------------- optimiser


@dataclasses.dataclass(frozen=True, kw_only=True)
class OptimConfig:
  """Optimiser, gradient processing and parameter averaging."""

  name: Literal["adamw", "adam", "sgd", "lion"] = "adamw"
  weight_decay: float = 1e-4
  b1: float = 0.9
  b2: float = 0.999
  eps: float = 1e-8
  momentum: float = 0.9  # sgd only
  nesterov: bool = True  # sgd only

  #: Global-norm gradient clipping.  ``None`` disables it.
  grad_clip_norm: float | None = 1.0

  schedule: ScheduleConfig = dataclasses.field(default_factory=CosineSchedule)

  #: Accumulate this many micro-batches per optimizer step, for large effective batches.
  accumulate_steps: int = 1

  #: Exponential moving average of parameters.  ``None`` disables it.
  ema_decay: float | None = None

  #: Exclude 1-D parameters (norm scales, biases) from weight decay.  Applying decay to them is
  #: a common silent mistake: it pulls normalisation scales toward zero, which is not
  #: regularisation, it is damage.
  decay_excludes_1d: bool = True

  def __post_init__(self) -> None:
    if self.weight_decay < 0:
      raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
    if self.grad_clip_norm is not None and self.grad_clip_norm <= 0:
      raise ValueError(f"grad_clip_norm must be positive or None, got {self.grad_clip_norm}")
    if self.accumulate_steps < 1:
      raise ValueError(f"accumulate_steps must be >= 1, got {self.accumulate_steps}")
    if self.ema_decay is not None and not 0.0 < self.ema_decay < 1.0:
      raise ValueError(f"ema_decay must be in (0, 1) or None, got {self.ema_decay}")
    for field_name in ("b1", "b2"):
      value = getattr(self, field_name)
      if not 0.0 <= value < 1.0:
        raise ValueError(f"{field_name} must be in [0, 1), got {value}")

  @property
  def lr(self) -> float:
    """The peak learning rate.  Shorthand for ``config.schedule.peak``."""
    return self.schedule.peak


def _decay_mask(params: Any) -> Any:
  """``True`` for parameters that should receive weight decay.

  Excludes every 1-D array, which in practice means normalisation scales and biases.
  """
  import jax

  return jax.tree.map(lambda p: p.ndim > 1, params)


def build_optimizer(config: OptimConfig, total_steps: int) -> optax.GradientTransformation:
  """Assemble the full optax transformation chain described by ``config``.

  Order matters and is the conventional one: clip, then the optimiser, then averaging.  Clipping
  after the optimiser would clip an already-preconditioned update, which is a different (and
  much less useful) operation.
  """
  import optax

  schedule = config.schedule.build(total_steps)
  chain: list[optax.GradientTransformation] = []

  if config.grad_clip_norm is not None:
    chain.append(optax.clip_by_global_norm(config.grad_clip_norm))

  mask = _decay_mask if config.decay_excludes_1d else None
  if config.name == "adamw":
    chain.append(
      optax.adamw(
        schedule,
        b1=config.b1,
        b2=config.b2,
        eps=config.eps,
        weight_decay=config.weight_decay,
        mask=mask,
      )
    )
  elif config.name == "adam":
    chain.append(optax.adam(schedule, b1=config.b1, b2=config.b2, eps=config.eps))
  elif config.name == "sgd":
    chain.append(optax.sgd(schedule, momentum=config.momentum, nesterov=config.nesterov))
    if config.weight_decay:
      chain.append(optax.add_decayed_weights(config.weight_decay, mask=mask))
  elif config.name == "lion":
    chain.append(
      optax.lion(schedule, b1=config.b1, b2=config.b2, weight_decay=config.weight_decay, mask=mask)
    )
  else:  # pragma: no cover - Literal makes this unreachable through the type checker
    raise ValueError(f"unknown optimizer {config.name!r}")

  if config.ema_decay is not None:
    chain.append(optax.ema(config.ema_decay))

  tx = optax.chain(*chain)
  if config.accumulate_steps > 1:
    tx = optax.MultiSteps(tx, every_k_schedule=config.accumulate_steps)  # type: ignore[assignment]
  return tx


# --------------------------------------------------------------------------- training


@dataclasses.dataclass(frozen=True, kw_only=True)
class TrainConfig:
  """Length, cadence, precision and model selection for a training run."""

  #: Exactly one of these two must be set.  Steps are unambiguous across dataset sizes; epochs
  #: are what people think in.  Requiring exactly one avoids the silent disagreement between them.
  num_epochs: int | None = 100
  num_steps: int | None = None

  #: Global batch size, split across devices when a run uses more than one.
  batch_size: int = 256
  eval_batch_size: int | None = None  # defaults to batch_size

  log_every_steps: int = 50
  eval_every_steps: int = 500
  checkpoint_every_steps: int = 1000
  keep_last_n_checkpoints: int = 3

  best_metric: str = "val/accuracy"
  best_metric_mode: Literal["max", "min"] = "max"
  #: Stop after this many evaluations without improvement.  ``None`` disables early stopping.
  early_stopping_patience: int | None = None

  seed: int = 0

  #: bfloat16 compute with float32 parameters is the A100 default: no loss scaling needed, and
  #: the master weights stay in full precision.
  compute_dtype: Literal["float32", "bfloat16"] = "float32"
  param_dtype: Literal["float32"] = "float32"

  #: Optional directory containing a pre-trained checkpoint to initialize weights from.
  pretrained_checkpoint: str | None = None

  #: If True, freeze all backbone parameters and train only the modulation generator
  #: and conditioning reference encoder.
  freeze_backbone: bool = False

  #: Warn when the input pipeline occupies more than this fraction of wall time.
  data_wait_warn_fraction: float = 0.05

  def __post_init__(self) -> None:
    if (self.num_epochs is None) == (self.num_steps is None):
      raise ValueError(
        "set exactly one of train.num_epochs / train.num_steps "
        f"(got num_epochs={self.num_epochs}, num_steps={self.num_steps})"
      )
    if self.num_epochs is not None and self.num_epochs < 1:
      raise ValueError(f"num_epochs must be >= 1, got {self.num_epochs}")
    if self.num_steps is not None and self.num_steps < 1:
      raise ValueError(f"num_steps must be >= 1, got {self.num_steps}")
    if self.batch_size < 1:
      raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
    for name in ("log_every_steps", "eval_every_steps", "checkpoint_every_steps"):
      if getattr(self, name) < 1:
        raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
    if self.keep_last_n_checkpoints < 1:
      raise ValueError("keep_last_n_checkpoints must be >= 1")
    if self.early_stopping_patience is not None and self.early_stopping_patience < 1:
      raise ValueError("early_stopping_patience must be >= 1 or None")
    if not 0.0 < self.data_wait_warn_fraction <= 1.0:
      raise ValueError("data_wait_warn_fraction must be in (0, 1]")

  @property
  def effective_eval_batch_size(self) -> int:
    return self.eval_batch_size or self.batch_size

  def total_steps(self, steps_per_epoch: int) -> int:
    """Resolve the run length to a step count.

    Args:
        steps_per_epoch: batches per epoch, from the training pipeline.
    """
    if self.num_steps is not None:
      return self.num_steps
    if steps_per_epoch < 1:
      raise ValueError(
        f"steps_per_epoch must be >= 1, got {steps_per_epoch}; the training dataset is "
        "probably smaller than one batch"
      )
    assert self.num_epochs is not None  # guaranteed by __post_init__
    return self.num_epochs * steps_per_epoch

  def is_better(self, candidate: float, incumbent: float) -> bool:
    """Whether ``candidate`` improves on ``incumbent`` under ``best_metric_mode``."""
    return candidate > incumbent if self.best_metric_mode == "max" else candidate < incumbent
