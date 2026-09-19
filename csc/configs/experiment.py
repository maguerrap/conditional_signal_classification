"""The top-level experiment config, and the cross-field checks that run at load time.

``ExperimentConfig`` is where the independently-valid pieces are checked *against each other*.
That is the whole point of it: a conditional model paired with an unconditional loader, a network
whose downsampling factor exceeds the input resolution, a metric name nothing will ever emit --
each of those is a ``ValueError`` at import time, before a GPU is touched, rather than a failure
discovered after the job has been queued, scheduled and run.

Checks that need the dataset manifest (class counts, whether shards carry pilot beams, the stored
resolution) cannot happen here, because the manifest is not loaded yet.  Those live in
:meth:`ExperimentConfig.validate_against_dataset`, which the trainer calls once the pipeline is
built.  Splitting them this way keeps config loading free of I/O, which is what lets a sweep
parent expand hundreds of configs cheaply.
"""

from __future__ import annotations

import dataclasses

from csc.configs.base import OptimConfig, TrainConfig
from csc.configs.data import DataConfig
from csc.configs.model import ModelConfig
from csc.configs.serialize import config_hash

__all__ = ["EvalConfig", "ExperimentConfig"]


@dataclasses.dataclass(frozen=True, kw_only=True)
class EvalConfig:
  """The evaluation protocol applied to a trained checkpoint.

  Fixing this once, in a shared config, is what makes numbers comparable across runs: every
  model is scored on the same datasets, with the same reference pool and the same seed.
  """

  #: Registry names of the datasets to score, typically one per turbulence level.
  datasets: tuple[str, ...] = ()

  #: Which checkpoint to evaluate.
  checkpoint: str = "best"

  #: Persist per-sample logits.  Costs disk, but it means a new metric or a McNemar test between
  #: two runs is arithmetic on stored arrays rather than another pass over the test set.
  save_predictions: bool = True

  #: Bootstrap resamples for confidence intervals.  0 disables them.
  bootstrap: int = 1000
  bootstrap_seed: int = 0

  #: Values of K to sweep for conditional models.  Empty means "just k_max".
  k_sweep: tuple[int, ...] = ()
  #: Conditioning scopes to compare.  Empty means "just the trained scope".
  scope_sweep: tuple[str, ...] = ()

  #: Realizations reserved as the conditioning reference pool and never used as targets.
  #: Fixed and seeded, so two evaluations of one checkpoint agree exactly.
  reference_pool_size: int = 5
  seed: int = 0

  #: Fit a temperature on the validation split and report metrics before and after.
  temperature_scaling: bool = True

  #: Run evaluation automatically when training finishes.
  run_after_training: bool = True

  def __post_init__(self) -> None:
    if self.bootstrap < 0:
      raise ValueError(f"bootstrap must be >= 0, got {self.bootstrap}")
    if self.reference_pool_size < 1:
      raise ValueError(f"reference_pool_size must be >= 1, got {self.reference_pool_size}")
    if any(k < 1 for k in self.k_sweep):
      raise ValueError(f"k_sweep values must be >= 1, got {self.k_sweep}")
    if len(set(self.k_sweep)) != len(self.k_sweep):
      raise ValueError(f"k_sweep has duplicate values: {self.k_sweep}")
    if len(set(self.datasets)) != len(self.datasets):
      raise ValueError("eval datasets must be unique")


@dataclasses.dataclass(frozen=True, kw_only=True)
class ExperimentConfig:
  """One complete experiment: what to train, on what, how, and how to score it."""

  name: str
  model: ModelConfig
  data: DataConfig
  train: TrainConfig = dataclasses.field(default_factory=TrainConfig)
  optim: OptimConfig = dataclasses.field(default_factory=OptimConfig)
  eval: EvalConfig = dataclasses.field(default_factory=EvalConfig)

  tags: tuple[str, ...] = ()
  notes: str = ""
  workdir_root: str = "runs"

  def __post_init__(self) -> None:
    if not self.name or self.name.strip() != self.name:
      raise ValueError(f"name must be non-empty and unpadded, got {self.name!r}")
    if any(ch in self.name for ch in "\\ \t"):
      raise ValueError(f"name must be filesystem-safe (no spaces or backslashes): {self.name!r}")

    self._check_conditioning()
    self._check_resolution()
    self._check_metrics()

  # -- cross-field checks ------------------------------------------------

  def _check_conditioning(self) -> None:
    conditioning = self.model.conditioning

    # A shared reference pool means every example in the batch draws from the *same* pool, so
    # the encoder can run once and gather.  Under same_realization each example's references
    # are its own pilots, so there is no shared pool and the optimisation is not merely
    # useless but wrong: it would hand every example someone else's channel.
    if conditioning.share_pool_within_batch and conditioning.scope == "same_realization":
      raise ValueError(
        "conditioning.share_pool_within_batch is incompatible with "
        "scope='same_realization': each example's references are its own pilot beams, so "
        "there is no pool shared across the batch"
      )

    # `shuffled` permutes references within the batch to measure whether the model uses them
    # at all.  It is a diagnostic applied at evaluation, never a training objective.
    if conditioning.scope == "shuffled":
      raise ValueError(
        "conditioning.scope='shuffled' is an evaluation-time null test, not a training "
        "setting; put it in eval.scope_sweep instead"
      )

    if conditioning.reference_resolution is not None and not conditioning.needs_reference_images:
      raise ValueError(
        "conditioning.reference_resolution is set but this model reads no reference images; "
        "it would have nothing to reduce"
      )

    if not conditioning.enabled and conditioning.k_max != 1:
      # Harmless, but it means someone edited k_max expecting it to do something.
      raise ValueError(
        f"model has no conditioning mechanism but k_max={conditioning.k_max}; "
        "set conditioning.mechanism, or leave k_max at 1"
      )

    if self.eval.k_sweep and not conditioning.enabled:
      raise ValueError("eval.k_sweep is set but the model is unconditional")
    for k in self.eval.k_sweep:
      if k > conditioning.k_max:
        raise ValueError(
          f"eval.k_sweep contains K={k} but the model was trained with "
          f"k_max={conditioning.k_max}; the extra references have no encoder slots"
        )
    if self.eval.k_sweep and conditioning.k_train == "fixed":
      raise ValueError(
        "eval.k_sweep requires k_train='uniform'; a model trained at a fixed K has never "
        "seen the other values and the sweep would measure distribution shift"
      )

  def _check_resolution(self) -> None:
    """Reject an architecture that degenerates at the configured resolution.

    Only possible when ``array_resolution`` is pinned in the config.  When it is ``None`` the
    resolution comes from the manifest and the check happens in
    :meth:`validate_against_dataset`.
    """
    if self.data.array_resolution is not None:
      resolution = self.data.array_resolution
      self.model.validate_for_input(resolution, resolution)

  def _check_metrics(self) -> None:
    prefix = self.train.best_metric.split("/", 1)[0]
    if prefix not in {"train", "val"}:
      raise ValueError(
        f"train.best_metric must be namespaced 'train/...' or 'val/...', "
        f"got {self.train.best_metric!r}"
      )
    if prefix == "val" and self.data.val_dataset is None:
      raise ValueError(
        f"train.best_metric is {self.train.best_metric!r} but data.val_dataset is None; "
        "model selection would have nothing to select on"
      )
    if self.train.early_stopping_patience is not None and self.data.val_dataset is None:
      raise ValueError("early stopping requires data.val_dataset")

  # -- deferred checks ---------------------------------------------------

  def validate_against_dataset(
    self,
    *,
    resolution: int,
    num_classes: int,
    has_pilots: bool,
    alphabet=None,
  ) -> None:
    """Check the config against the dataset the pipeline actually resolved.

    Called by the trainer once the manifest is loaded.  Kept out of ``__post_init__`` so that
    loading a config performs no I/O.
    """
    self.model.validate_for_input(resolution, resolution)

    # The reference reduction is an area average, so it has to divide what the loader delivers.
    reference = self.model.conditioning.reference_resolution
    if reference is not None and resolution % reference:
      raise ValueError(
        f"conditioning.reference_resolution={reference} does not divide the {resolution}px "
        f"the loader delivers; the reduction is an area average. Use a divisor of {resolution}."
      )

    if num_classes != self.model.num_classes:
      raise ValueError(
        f"dataset {self.data.dataset!r} has {num_classes} classes but "
        f"{type(self.model).__name__} is configured for {self.model.num_classes}"
      )
    if alphabet is not None and not self.model.alphabet.matches(alphabet):
      raise ValueError(
        f"dataset {self.data.dataset!r} was generated with {alphabet.describe()} but the "
        f"model declares {self.model.alphabet.describe()}. A matching class count is not "
        "enough: the labels index different transmitted fields, so training would "
        "converge happily on a mapping that means nothing."
      )
    if self.model.conditioning.needs_pilots and not has_pilots and self.data.memmap_dir is None:
      raise ValueError(
        f"conditioning.scope='same_realization' needs reference beams propagated through "
        f"each symbol's own medium, but dataset {self.data.dataset!r} carries no pilots. "
        "Regenerate it with pilots, or use scope='same_cn2'."
      )

  # -- derived -----------------------------------------------------------

  @property
  def config_hash(self) -> str:
    """Content-addressed identity, stable across field reordering."""
    return config_hash(self)

  @property
  def uses_nonphysical_augmentation(self) -> bool:
    """Recorded in the run metadata so such results are never silently compared."""
    return self.data.augment.uses_nonphysical_augmentation

  def summary(self) -> dict[str, str | int | float | bool]:
    """A flat, loggable digest -- the line a sweep prints per job."""
    conditioning = self.model.conditioning
    return {
      "name": self.name,
      "hash": self.config_hash,
      "model": self.model.name,
      "head": self.model.head.kind,
      "conditioning": conditioning.mechanism,
      # Scope and K describe where reference measurements come from, so they are meaningless
      # for mechanisms that take none -- `oracle_cn2` reads the true Cn2 scalar directly.
      "scope": conditioning.scope if conditioning.needs_reference_images else "-",
      "k_max": conditioning.k_max if conditioning.needs_reference_images else 0,
      "dataset": self.data.dataset,
      "resolution": self.data.array_resolution or 0,
      "batch_size": self.train.batch_size,
      "lr": self.optim.lr,
      "seed": self.train.seed,
      "nonphysical_augmentation": self.uses_nonphysical_augmentation,
    }
