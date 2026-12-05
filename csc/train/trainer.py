"""The training loop.

One loop serves conditional and unconditional models alike: every model takes the same call
signature, and the pipeline attaches references only when the model's config asks for them.

Three properties the loop is built around:

* **One forward pass per batch** -- the metrics ride along with the gradient; see
  :mod:`csc.train.steps`.
* **No host sync inside the loop** -- metrics accumulate on device and are read once per logging
  interval, so the next step is dispatched while the previous one is still running.
* **Nothing between the iterator and the step** -- grain collates into the model's own ``Batch``
  and stages it on the accelerator, double-buffered, so the loop is `for batch in iterator` and no
  per-step conversion or host-to-device copy sits on the critical path.
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Any

import jax
from flax import nnx

from csc.configs.base import build_optimizer
from csc.configs.experiment import ExperimentConfig
from csc.data.manifest import DatasetManifest
from csc.data.pipeline import PipelineSpec, build_pipeline
from csc.data.registry import resolve_dataset
from csc.models.build import build_model, make_modulation_filter
from csc.train.checkpoint import CheckpointManager, CheckpointPolicy
from csc.train.logging import RunLogger
from csc.train.steps import (
  TrainState,
  make_fast_eval_step,
  make_fast_train_step,
)
from csc.train.workdir import RunDirectory
from csc.utils.timing import StepTimer

__all__ = ["TrainResult", "Trainer"]


@dataclasses.dataclass
class TrainResult:
  """What a finished run reports."""

  steps: int
  best_metric: str
  best_value: float | None
  best_step: int | None
  final_metrics: dict[str, float]
  parameters: int
  wall_time_s: float
  trainable_parameters: int | None = None

  def to_dict(self) -> dict[str, Any]:
    return dataclasses.asdict(self)


class Trainer:
  """Owns the model, the data and the loop for one experiment."""

  def __init__(
    self,
    config: ExperimentConfig,
    *,
    manifest: DatasetManifest,
    run: RunDirectory,
    stdout: bool = True,
  ) -> None:
    self.config = config
    self.manifest = manifest
    self.run = run

    conditioning = config.model.conditioning if config.model.requires_conditioning else None

    # Batches are staged on the accelerator by grain itself, double-buffered, so the loop
    # never waits on a host-to-device copy.
    self.device = jax.devices()[0]

    self.train_data = self._pipeline(config.data.dataset, conditioning, training=True)
    # Validation reuses the *training* statistics: computing its own would let the validation
    # distribution into the input mapping, which is a subtle form of leakage.
    self.val_data = (
      self._pipeline(
        config.data.val_dataset,
        conditioning,
        training=False,
        stats=self.train_data.stats,
      )
      if config.data.val_dataset
      else None
    )

    # The shards agree on an alphabet or the manifest would not have built, so the first is
    # representative.  A v1 shard records none, and passing ``None`` skips the check rather
    # than inventing one it cannot support.
    shard_alphabet = next(
      (s.alphabet for s in self.train_data.shards if s.alphabet is not None), None
    )
    config.validate_against_dataset(
      resolution=self.train_data.resolution,
      num_classes=self.train_data.num_classes,
      has_pilots=all(s.has_pilots for s in self.train_data.shards),
      alphabet=shard_alphabet,
    )

    self.total_steps = config.train.total_steps(self.train_data.steps_per_epoch)
    model = build_model(config.model, rngs=nnx.Rngs(config.train.seed))

    if config.train.pretrained_checkpoint:
      ckpt_path = Path(config.train.pretrained_checkpoint).resolve()
      if (ckpt_path / "state").exists():
        mgr = CheckpointManager(ckpt_path.parent)
        mgr.restore_named(model, tag=ckpt_path.name)
      else:
        mgr = CheckpointManager(ckpt_path)
        mgr.restore_named(model, tag="best")

    flat = list(nnx.to_flat_state(nnx.state(model, nnx.Param)))
    self.parameters = sum(x.size for _, x in flat)

    if config.train.freeze_backbone:
      wrt_filter = make_modulation_filter(config.model.conditioning.mechanism)
      self.trainable_parameters = sum(x.size for path, x in flat if wrt_filter(path, x))
    else:
      self.trainable_parameters = self.parameters
      wrt_filter = nnx.Param

    optimizer = nnx.Optimizer(
      model, build_optimizer(config.optim, self.total_steps), wrt=wrt_filter
    )
    self.state = TrainState(
      model, optimizer, head=config.model.head, conditioning=config.model.conditioning
    )

    self.checkpoints = CheckpointManager(
      run.checkpoints,
      policy=CheckpointPolicy(
        every_steps=config.train.checkpoint_every_steps,
        keep_last=config.train.keep_last_n_checkpoints,
        best_metric=config.train.best_metric,
        best_mode=config.train.best_metric_mode,
      ),
    )
    self.logger = RunLogger(
      curves=run.curves,
      train_jsonl=run.train_metrics,
      eval_jsonl=run.eval_metrics,
      attrs={
        "experiment": config.name,
        "config_hash": config.config_hash,
        "model": config.model.name,
        "conditioning": config.model.conditioning.mechanism,
        "parameters": self.parameters,
        "trainable_parameters": self.trainable_parameters,
        "freeze_backbone": config.train.freeze_backbone,
        "total_steps": self.total_steps,
      },
      stdout=stdout,
    )
    self._eval_runner: Any | None = None
    self._write_summary()

  def _pipeline(self, dataset: str, conditioning, *, training: bool, stats=None) -> PipelineSpec:
    shards = resolve_dataset(dataset, self.manifest)
    config = self.config.data if training else self.config.data.for_eval(dataset)
    return build_pipeline(
      config,
      manifest=self.manifest,
      shards=shards,
      conditioning=conditioning,
      seed=self.config.train.seed,
      batch_size=(
        self.config.train.batch_size if training else self.config.train.effective_eval_batch_size
      ),
      training=training,
      num_epochs=None if training else 1,
      stats=stats,
      device=self.device,
    )

  def _write_summary(self) -> None:
    lines = [
      f"experiment      {self.config.name}",
      f"model           {self.config.model.name}",
      f"head            {self.config.model.head.kind}",
      f"conditioning    {self.config.model.conditioning.mechanism}",
      f"parameters      {self.parameters:,}",
      f"trainable params {self.trainable_parameters:,}",
      f"freeze backbone  {self.config.train.freeze_backbone}",
      f"resolution      {self.train_data.resolution}",
      # Whether the run read shards or a pack, and at what geometry.  Otherwise a slow run and a
      # fast one are indistinguishable afterwards from anything in the run directory.
      f"input source    {self.train_data.source!r}",
      f"train samples   {self.train_data.num_samples:,}",
      f"steps/epoch     {self.train_data.steps_per_epoch:,}",
      f"total steps     {self.total_steps:,}",
      f"cn2 levels      {len(self.train_data.cn2_values)}",
    ]
    (self.run.artifacts / "model_summary.txt").write_text("\n".join(lines) + "\n")
    if self.train_data.stats is not None:
      import json

      (self.run.artifacts / "norm_stats.json").write_text(
        json.dumps(self.train_data.stats.to_dict(), indent=2) + "\n"
      )

  # -- evaluation --------------------------------------------------------

  def evaluate(self, step: int) -> dict[str, float]:
    """Run the validation split and return its metrics, namespaced ``val/``."""
    if self.val_data is None:
      return {}
    self.state.model.eval()
    self.state.metrics.reset()
    if self._eval_runner is None:
      self._eval_runner = make_fast_eval_step(
        self.state, self.config.model.head, self.config.model.conditioning
      )
    fast_eval, _, sync_eval, pull_eval = self._eval_runner
    eval_leaves = pull_eval()
    for batch in self.val_data:
      eval_leaves = fast_eval(eval_leaves, batch)
    sync_eval(eval_leaves)
    metrics = {f"val/{k}": float(v) for k, v in self.state.metrics.compute().items()}
    self.state.metrics.reset()
    self.state.model.train()
    self.logger.log("val", step, metrics)
    return metrics

  # -- the loop ----------------------------------------------------------

  def train(self, *, resume: bool = False) -> TrainResult:
    config = self.config
    head, conditioning = config.model.head, config.model.conditioning
    started = time.perf_counter()

    iterator = iter(self.train_data)
    start_step = 0
    if resume and self.checkpoints.latest_step() is not None:
      extra = self.checkpoints.restore(self.state)
      start_step = int(extra["step"])
      if extra.get("iterator") is not None:
        iterator.set_state(extra["iterator"])
      print(f"resumed from step {start_step}", flush=True)

    self.state.model.train()
    fast_train, train_leaves, sync_train, pull_train = make_fast_train_step(
      self.state, head, conditioning
    )
    timer = StepTimer()
    best_value = self.checkpoints.best_value
    since_improvement = 0
    final_metrics: dict[str, float] = {}

    for step in range(start_step + 1, self.total_steps + 1):
      with timer.data():
        # Grain has already collated this into a `Batch` and staged it on device.
        batch = next(iterator)
      with timer.compute():
        train_leaves = fast_train(train_leaves, batch)
      timer.end_step(batch.batch_size)

      needs_log = step % config.train.log_every_steps == 0
      needs_eval = step % config.train.eval_every_steps == 0 or step == self.total_steps
      needs_ckpt = step % config.train.checkpoint_every_steps == 0

      if needs_log or needs_eval or needs_ckpt:
        sync_train(train_leaves)

      if needs_log:
        # The one host sync per logging interval, not per step.
        metrics = {f"train/{k}": float(v) for k, v in self.state.metrics.compute().items()}
        self.state.metrics.reset()
        train_leaves = pull_train()
        summary = timer.summarise_and_reset()
        self.logger.log(
          "train",
          step,
          metrics,
          examples_per_s=summary.examples_per_s,
          step_ms=summary.step_ms,
          data_wait_ms=summary.data_wait_ms,
        )
        if summary.data_wait_fraction > config.train.data_wait_warn_fraction:
          print(
            f"  input pipeline is {summary.data_wait_fraction:.0%} of wall time "
            f"({summary.data_wait_ms:.1f}ms of {summary.step_ms:.1f}ms per step). "
            f"Raise data.workers, pack a memmap, or lower array_resolution.",
            flush=True,
          )
        final_metrics = metrics

      if needs_eval:
        val = self.evaluate(step)
        train_leaves = pull_train()
        final_metrics = {**final_metrics, **val}
        if val:
          improved = self.checkpoints.maybe_save_best(
            step, self.state, val, iterator_state=iterator.get_state()
          )
          since_improvement = 0 if improved else since_improvement + 1
          best_value = self.checkpoints.best_value
          if (
            config.train.early_stopping_patience is not None
            and since_improvement >= config.train.early_stopping_patience
          ):
            print(
              f"early stopping at step {step}: no improvement in {since_improvement} evaluations",
              flush=True,
            )
            break

      if needs_ckpt:
        self.checkpoints.save(
          step,
          self.state,
          iterator_state=iterator.get_state(),
          metrics=final_metrics,
        )

    sync_train(train_leaves)
    reached = int(self.state.step[...])
    self.checkpoints.save_final(reached, self.state, final_metrics)
    result = TrainResult(
      steps=reached,
      best_metric=config.train.best_metric,
      best_value=best_value,
      best_step=self.checkpoints.best_step,
      final_metrics=final_metrics,
      parameters=self.parameters,
      trainable_parameters=self.trainable_parameters,
      wall_time_s=round(time.perf_counter() - started, 2),
    )
    self.logger.close()
    self.checkpoints.close()
    import os

    if os.environ.get("CSC_CLEAN_STEP_CKPTS") == "1":
      import shutil

      shutil.rmtree(self.checkpoints.directory / "steps", ignore_errors=True)
    return result
