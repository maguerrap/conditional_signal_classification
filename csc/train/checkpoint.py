"""Checkpointing with Orbax, including the data iterator.

Checkpoints are written on a step interval, so a crash costs at most that interval rather than the
whole run, and a preempted job can be resumed rather than restarted.

What is saved is deliberately more than the parameters:

* **model parameters and optimizer state**, so momentum and the Adam moments continue rather than
  restarting cold,
* **the step counter**, so the learning-rate schedule resumes at the right point instead of
  replaying its warmup,
* **the data iterator's position**, so the sample stream continues.

All three are needed for "train 200 steps" and "train 100, checkpoint, resume, train 100" to give
the same model.  Dropping any one of them gives a resume that looks like it worked and quietly
trains a different model.

Two kinds of checkpoint are written, because they serve different readers:

* **step checkpoints** under ``steps/`` hold the *whole* training state and are what ``--resume``
  reads.  A rolling window keeps the last few.
* **named checkpoints** -- ``best/`` and ``final/`` -- hold the *model only*.  They are what
  ``csc-eval`` and any downstream export read, and neither has an optimizer to restore into.
  Keeping them model-shaped means evaluation never has to reconstruct a training state it does not
  want, and it keeps them outside the rolling window so "best" cannot be deleted by age.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import orbax.checkpoint as ocp
from flax import nnx

__all__ = ["CheckpointManager", "CheckpointPolicy"]


@dataclasses.dataclass(frozen=True)
class CheckpointPolicy:
  """How many checkpoints to keep, and which one counts as best."""

  every_steps: int = 1000
  keep_last: int = 3
  best_metric: str = "val/accuracy"
  best_mode: str = "max"

  def is_better(self, candidate: float, incumbent: float | None) -> bool:
    if incumbent is None:
      return True
    return candidate > incumbent if self.best_mode == "max" else candidate < incumbent


class CheckpointManager:
  """Saves and restores training state under a retention policy.

  Uses Orbax's own step-based retention for the rolling window, and keeps ``best`` and ``final``
  as separate copies -- a "best" checkpoint that the rolling window can delete is not a best
  checkpoint.
  """

  def __init__(
    self,
    directory: str | Path,
    *,
    policy: CheckpointPolicy | None = None,
  ) -> None:
    self.directory = Path(directory).absolute()
    self.directory.mkdir(parents=True, exist_ok=True)
    self.policy = policy or CheckpointPolicy()
    self._best_value: float | None = None
    self._best_step: int | None = None

    self._manager = ocp.CheckpointManager(
      self.directory / "steps",
      options=ocp.CheckpointManagerOptions(
        max_to_keep=self.policy.keep_last,
        create=True,
        enable_async_checkpointing=False,
      ),
    )
    self._load_best_record()

  # -- best-metric bookkeeping ------------------------------------------

  @property
  def _best_record(self) -> Path:
    return self.directory / "best" / "metric.json"

  def _load_best_record(self) -> None:
    if self._best_record.is_file():
      payload = json.loads(self._best_record.read_text())
      self._best_value = payload.get("value")
      self._best_step = payload.get("step")

  @property
  def best_value(self) -> float | None:
    return self._best_value

  @property
  def best_step(self) -> int | None:
    return self._best_step

  # -- save / restore ----------------------------------------------------

  def _state_of(self, state: nnx.Module) -> Any:
    """The part of the training state Orbax stores: everything but the graph structure."""
    return nnx.state(state)

  @staticmethod
  def _model_of(state: nnx.Module) -> Any:
    """The model subtree alone, which is all a named checkpoint keeps."""
    model = getattr(state, "model", state)
    return nnx.state(model)

  def save(
    self,
    step: int,
    state: nnx.Module,
    *,
    iterator_state: dict | None = None,
    metrics: dict[str, float] | None = None,
    tag: str | None = None,
  ) -> None:
    """Write a checkpoint at ``step``, optionally also as a named copy."""
    payload = ocp.args.Composite(
      state=ocp.args.StandardSave(self._state_of(state)),
      extra=ocp.args.JsonSave(
        {
          "step": int(step),
          "iterator": iterator_state,
          "metrics": {k: float(v) for k, v in (metrics or {}).items()},
        }
      ),
    )
    self._manager.save(step, args=payload)
    self._manager.wait_until_finished()

    if tag is not None:
      self._save_named(tag, step, state, iterator_state, metrics)

  def _save_named(
    self,
    tag: str,
    step: int,
    state: nnx.Module,
    iterator_state: dict | None,
    metrics: dict[str, float] | None,
  ) -> None:
    target = self.directory / tag
    checkpointer = ocp.StandardCheckpointer()
    if target.exists():
      import shutil

      shutil.rmtree(target)
    checkpointer.save(target / "state", self._model_of(state))
    checkpointer.wait_until_finished()
    (target / "metric.json").write_text(
      json.dumps(
        {
          "step": int(step),
          "value": None if metrics is None else metrics.get(self.policy.best_metric),
          "metrics": {k: float(v) for k, v in (metrics or {}).items()},
          "iterator": iterator_state,
        },
        indent=2,
      )
      + "\n"
    )

  def maybe_save_best(
    self,
    step: int,
    state: nnx.Module,
    metrics: dict[str, float],
    *,
    iterator_state: dict | None = None,
  ) -> bool:
    """Save as ``best/`` if this evaluation improves on the incumbent."""
    value = metrics.get(self.policy.best_metric)
    if value is None or not self.policy.is_better(float(value), self._best_value):
      return False
    self._best_value = float(value)
    self._best_step = int(step)
    self._save_named("best", step, state, iterator_state, metrics)
    return True

  def save_final(
    self, step: int, state: nnx.Module, metrics: dict[str, float] | None = None
  ) -> None:
    """The last step, always kept regardless of the rolling window."""
    self._save_named("final", step, state, None, metrics)

  def latest_step(self) -> int | None:
    return self._manager.latest_step()

  def restore(self, state: nnx.Module, step: int | None = None) -> dict:
    """Restore into ``state`` in place, returning the saved extras.

    Restoring in place rather than returning a new object is what keeps the optimizer attached
    to the same model: an optimizer holding a reference to a *replaced* model would update
    parameters nothing reads.
    """
    step = self._manager.latest_step() if step is None else step
    if step is None:
      raise FileNotFoundError(f"no checkpoint found under {self.directory}")

    abstract = nnx.state(state)
    restored = self._manager.restore(
      step,
      args=ocp.args.Composite(
        state=ocp.args.StandardRestore(abstract),
        extra=ocp.args.JsonRestore(),
      ),
    )
    nnx.update(state, restored["state"])
    return dict(restored["extra"])

  def restore_named(self, model: nnx.Module, tag: str = "best") -> dict:
    """Restore a named checkpoint into a bare model.

    Takes a model rather than a training state: ``best`` and ``final`` exist for evaluation and
    export, where there is no optimizer to restore into.  Use :meth:`restore` to resume
    training.
    """
    target = (self.directory / tag).resolve()
    if not (target / "state").exists():
      available = sorted(p.name for p in self.directory.iterdir() if p.is_dir())
      raise FileNotFoundError(f"no {tag!r} checkpoint under {self.directory}; found {available}")
    checkpointer = ocp.StandardCheckpointer()
    try:
      restored = checkpointer.restore(target / "state", target=nnx.state(model))
      nnx.update(model, restored)
    except Exception:
      if (
        hasattr(model, "config")
        and hasattr(model.config, "conditioning")
        and getattr(model.config.conditioning, "mechanism", "none") != "none"
      ):
        from csc.configs.model import ConditioningConfig
        from csc.models.build import build_model

        plain_cfg = dataclasses.replace(
          model.config, conditioning=ConditioningConfig(mechanism="none")
        )
        plain_template = build_model(plain_cfg, rngs=nnx.Rngs(0))
        restored = checkpointer.restore(target / "state", target=nnx.state(plain_template))
        nnx.update(plain_template, restored)

        flat_model = dict(nnx.to_flat_state(nnx.state(model)))
        flat_restored = dict(nnx.to_flat_state(nnx.state(plain_template)))
        init_scale = float(getattr(model.config.conditioning, "init_scale", 0.0))
        import jax.numpy as jnp

        for k, v in flat_restored.items():
          if k not in flat_model:
            continue
          target_var = flat_model[k]
          src_arr = v[...]
          dst_arr = target_var[...]
          if src_arr.shape == dst_arr.shape:
            target_var[...] = src_arr
          elif (
            src_arr.ndim >= 2
            and dst_arr.ndim == src_arr.ndim
            and src_arr.shape[:-2] == dst_arr.shape[:-2]
            and src_arr.shape[-1] == dst_arr.shape[-1]
            and src_arr.shape[-2] < dst_arr.shape[-2]
          ):
            # channel_concat stem kernel: copy plain weights into channel 0..in_ch-1
            in_ch = src_arr.shape[-2]
            target_var[...] = jnp.concatenate(
              [src_arr, dst_arr[..., in_ch:, :] * init_scale], axis=-2
            )

        # Transfer plain LayerNorm scale/bias into AdaLN / AdaLN-Zero biases so step-0 is identity
        for k, target_var in flat_model.items():
          if len(k) >= 3 and k[-3:] == ("gates", "modulation", "bias"):
            prefix = k[:-3]
            s1_k = (*prefix, "norm1", "scale")
            b1_k = (*prefix, "norm1", "bias")
            s2_k = (*prefix, "norm2", "scale")
            b2_k = (*prefix, "norm2", "bias")
            if (
              s1_k in flat_restored
              and b1_k in flat_restored
              and s2_k in flat_restored
              and b2_k in flat_restored
            ):
              s1, b1 = flat_restored[s1_k][...], flat_restored[b1_k][...]
              s2, b2 = flat_restored[s2_k][...], flat_restored[b2_k][...]
              ones = jnp.ones_like(s1)
              target_var[...] = jnp.concatenate(
                [b1, s1 - 1.0, ones, b2, s2 - 1.0, ones], axis=-1
              )
          elif (
            len(k) >= 3
            and k[-3] in ("adaln1", "adaln2")
            and k[-2:] == ("modulation", "bias")
          ):
            prefix = k[:-3]
            norm_name = "norm1" if k[-3] == "adaln1" else "norm2"
            s_k = (*prefix, norm_name, "scale")
            b_k = (*prefix, norm_name, "bias")
            if s_k in flat_restored and b_k in flat_restored:
              s, b = flat_restored[s_k][...], flat_restored[b_k][...]
              target_var[...] = jnp.concatenate([s - 1.0, b], axis=-1)
      else:
        raise
    record = target / "metric.json"
    return json.loads(record.read_text()) if record.is_file() else {}

  def close(self) -> None:
    self._manager.close()
