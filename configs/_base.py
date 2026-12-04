"""Shared defaults for standalone example experiments.

Example experiments under ``configs/experiments/`` derive from :func:`base_config` so they share
the exact 50x50 binned pilot dataset (``study50_pilots``, ``lg15/res50_bin20``), training
schedule, and per-Cn2 evaluation protocol used in the paper.
"""

from pathlib import Path

from csc.cn2 import CN2_GRID
from csc.configs.base import CosineSchedule, OptimConfig, TrainConfig
from csc.configs.data import DataConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.loader import load_config
from csc.configs.model import ModelConfig

CONFIG_ROOT = Path(__file__).resolve().parent

FAMILY = "lg15/res50_bin20"
TEST_DATASETS = (
  *(f"{FAMILY}/test/cn2_{cn2:.1e}" for cn2 in CN2_GRID),
  f"{FAMILY}/test/all_cn2",
)


def data_config(name: str) -> DataConfig:
  """Load one of the shared data configs from ``configs/data/``."""
  return load_config(CONFIG_ROOT / "data" / f"{name}.py")


def base_config(
  name: str,
  model: ModelConfig,
  *,
  data: str | DataConfig = "study50_pilots",
  peak_lr: float = 1e-3,
  **overrides,
) -> ExperimentConfig:
  """Build an experiment with the paper's training and evaluation defaults."""
  defaults = dict(
    name=name,
    model=model,
    data=data if isinstance(data, DataConfig) else data_config(data),
    train=TrainConfig(
      num_epochs=None,
      num_steps=10_000,
      batch_size=64,
      seed=0,
      log_every_steps=200,
      eval_every_steps=500,
      checkpoint_every_steps=10_000,
      best_metric="val/accuracy",
      best_metric_mode="max",
    ),
    optim=OptimConfig(
      name="adamw",
      weight_decay=1e-4,
      grad_clip_norm=1.0,
      schedule=CosineSchedule(peak=peak_lr, warmup_steps=500, warmup_init_frac=1e-2, end_frac=0.01),
    ),
    eval=EvalConfig(datasets=TEST_DATASETS, save_predictions=False, bootstrap=200),
  )
  return ExperimentConfig(**{**defaults, **overrides})
