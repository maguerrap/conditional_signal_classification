"""Shared defaults every experiment starts from.

Experiments derive from :func:`base_config` with ``dataclasses.replace`` rather than repeating
themselves, so a change to the training schedule or the evaluation protocol lands everywhere at
once.  Keeping the evaluation protocol identical across experiments is what makes the numbers
comparable: every model is scored on the same datasets, with the same reference pool and seed.
"""

from pathlib import Path

from csc.configs.base import CosineSchedule, OptimConfig, TrainConfig
from csc.configs.data import DataConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.loader import load_config
from csc.configs.model import ModelConfig

CONFIG_ROOT = Path(__file__).resolve().parent

#: The canonical evaluation suite: the mixed test split, the per-level curve, and the held-out
#: levels that test generalisation to a channel never seen in training.  Every experiment is scored
#: on the same datasets, which is what makes the numbers comparable across runs.
#:
#: There is one family, at the solver's own resolution.  A model that receives coarser inputs
#: coarsens them in the pipeline, so it is still scored on these datasets rather than on a
#: separately generated, differently seeded copy of them.
TEST_DATASETS = (
  "lg15/res500_bin1/test/all_cn2",
  "lg15/res500_bin1/test/cn2_interp_only",
  "lg15/res500_bin1/test/cn2_extrap_only",
)


def data_config(name: str) -> DataConfig:
  """Load one of the shared data configs from ``configs/data/``.

  Args:
    name: file stem under ``configs/data/``, without the ``.py``.

  Returns:
    The config that module's ``get_config`` returns.
  """
  return load_config(CONFIG_ROOT / "data" / f"{name}.py")


def base_config(
  name: str, model: ModelConfig, *, data: str | DataConfig = "res100_all_cn2", **overrides
):
  """An experiment with the house training and evaluation settings.

  Args:
    name: run name, unique within a sweep.
    model: the model to train.
    data: a shared config's name under ``configs/data/``, or a ``DataConfig`` outright.  The
      second form matters for sweeps that vary the resolution: ``ExperimentConfig`` validates
      the model against the data's resolution on construction, so a config built at the
      default 100px and edited afterwards would be refused before the edit could apply.
    **overrides: fields to replace on the assembled ``ExperimentConfig``.

  Returns:
    The experiment.
  """
  defaults = dict(
    name=name,
    model=model,
    data=data if isinstance(data, DataConfig) else data_config(data),
    train=TrainConfig(
      num_epochs=100,
      batch_size=256,
      seed=0,
      best_metric="val/accuracy",
      early_stopping_patience=20,
    ),
    optim=OptimConfig(
      name="adamw",
      weight_decay=1e-4,
      schedule=CosineSchedule(peak=1e-3, warmup_steps=500),
    ),
    eval=EvalConfig(datasets=TEST_DATASETS, save_predictions=True, bootstrap=1000),
  )
  return ExperimentConfig(**{**defaults, **overrides})
