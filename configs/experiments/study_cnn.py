"""The unconditional baseline on the full study dataset.

The reference point every conditional result is measured against: the baseline architecture with
one extra stage to cope with 500px inputs, trained on all thirteen turbulence levels and scored on
each of them separately.  Nothing here is conditioned, so a gap between this and
:mod:`study_film_cnn` is a gap attributable to the references.
"""

from _base import CONFIG_ROOT

from csc.configs.base import CosineSchedule, OptimConfig, TrainConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.loader import load_module
from csc.models.backbones.cnn import CNNConfig


def get_config() -> ExperimentConfig:
  """Build the unconditional CNN baseline on the study dataset.

  Returns:
    The experiment, scored per turbulence level and on the mixed test split.
  """
  study = load_module(CONFIG_ROOT / "data" / "study500.py")
  return ExperimentConfig(
    name="study/cnn/plain",
    # Five stages, not four: 500px through four stages leaves a 31x31 feature map to global-pool
    # over, which wastes most of the resolution the dataset was generated at.
    model=CNNConfig(
      channels=(20, 40, 80, 160, 160), norm_groups=4, mlp_hidden=(80, 40), dropout=0.3
    ),
    data=study.get_config(),
    train=TrainConfig(
      num_epochs=100,
      batch_size=64,
      seed=0,
      best_metric="val/accuracy",
      best_metric_mode="max",
      early_stopping_patience=20,
    ),
    optim=OptimConfig(
      name="adamw", weight_decay=1e-4, schedule=CosineSchedule(peak=1e-3, warmup_steps=500)
    ),
    eval=EvalConfig(
      datasets=(*study.PER_CN2_TEST, f"{study.FAMILY}/test/all_cn2"),
      save_predictions=True,
      bootstrap=1000,
    ),
    tags=("study", "unconditional", "convnet"),
  )
