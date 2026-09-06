"""A short CNN run on the locally generated ``smoke`` dataset.

Exists to prove the whole path works -- generate, mix, train, checkpoint, evaluate -- on a machine
with no GPU and no real data.  The numbers it produces are meaningless: three realizations per
turbulence level cannot separate fifteen classes, and they are not meant to.

The architecture is the baseline CNN with its stages trimmed from four to three.  At 64px a fourth
stage would leave a 4x4 feature map, which the model's own resolution validation rejects at config
load rather than after an hour of training.
"""

from _base import CONFIG_ROOT

from csc.configs.base import ConstantSchedule, OptimConfig, TrainConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.loader import load_module
from csc.models.backbones.cnn import CNNConfig


def get_config() -> ExperimentConfig:
  """Build the short CNN run on the ``smoke`` dataset.

  Returns:
    The experiment, with the house training and evaluation settings applied.
  """
  # The module rather than just its config: loading it registers the dataset names, and the
  # per-turbulence-level list is one of the things it defines.  ``configs/data`` is not on the
  # import path, so this goes through the loader rather than a bare import.
  smoke64 = load_module(CONFIG_ROOT / "data" / "smoke64.py")
  data = smoke64.get_config()
  test_datasets = (*smoke64.PER_CN2_TEST, "smoke64/test/all_cn2")
  return ExperimentConfig(
    name="smoke_cnn",
    model=CNNConfig(channels=(20, 40, 80), norm_groups=4, mlp_hidden=(80, 40), dropout=0.3),
    data=data,
    train=TrainConfig(
      num_epochs=None,
      num_steps=300,
      batch_size=32,
      seed=0,
      log_every_steps=25,
      eval_every_steps=100,
      checkpoint_every_steps=150,
      best_metric="val/accuracy",
      best_metric_mode="max",
    ),
    optim=OptimConfig(name="adamw", weight_decay=1e-4, schedule=ConstantSchedule(peak=1e-3)),
    eval=EvalConfig(datasets=test_datasets, save_predictions=True, bootstrap=200),
    tags=("smoke", "unconditional", "convnet"),
  )
