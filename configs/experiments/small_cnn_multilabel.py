"""The CNN baseline on the ``small`` dataset, trained on the mode bits.

The smallest configuration that asks the study's actual question: 256x256 fields at the study's own
transverse spacing, over six turbulence levels that genuinely differ.  Twenty realizations per
level is still far too few to draw a conclusion from, but the *shape* of the result -- accuracy
falling as Cn2 rises -- should be visible, and if it is not, something upstream is wrong.

The architecture is the baseline CNN with its four stages intact; at 256px they leave a 16x16
feature map, which the model's own resolution validation accepts.
"""

from _base import CONFIG_ROOT

from csc.configs.base import ConstantSchedule, OptimConfig, TrainConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.loader import load_module
from csc.configs.model import HeadConfig
from csc.models.backbones.cnn import CNNConfig


def get_config() -> ExperimentConfig:
  """Build the bit-based CNN on the ``small`` dataset.

  Returns:
    The experiment, with the house training and evaluation settings applied.
  """
  # The module rather than just its config: loading it registers the dataset names, and the
  # per-turbulence-level list is one of the things it defines.  ``configs/data`` is not on the
  # import path, so this goes through the loader rather than a bare import.
  small256 = load_module(CONFIG_ROOT / "data" / "small256.py")
  data = small256.get_config()
  test_datasets = (*small256.PER_CN2_TEST, "small256/test/all_cn2")
  return ExperimentConfig(
    name="small_cnn_multilabel",
    # The only difference from small_cnn: four sigmoids over the mode bits instead of a
    # softmax over the fifteen symbols.  Same data, same architecture, different objective.
    model=CNNConfig(
      channels=(20, 40, 80, 160),
      norm_groups=4,
      mlp_hidden=(80, 40),
      dropout=0.3,
      head=HeadConfig(task="multilabel"),
    ),
    data=data,
    train=TrainConfig(
      num_epochs=None,
      num_steps=400,
      batch_size=64,
      seed=0,
      log_every_steps=100,
      eval_every_steps=250,
      checkpoint_every_steps=500,
      best_metric="val/accuracy",
      best_metric_mode="max",
    ),
    optim=OptimConfig(name="adamw", weight_decay=1e-4, schedule=ConstantSchedule(peak=1e-3)),
    eval=EvalConfig(datasets=test_datasets, save_predictions=True, bootstrap=200),
    tags=("small", "unconditional", "convnet", "multilabel"),
  )
