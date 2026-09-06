"""The physics-informed floor on the locally generated ``small`` dataset.

Three thousand parameters against the CNN's 169,015, and none of them spent learning what the modes
look like.  Whatever the CNN achieves above this is what it sees *beyond* the modal content.
"""

from _base import CONFIG_ROOT

from csc.configs.base import ConstantSchedule, OptimConfig, TrainConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.loader import load_module
from csc.models.backbones.modal_projection import ModalProjectionConfig


def get_config() -> ExperimentConfig:
  """Build the modal-projection floor on the ``small`` dataset.

  Returns:
    The experiment, with the house training and evaluation settings applied.
  """
  small256 = load_module(CONFIG_ROOT / "data" / "small256.py")
  data = small256.get_config()
  test_datasets = (*small256.PER_CN2_TEST, "small256/test/all_cn2")

  return ExperimentConfig(
    name="small_modal",
    # Unbinned at dx = 1e-4, so the 3 mm waist spans 30 pixels and the LG(1,9) ring 70.
    model=ModalProjectionConfig(resolution=256, w0_pixels=30.0, hidden=(64, 32), dropout=0.1),
    data=data,
    train=TrainConfig(
      num_epochs=None,
      num_steps=1500,
      batch_size=64,
      seed=0,
      log_every_steps=250,
      eval_every_steps=500,
      checkpoint_every_steps=750,
      best_metric="val/accuracy",
      best_metric_mode="max",
    ),
    optim=OptimConfig(name="adamw", weight_decay=1e-4, schedule=ConstantSchedule(peak=3e-3)),
    eval=EvalConfig(datasets=test_datasets, save_predictions=True, bootstrap=200),
    tags=("small", "unconditional", "physics"),
  )
