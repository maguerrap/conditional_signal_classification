"""A backbone comparison on the locally generated ``small`` dataset.

**This is a demonstration, not the study.** Twenty realizations per turbulence level and a few
hundred steps cannot separate architectures; the full comparison is
``configs/sweeps/conditioning_ablation.py`` on the ``study`` dataset, which needs the GPU host.
What this does establish is that the whole path works end to end on real generated data -- four
backbones, one sweep, per-Cn2 evaluation, one results index -- and it produces the index the
analysis notebook reads.

The physics floor is included deliberately.  ``modal_projection`` has three thousand parameters and
no learned features, so it says what the channel gives you for free; every other number here is
only interesting as a distance from it.
"""

from _base import CONFIG_ROOT

from csc.configs.base import ConstantSchedule, OptimConfig, TrainConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.loader import load_module
from csc.models.backbones.cnn import CNNConfig
from csc.models.backbones.convnext import ConvNeXtConfig
from csc.models.backbones.modal_projection import ModalProjectionConfig
from csc.models.backbones.shufflenet import ShuffleNetV2Config

RESOLUTION = 256
STEPS = 400


def get_sweep() -> list[ExperimentConfig]:
  """Build the backbone comparison on the ``small`` dataset.

  Returns:
    One experiment per cell, each with a name unique within the sweep.
  """
  small256 = load_module(CONFIG_ROOT / "data" / "small256.py")
  data = small256.get_config()
  test_datasets = (*small256.PER_CN2_TEST, "small256/test/all_cn2")

  arms = {
    "cnn": CNNConfig(channels=(20, 40, 80, 160), mlp_hidden=(80, 40), dropout=0.3),
    "shufflenet": ShuffleNetV2Config(dropout=0.3),
    "convnext": ConvNeXtConfig(channels=(24, 48, 96, 192), blocks_per_stage=(1, 1, 3, 1)),
    # The floor: the beam waist is 30 px at this dataset's dx = 1e-4.
    "modal_projection": ModalProjectionConfig(
      resolution=RESOLUTION, w0_pixels=30.0, hidden=(64, 32), dropout=0.1
    ),
  }

  jobs = []
  for name, model in arms.items():
    jobs.append(
      ExperimentConfig(
        name=f"small_backbones/{name}/seed0",
        model=model,
        data=data,
        train=TrainConfig(
          num_epochs=None,
          num_steps=STEPS,
          batch_size=32,
          seed=0,
          log_every_steps=200,
          eval_every_steps=200,
          checkpoint_every_steps=STEPS,
          best_metric="val/accuracy",
          best_metric_mode="max",
        ),
        optim=OptimConfig(name="adamw", weight_decay=1e-4, schedule=ConstantSchedule(peak=1e-3)),
        eval=EvalConfig(datasets=test_datasets, save_predictions=True, bootstrap=200),
        tags=("small", "backbone-comparison", name),
      )
    )
  return jobs
