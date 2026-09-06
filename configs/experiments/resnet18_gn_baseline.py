"""ResNet-18 with GroupNorm -- the standard vision baseline.

GroupNorm rather than BatchNorm because the batch mixes turbulence levels by construction,
so batch statistics average over channel conditions no single sample experienced -- and they
make one symbol's prediction depend on the others in its batch, which is the leak the
``bn_adapt`` control exists to isolate deliberately.
"""

from _base import base_config

from csc.configs.experiment import ExperimentConfig
from csc.models.backbones.resnet import ResNetConfig


def get_config() -> ExperimentConfig:
  """Build the ResNet-18 baseline.

  Returns:
    The experiment, with the house training and evaluation settings applied.
  """
  return base_config(
    "resnet18_gn_baseline",
    ResNetConfig(dropout=0.1),
    tags=("baseline", "unconditional", "convnet"),
  )
