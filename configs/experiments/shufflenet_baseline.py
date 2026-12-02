"""The unconditional ShuffleNetV2 baseline.

A far cheaper convnet than the plain CNN at comparable parameter count.  Each normalisation is
sized by the tensor it normalises, so non-doubling stage widths are expressible.
"""

from _base import base_config

from csc.configs.experiment import ExperimentConfig
from csc.models.backbones.shufflenet import ShuffleNetV2Config


def get_config() -> ExperimentConfig:
  """Build the ShuffleNetV2 baseline.

  Returns:
    The experiment, with the house training and evaluation settings applied.
  """
  return base_config(
    "shufflenet_baseline",
    ShuffleNetV2Config(dropout=0.5),
    tags=("baseline", "unconditional", "convnet"),
  )
