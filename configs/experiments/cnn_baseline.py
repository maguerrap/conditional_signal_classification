"""The unconditional CNN baseline.

Architecturally identical to the legacy model -- 169,015 parameters, layer for layer -- so it is
the reference point the rebuilt pipeline is validated against.  What differs is everything around
it: the dropout mask now advances with the step, there is a validation split, and the run is
checkpointed.
"""

from _base import base_config

from csc.configs.experiment import ExperimentConfig
from csc.models.backbones.cnn import CNNConfig


def get_config() -> ExperimentConfig:
  """Build the unconditional CNN baseline.

  Returns:
    The experiment, with the house training and evaluation settings applied.
  """
  return base_config(
    "cnn_baseline",
    CNNConfig(channels=(20, 40, 80, 160), norm_groups=4, mlp_hidden=(80, 40), dropout=0.5),
    tags=("baseline", "unconditional", "convnet"),
  )
