"""The unconditional CNN baseline.

The reference architecture at 169,015 parameters: four convolutional stages into a two-layer
head.  Every conditional result is measured against this, so it is deliberately the plainest thing
in the zoo -- no conditioning, no auxiliary head, nothing to explain away.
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
