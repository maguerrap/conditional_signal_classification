"""The physics-informed floor: project onto the known mode basis, then a tiny MLP.

Roughly three thousand parameters, none of them spent on learning what the modes look like.
On a turbulence-free channel this is the optimal receiver, so it gives every other number in
the study something absolute to be measured against -- and how fast it degrades with Cn2 is
the physical difficulty of the channel, measured without a learned feature.
"""

from _base import base_config

from csc.configs.experiment import ExperimentConfig
from csc.models.backbones.modal_projection import ModalProjectionConfig


def get_config() -> ExperimentConfig:
  """Build the physics-informed floor.

  Returns:
    The experiment, with the house training and evaluation settings applied.
  """
  return base_config(
    "modal_projection_baseline",
    ModalProjectionConfig(),
    tags=("baseline", "unconditional", "physics"),
  )
