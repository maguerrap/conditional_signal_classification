"""MLP-Mixer -- the ablation that isolates attention.

A ViT with the attention replaced by a second MLP across tokens: same patches, same depth,
same residual structure, no attention.  Its fixed learned mixing pattern is well suited here,
where every symbol is a beam centred in the same aperture rather than an object that could be
anywhere in the frame.
"""

from _base import base_config

from csc.configs.experiment import ExperimentConfig
from csc.models.backbones.mixer import MixerConfig


def get_config() -> ExperimentConfig:
  """Build the MLP-Mixer ablation.

  Returns:
    The experiment, with the house training and evaluation settings applied.
  """
  return base_config(
    "mixer_baseline",
    MixerConfig(dropout=0.1),
    tags=("baseline", "unconditional", "mlp"),
  )
