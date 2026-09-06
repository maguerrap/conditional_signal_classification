"""ConvNeXt -- the modern convolutional comparison for the ViT.

Same training recipe and data as the transformer, no attention.  That is what makes
"the transformer wins" a claim about attention rather than about seven years of unrelated
architectural progress.
"""

from _base import base_config

from csc.configs.experiment import ExperimentConfig
from csc.models.backbones.convnext import ConvNeXtConfig


def get_config() -> ExperimentConfig:
  """Build the ConvNeXt baseline.

  Returns:
    The experiment, with the house training and evaluation settings applied.
  """
  return base_config(
    "convnext_baseline",
    ConvNeXtConfig(dropout=0.1),
    tags=("baseline", "unconditional", "convnet"),
  )
