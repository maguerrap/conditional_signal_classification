"""Swin -- attention inside shifted local windows.

Speckle is locally correlated: the field decorrelates over roughly the Fried length, so most
of the mutual information between two pixels lives at short range.  Global attention spends
its quadratic budget discovering that; window attention assumes it and spends the parameters
on resolution instead.
"""

from _base import base_config

from csc.configs.experiment import ExperimentConfig
from csc.models.backbones.swin import SwinConfig


def get_config() -> ExperimentConfig:
  """Build the Swin baseline.

  Returns:
    The experiment, with the house training and evaluation settings applied.
  """
  return base_config(
    "swin_baseline",
    SwinConfig(dropout=0.1),
    tags=("baseline", "unconditional", "transformer"),
  )
