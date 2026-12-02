"""The AdaLN-Zero conditioned Vision Mamba (VMamba / S6) on pilot references.

Integrates reference pilot channel state information directly into the selective state-space
modulation blocks via zero-initialized adaptive layer normalization (AdaLN-Zero).
"""

import dataclasses

import vmamba_baseline

from csc.configs.experiment import ExperimentConfig
from csc.configs.model import ConditioningConfig


def get_config() -> ExperimentConfig:
  """Build the AdaLN-Zero conditioned VMamba experiment."""
  base = vmamba_baseline.get_config()
  conditioning = ConditioningConfig(
    mechanism="adaln_zero",
    encoder="cnn_deepsets",
    scope="same_cn2",
    embed_dim=128,
    k_max=4,
    k_train="uniform",
    init_scale=0.0,
  )
  return dataclasses.replace(
    base,
    name="vmamba_adaln_k4",
    model=dataclasses.replace(base.model, conditioning=conditioning),
    tags=("conditioned", "mamba", "adaln_zero", "ssm"),
  )
