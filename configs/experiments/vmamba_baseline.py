"""The unconditional Vision Mamba (VMamba / S6) baseline.

Physical & Computational Rationale:
Linear O(N) complexity 2D selective scan state space model (Zhu et al., 2024; Liu et al., 2024)
processing optical wavefront patches across 4 spatial scan trajectories.
"""

from _base import base_config

from csc.configs.experiment import ExperimentConfig
from csc.models.backbones.vmamba import VMambaConfig


def get_config() -> ExperimentConfig:
  """Build the unconditional VMamba baseline."""
  return base_config(
    "vmamba_baseline",
    VMambaConfig(
      resolution=50,
      patch_size=5,
      dim=64,
      d_state=16,
      depth=4,
      dropout=0.1,
    ),
    data="res50_all_cn2",
    tags=("baseline", "unconditional", "mamba", "ssm"),
  )
