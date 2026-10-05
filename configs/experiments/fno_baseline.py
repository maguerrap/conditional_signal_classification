"""The unconditional Fourier Neural Operator (FNO-2D) baseline.

Physical Rationale:
Free-space optical wave propagation in turbulent media obeys the paraxial Helmholtz equation.
An FNO parameterizes integral kernels directly in Fourier space with truncated spectral modes
(Li et al., 2021), achieving global receptive fields in every layer to model non-local diffraction.
"""

from _base import base_config

from csc.configs.experiment import ExperimentConfig
from csc.models.backbones.fno import FNO2DConfig


def get_config() -> ExperimentConfig:
  """Build the unconditional FNO baseline."""
  return base_config(
    "fno_baseline",
    FNO2DConfig(modes_x=12, modes_y=12, width=64, depth=4, norm_groups=4, dropout=0.3),
    data="res50_all_cn2",
    tags=("baseline", "unconditional", "fno", "wave_operator"),
  )
