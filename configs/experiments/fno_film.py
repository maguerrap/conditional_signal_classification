"""The FiLM-conditioned Fourier Neural Operator (FNO-2D) on pilot references.

Couples global Fourier spectral diffraction modeling with physical channel pilot observations
via zero-initialized Feature-wise Linear Modulation (FiLM).
"""

import dataclasses

import fno_baseline

from csc.configs.experiment import ExperimentConfig
from csc.configs.model import ConditioningConfig


def get_config() -> ExperimentConfig:
  """Build the FiLM-conditioned FNO experiment."""
  base = fno_baseline.get_config()
  conditioning = ConditioningConfig(
    mechanism="film",
    encoder="cnn_deepsets",
    scope="same_cn2",
    embed_dim=128,
    k_max=4,
    k_train="uniform",
    init_scale=0.0,
  )
  return dataclasses.replace(
    base,
    name="fno_film_k4",
    model=dataclasses.replace(base.model, conditioning=conditioning),
    tags=("conditioned", "fno", "film", "wave_operator"),
  )
