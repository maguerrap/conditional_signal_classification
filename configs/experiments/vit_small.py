"""Unconditional ViT-Tiny: patch 10 at 100px, so 100 tokens.

Positional encoding is ``radial_angular`` rather than a learned lookup, because the natural
coordinates of a Laguerre-Gaussian beam are radius and azimuth -- and it costs no parameters.
Transformers want a gentler schedule and much stronger weight decay than the convnets, so those
are overridden here rather than inherited.
"""

from _base import base_config

from csc.configs.base import CosineSchedule, OptimConfig
from csc.configs.experiment import ExperimentConfig
from csc.models.backbones.vit import ViTConfig


def get_config() -> ExperimentConfig:
  """Build the unconditional ViT-Tiny.

  Returns:
    The experiment, with the house training and evaluation settings applied.
  """
  return base_config(
    "vit_small",
    ViTConfig(
      resolution=100,
      patch_size=10,
      dim=192,
      depth=6,
      num_heads=3,
      dropout=0.1,
      positional="radial_angular",
      register_tokens=4,
    ),
    tags=("baseline", "unconditional", "transformer"),
    optim=OptimConfig(
      name="adamw",
      weight_decay=0.05,
      schedule=CosineSchedule(peak=3e-4, warmup_steps=1000),
    ),
  )
