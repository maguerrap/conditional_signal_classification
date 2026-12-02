"""Funnel transformer: 100 tokens down to 25 then 9 across three stages.

Roughly ViT-Tiny depth for under half its attention cost, because two of the three stages run on a
quarter and a sixteenth of the tokens.  The multi-scale structure also matches a speckle field
better than a flat token grid does.
"""

from _base import base_config

from csc.configs.base import CosineSchedule, OptimConfig
from csc.configs.experiment import ExperimentConfig
from csc.configs.model import ConditioningConfig
from csc.models.backbones.funnel_vit import FunnelViTConfig


def get_config() -> ExperimentConfig:
  """Build the funnel transformer.

  Returns:
    The experiment, with the house training and evaluation settings applied.
  """
  return base_config(
    "funnel_vit_adaln",
    FunnelViTConfig(
      resolution=100,
      patch_size=10,
      dim=192,
      blocks_per_stage=(2, 2, 2),
      num_heads=3,
      dropout=0.1,
      conditioning=ConditioningConfig(
        mechanism="adaln_zero",
        encoder="cnn_deepsets",
        scope="same_cn2",
        embed_dim=192,
        k_max=4,
        k_train="uniform",
      ),
    ),
    tags=("conditional", "adaln_zero", "transformer", "funnel"),
    optim=OptimConfig(
      name="adamw",
      weight_decay=0.05,
      schedule=CosineSchedule(peak=3e-4, warmup_steps=1000),
    ),
  )
