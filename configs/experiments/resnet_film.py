"""Example: ResNet-18 (GN) conditioned on K=4 matched pilots via DeepSets + FiLM.

Encodes the K=4 received pilots and their mode indices with a shared CNN DeepSets encoder into
a 128-D conditioning vector that modulates every ResNet stage via FiLM. Train with::

    csc-train --config configs/experiments/resnet_film.py \
        --manifest data/v2/study50_pilots_hrmix/manifest.json \
        --workdir runs/examples
"""

from _base import base_config

from csc.configs.experiment import ExperimentConfig
from csc.configs.model import ConditioningConfig
from csc.models.backbones.resnet import ResNetConfig


def get_config() -> ExperimentConfig:
  """Build the FiLM-conditioned ResNet-18 (GN) classifier."""
  return base_config(
    "resnet_film",
    ResNetConfig(
      channels=(64, 128, 256),
      blocks_per_stage=(2, 2, 2),
      stem_features=64,
      norm_groups=8,
      dropout=0.1,
      conditioning=ConditioningConfig(
        mechanism="film",
        encoder="cnn_deepsets",
        scope="same_realization",
        embed_dim=128,
        k_max=4,
        k_train="fixed",
        pilot_char_type="index",
        num_modes=4,
        init_scale=0.02,
      ),
    ),
    peak_lr=3e-3,
    tags=("example", "conditioned", "film", "resnet"),
  )
