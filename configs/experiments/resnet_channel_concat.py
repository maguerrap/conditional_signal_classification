"""Example: ResNet-18 (GN) conditioned on K=4 matched pilots via channel concatenation.

Stacks the K=4 received pilot intensities with the unknown signal as extra input channels
(preserving pixelwise spatial alignment). Train and evaluate with::

    csc-train --config configs/experiments/resnet_channel_concat.py \
        --manifest data/v2/study50_pilots_hrmix/manifest.json \
        --workdir runs/examples
"""

from _base import base_config

from csc.configs.experiment import ExperimentConfig
from csc.configs.model import ConditioningConfig
from csc.models.backbones.resnet import ResNetConfig


def get_config() -> ExperimentConfig:
  """Build the channel-concatenated ResNet-18 (GN) classifier."""
  return base_config(
    "resnet_channel_concat",
    ResNetConfig(
      channels=(64, 128, 256),
      blocks_per_stage=(2, 2, 2),
      stem_features=64,
      norm_groups=8,
      dropout=0.1,
      conditioning=ConditioningConfig(
        mechanism="channel_concat",
        scope="same_realization",
        k_max=4,
        k_train="fixed",
        pilot_char_type="none",
        num_modes=4,
      ),
    ),
    peak_lr=1e-2,
    tags=("example", "conditioned", "channel_concat", "resnet"),
  )
