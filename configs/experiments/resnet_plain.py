"""Example: Unconditioned ResNet-18 (GN) baseline on the 50x50 pilot study dataset.

Train and evaluate with::

    csc-train --config configs/experiments/resnet_plain.py \
        --manifest data/v2/study50_pilots_hrmix/manifest.json \
        --workdir runs/examples
"""

from _base import base_config

from csc.configs.experiment import ExperimentConfig
from csc.models.backbones.resnet import ResNetConfig


def get_config() -> ExperimentConfig:
  """Build the unconditioned ResNet-18 (GN) baseline."""
  return base_config(
    "resnet_plain",
    ResNetConfig(
      channels=(64, 128, 256),
      blocks_per_stage=(2, 2, 2),
      stem_features=64,
      norm_groups=8,
      dropout=0.1,
    ),
    peak_lr=5e-3,
    tags=("example", "unconditional", "resnet"),
  )
