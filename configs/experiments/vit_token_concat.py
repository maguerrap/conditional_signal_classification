"""Example: ViT-Tiny conditioned on K=4 matched pilots via token concatenation.

Tokenizes the unknown signal and K=4 received pilots with the shared 5x5 patch embedding, adds
shared radial-angular spatial positional codes plus learned pilot modality and mode embeddings,
and runs joint self-attention across all tokens. Train with::

    csc-train --config configs/experiments/vit_token_concat.py \
        --manifest data/v2/study50_pilots_hrmix/manifest.json \
        --workdir runs/examples
"""

from _base import base_config

from csc.configs.experiment import ExperimentConfig
from csc.configs.model import ConditioningConfig
from csc.models.backbones.vit import ViTConfig


def get_config() -> ExperimentConfig:
  """Build the token-concatenated ViT-Tiny classifier."""
  return base_config(
    "vit_token_concat",
    ViTConfig(
      resolution=50,
      patch_size=5,
      dim=192,
      depth=6,
      num_heads=3,
      dropout=0.1,
      conditioning=ConditioningConfig(
        mechanism="token_concat",
        scope="same_realization",
        k_max=4,
        k_train="fixed",
        pilot_char_type="index",
        num_modes=4,
        init_scale=0.02,
      ),
    ),
    peak_lr=1e-3,
    tags=("example", "conditioned", "token_concat", "vit"),
  )
