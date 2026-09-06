"""ViT conditioned by concatenating the reference tokens onto the image sequence.

The most direct transformer conditioning: patchify the K references, tag them with a learned
modality embedding, and let one joint self-attention see both.  It adds almost no parameters -- the
patch embedding is shared -- and instead pays in sequence length: 100 image tokens plus 4x100
reference tokens is 500, so attention costs 25x the unconditional model.  That is the trade this
experiment exists to measure against the far cheaper AdaLN-Zero.
"""

import dataclasses

import vit_small
from _base import base_config

from csc.configs.experiment import ExperimentConfig
from csc.configs.model import ConditioningConfig
from csc.models.backbones.vit import ViTConfig


def get_config() -> ExperimentConfig:
  """Build the token-concatenation conditioned ViT.

  Returns:
    The experiment, with the house training and evaluation settings applied.
  """
  reference = vit_small.get_config()
  model = dataclasses.replace(
    reference.model,
    conditioning=ConditioningConfig(
      mechanism="token_concat",
      scope="same_cn2",
      embed_dim=192,
      k_max=4,
      k_train="uniform",
    ),
  )
  assert isinstance(model, ViTConfig)
  return base_config(
    "vit_token_concat",
    model,
    tags=("conditional", "token_concat", "transformer"),
    optim=reference.optim,
  )
