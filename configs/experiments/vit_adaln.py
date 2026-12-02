"""ViT conditioned by AdaLN-Zero -- the recommended transformer conditioning.

Zero-initialised residual gates mean every block is the identity at step 0, so the model begins
numerically identical to :mod:`vit_small` and learns its way into using the reference beams.  Any
measured benefit is therefore attributable to conditioning rather than to the perturbation of
adding it.
"""

import dataclasses

import vit_small
from _base import TEST_DATASETS, base_config

from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.model import ConditioningConfig
from csc.models.backbones.vit import ViTConfig


def get_config() -> ExperimentConfig:
  """Build the AdaLN-Zero conditioned ViT.

  Returns:
    The experiment, with the house training and evaluation settings applied.
  """
  reference = vit_small.get_config()
  model = dataclasses.replace(
    reference.model,
    conditioning=ConditioningConfig(
      mechanism="adaln_zero",
      encoder="cnn_deepsets",
      scope="same_cn2",
      embed_dim=192,
      k_max=4,
      k_train="uniform",
      aux_cn2_weight=0.1,
    ),
  )
  assert isinstance(model, ViTConfig)
  return base_config(
    "vit_adaln_zero",
    model,
    tags=("conditional", "adaln_zero", "transformer"),
    optim=reference.optim,
    eval=EvalConfig(
      datasets=TEST_DATASETS,
      save_predictions=True,
      bootstrap=1000,
      k_sweep=(1, 2, 4),
      scope_sweep=("same_realization", "same_cn2", "global", "shuffled"),
    ),
  )
