"""Where do the reference beams have to come from?

The four scopes are four different physical claims, and they are the heart of the study:

``same_realization``
    The references travelled through the *same* turbulence volume as the symbol.  This is the real
    proposal: a pilot beam sent alongside the data measures the channel the data is crossing.

``same_cn2``
    The references share only the turbulence *strength*, and cost nothing to store because they
    are already in the shard.  If this matches ``same_realization``, conditioning is estimating a
    scalar, not inverting a channel.

``global``
    References drawn from anywhere in the dataset.  A model that still improves is learning
    something about the data distribution, not about its own channel.

``shuffled``
    References deliberately paired with the wrong symbol -- an evaluation-time null test.  A model
    that keeps its accuracy here was never using the conditioning at all.

The three real scopes are trained; ``shuffled`` is applied at evaluation by permuting an
already-built batch, so it costs no training run and appears in the eval config instead.
"""

import dataclasses

from _base import TEST_DATASETS, base_config

from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.model import ConditioningConfig
from csc.models.backbones.cnn import CNNConfig
from csc.models.backbones.vit import ViTConfig

TRAINED_SCOPES = ("same_realization", "same_cn2", "global")
SEEDS = (0, 1, 2)


def get_sweep() -> list[ExperimentConfig]:
  """Build the sweep over where references come from.

  Returns:
    One experiment per cell, each with a name unique within the sweep.
  """
  evaluation = EvalConfig(
    datasets=TEST_DATASETS,
    save_predictions=True,
    bootstrap=1000,
    # Every trained scope is also scored against the null, so "it was using the references"
    # is measured for each cell rather than assumed for the family.
    scope_sweep=("same_realization", "same_cn2", "global", "shuffled"),
  )

  jobs: list[ExperimentConfig] = []
  for scope in TRAINED_SCOPES:
    for seed in SEEDS:
      conditioning = ConditioningConfig(
        mechanism="film",
        encoder="cnn_deepsets",
        scope=scope,
        embed_dim=128,
        k_max=4,
        k_train="uniform",
      )
      config = base_config(
        f"scope_study/film_cnn/{scope}/seed{seed}",
        CNNConfig(dropout=0.5, conditioning=conditioning),
        tags=("scope", "conditional", "convnet"),
        eval=evaluation,
      )
      jobs.append(dataclasses.replace(config, train=dataclasses.replace(config.train, seed=seed)))

  # One transformer arm, so the conclusion is not an artefact of where FiLM happens to inject.
  for scope in TRAINED_SCOPES:
    conditioning = ConditioningConfig(
      mechanism="adaln_zero",
      encoder="cnn_deepsets",
      scope=scope,
      embed_dim=192,
      k_max=4,
      k_train="uniform",
    )
    config = base_config(
      f"scope_study/adaln_vit/{scope}/seed0",
      ViTConfig(
        resolution=100,
        patch_size=10,
        dim=192,
        depth=6,
        num_heads=3,
        dropout=0.1,
        conditioning=conditioning,
      ),
      tags=("scope", "conditional", "transformer"),
      eval=evaluation,
    )
    jobs.append(config)
  return jobs
