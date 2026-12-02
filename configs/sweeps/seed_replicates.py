"""Seed replicates for the headline comparison.

The point of this sweep is to make the study's central claim falsifiable.  Every conditioning
result is a difference between two numbers, and a difference smaller than the spread across seeds
is not a difference -- it is the optimiser's initialisation showing through.  Five replicates of
each arm give that spread directly, so "FiLM beats unconditional by 3 points" can be stated with an
interval rather than asserted.

Five rather than three because the quantity being estimated is a *standard deviation*, and three
samples estimate one badly.  Five is still cheap next to the ablation itself.
"""

import dataclasses

from _base import TEST_DATASETS, base_config

from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.model import ConditioningConfig
from csc.models.backbones.cnn import CNNConfig

SEEDS = (0, 1, 2, 3, 4)
ARMS = ("none", "film", "bn_adapt")


def get_sweep() -> list[ExperimentConfig]:
  """Build the seed replicates of the headline comparison.

  Returns:
    One experiment per cell, each with a name unique within the sweep.
  """
  evaluation = EvalConfig(datasets=TEST_DATASETS, save_predictions=True, bootstrap=1000)

  jobs: list[ExperimentConfig] = []
  for mechanism in ARMS:
    for seed in SEEDS:
      conditioning = (
        ConditioningConfig(mechanism="none")
        if mechanism == "none"
        else ConditioningConfig(
          mechanism=mechanism,
          encoder="cnn_deepsets",
          scope="same_cn2",
          embed_dim=128,
          k_max=4,
          k_train="uniform",
        )
      )
      config = base_config(
        f"replicates/cnn/{mechanism}/seed{seed}",
        CNNConfig(dropout=0.5, conditioning=conditioning),
        tags=("replicates", mechanism, "convnet"),
        eval=evaluation,
      )
      jobs.append(dataclasses.replace(config, train=dataclasses.replace(config.train, seed=seed)))
  return jobs
