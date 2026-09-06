"""How many reference beams does conditioning actually need?

The legacy approach would have been a model per K.  Variable-K training makes one model serve every
K -- references are padded to ``k_max`` and masked, so K varies per example without retriggering
compilation -- and evaluation then produces an accuracy-vs-K curve from a single run.

This sweep varies ``k_max`` itself, which is a different question: not "how many references does
this model use at test time" but "how many does it pay to *train* against".  A model trained with
``k_max=1`` never learns to combine measurements; one trained with ``k_max=8`` may spend capacity
on a regime the receiver will never operate in.

``k_train="uniform"`` throughout, so each cell still yields its own accuracy-vs-K curve and the
comparison is between curves rather than between points.
"""

import dataclasses

from _base import TEST_DATASETS, base_config

from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.model import ConditioningConfig
from csc.models.backbones.cnn import CNNConfig

K_VALUES = (1, 2, 4, 8)
SEEDS = (0, 1, 2)


def get_sweep() -> list[ExperimentConfig]:
  """Build the sweep over reference-set size.

  Returns:
    One experiment per cell, each with a name unique within the sweep.
  """
  jobs: list[ExperimentConfig] = []
  for k_max in K_VALUES:
    for seed in SEEDS:
      conditioning = ConditioningConfig(
        mechanism="film",
        encoder="cnn_deepsets",
        scope="same_cn2",
        embed_dim=128,
        k_max=k_max,
        k_train="uniform",
      )
      config = base_config(
        f"k_sweep/film_cnn/k{k_max}/seed{seed}",
        CNNConfig(dropout=0.5, conditioning=conditioning),
        tags=("k_sweep", "conditional", "convnet"),
        eval=EvalConfig(
          datasets=TEST_DATASETS,
          save_predictions=True,
          bootstrap=1000,
          # Score every K up to what this cell trained with, so a model trained at k_max=8
          # is also measured at K=1 and the curves are directly comparable.
          k_sweep=tuple(k for k in (1, 2, 4, 8) if k <= k_max),
        ),
      )
      jobs.append(dataclasses.replace(config, train=dataclasses.replace(config.train, seed=seed)))
  return jobs
