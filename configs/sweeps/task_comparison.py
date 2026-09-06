"""Symbol classification against bit-based learning, on identical data.

The dataset is generated once, as bit patterns over the four modes -- the companion note's
Appendix B.2 -- and the *task* is the only thing that varies:

``classification``
    A softmax over the 15 symbols, minimising 0/1 loss.  Optimal for **symbol error rate**, and
    what the note specifies in Section 4.2.

``multilabel``
    Four sigmoids over the mode bits, minimising Hamming loss.  Optimal for **bit error rate**.

The interesting comparison is the *cross* one.  Each arm should win the metric it was fitted for;
what the sweep measures is how much it loses on the other, and whether the gap survives turbulence.
A model fitted to Hamming loss cannot represent correlations between modes, and turbulence causes
crosstalk precisely between them -- so the prediction is that the classification arm's advantage in
SER *grows* with Cn2, while the multilabel arm holds its BER advantage at every level.

Three seeds, because a difference smaller than the seed spread is not a difference.
"""

import dataclasses

from _base import TEST_DATASETS, base_config

from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.model import HeadConfig
from csc.models.backbones.cnn import CNNConfig

TASKS = ("classification", "multilabel")
SEEDS = (0, 1, 2)


def get_sweep() -> list[ExperimentConfig]:
  """Build the symbol-versus-bits comparison.

  Returns:
    One experiment per cell, each with a name unique within the sweep.
  """
  evaluation = EvalConfig(datasets=TEST_DATASETS, save_predictions=True, bootstrap=1000)

  jobs: list[ExperimentConfig] = []
  for task in TASKS:
    for seed in SEEDS:
      config = base_config(
        f"task_comparison/cnn/{task}/seed{seed}",
        CNNConfig(dropout=0.5, head=HeadConfig(task=task)),
        tags=("task", task, "convnet"),
        eval=evaluation,
      )
      jobs.append(dataclasses.replace(config, train=dataclasses.replace(config.train, seed=seed)))
  return jobs
