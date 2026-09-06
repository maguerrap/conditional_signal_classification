"""A two-cell sweep over seeds on the locally generated ``smoke`` dataset.

Exists so the orchestration can be exercised end to end on a machine with no GPU: two short runs,
different seeds, everything else held fixed.  It is also the smallest thing that demonstrates the
point of ``--resume``, since the second invocation should find both cells already finished.
"""

import dataclasses

from _base import CONFIG_ROOT

from csc.configs.experiment import ExperimentConfig
from csc.configs.loader import load_config

SEEDS = (0, 1)


def get_sweep() -> list[ExperimentConfig]:
  """Build the two-cell seed sweep on the ``smoke`` dataset.

  Returns:
    One experiment per cell, each with a name unique within the sweep.
  """
  base = load_config(CONFIG_ROOT / "experiments" / "smoke_cnn.py")
  return [
    dataclasses.replace(
      base,
      name=f"smoke_seeds/seed{seed}",
      train=dataclasses.replace(base.train, seed=seed, num_steps=60),
    )
    for seed in SEEDS
  ]
