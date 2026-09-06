"""Training data with three turbulence levels held out, for the interpolation study.

This is the experiment the previous codebase never ran: models trained on all 13 Cn2 values and
tested on the same 13 cannot demonstrate that a *conditional* model adapts to a channel it has not
seen.  Excluding a few interior levels from training and scoring on them is the cheapest
convincing version of that test.
"""

import dataclasses

import res100_all_cn2

from csc.configs.data import DataConfig


def get_config() -> DataConfig:
  """Build the data configuration.

  Returns:
    A config reading the training mixture with three turbulence levels held out.
  """
  return dataclasses.replace(
    res100_all_cn2.get_config(),
    dataset="lg15/res100_bin5/train/cn2_interp_holdout",
    val_dataset="lg15/res100_bin5/val/cn2_interp_holdout",
  )
