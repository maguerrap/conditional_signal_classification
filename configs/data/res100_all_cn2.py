"""The study dataset delivered to the network at 100x100.

The *same* shards as :mod:`study500`, coarsened as they are loaded.  There is no separate 100px
dataset and no reason for one: the grain pipeline box-averages each frame -- and each conditioning
reference, with the identical reduction -- and that computes exactly what a 5x5 detector would
measure.  Binning at generation instead produces the same intensities to float32 rounding while
destroying the phase and requiring a full regeneration per resolution.

``array_resolution`` is what the network receives.  It is the only knob here; the dataset's own
resolution is a property of the shards.
"""

import dataclasses

import study500

from csc.configs.data import DataConfig

#: Re-exported so an experiment can score per turbulence level without loading two modules.
PER_CN2_TEST = study500.PER_CN2_TEST
FAMILY = study500.FAMILY
RESOLUTION = 100


def get_config() -> DataConfig:
  """Build the data configuration.

  Returns:
    A config reading the study shards and coarsening them to 100x100 on the fly.
  """
  return dataclasses.replace(
    study500.get_config(),
    array_resolution=RESOLUTION,
    # A 25x smaller array per sample, so the loader is no longer the bottleneck and the memmap
    # is no longer worth its packing step.
    workers=8,
    use_memmap=False,
  )
