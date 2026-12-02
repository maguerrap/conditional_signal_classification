"""The study dataset delivered to the network at 100x100.

The *same* shards as :mod:`study500`, delivered at 100x100.  There is no separate 100px dataset
and no reason for one: box-averaging a frame as it loads computes exactly what a 5x5 detector would
measure, to float32 rounding, while binning at generation would destroy the phase and need a full
regeneration per resolution.

**Coarsening per sample is not free, though, and at this ratio it dominates.**  Reading a 500px
complex frame and averaging it down costs about 0.8 ms; reading a packed 100px float16 frame costs
0.001 ms.  Pack once and set ``memmap_dir`` -- see :mod:`study500` -- or the loader, not the GPU,
sets the pace.

``array_resolution`` is what the network receives.  The dataset's own resolution is a property of
the shards.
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
    workers=8,
    memmap_dir=None,
  )
