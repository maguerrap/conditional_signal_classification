"""The study dataset at its native 500x500, unbinned.

An alias for :mod:`study500`, kept because the resolution sweep and older experiment configs name
it.  New configs should use ``study500`` directly.
"""

import study500

from csc.configs.data import DataConfig

PER_CN2_TEST = study500.PER_CN2_TEST
FAMILY = study500.FAMILY
RESOLUTION = study500.RESOLUTION


def get_config() -> DataConfig:
  """Build the data configuration.

  Returns:
    A config reading the unbinned 500x500 mixture over every turbulence level.
  """
  return study500.get_config()
