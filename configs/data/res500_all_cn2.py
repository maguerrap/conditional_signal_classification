"""Training data at the native 500x500 solver resolution, unbinned.

Used for the final resolution comparison.  Note that ``hybrid_vit`` rather than a plain ViT is the
right transformer here: a patch-10 ViT would produce 2500 tokens, 25x the cost intended.
"""

import dataclasses

import res100_all_cn2

from csc.configs.data import DataConfig


def get_config() -> DataConfig:
  """Build the data configuration.

  Returns:
    A config reading the unbinned 500x500 mixture over every turbulence level.
  """
  return dataclasses.replace(
    res100_all_cn2.get_config(),
    dataset="lg15/res500_bin1/train/all_cn2",
    val_dataset="lg15/res500_bin1/val/all_cn2",
    array_resolution=500,
    # 25x the pixels per sample, so fewer workers each doing more, and a memmap so that
    # concurrent jobs on one host share a single resident copy.
    workers=4,
    use_memmap=True,
  )
