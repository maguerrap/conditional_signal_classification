"""The study dataset delivered to the network at 50x50 with memmap backing."""

import dataclasses
from pathlib import Path

import study500

from csc.configs.data import DataConfig

PER_CN2_TEST = study500.PER_CN2_TEST
FAMILY = study500.FAMILY
RESOLUTION = 50

_MEMMAP_DIR = "data/packs/pairs/50/train"
_VAL_MEMMAP_DIR = "data/packs/pairs/50/val"


def get_config() -> DataConfig:
  """Build the 50x50 data configuration."""
  memmap = _MEMMAP_DIR if Path(_MEMMAP_DIR).exists() else None
  val_memmap = _VAL_MEMMAP_DIR if Path(_VAL_MEMMAP_DIR).exists() else None

  return dataclasses.replace(
    study500.get_config(),
    array_resolution=RESOLUTION,
    workers=4,
    memmap_dir=memmap,
    val_memmap_dir=val_memmap,
  )
