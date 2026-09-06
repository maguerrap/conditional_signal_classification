"""Training data from the locally generated ``smoke`` dataset.

64x64 fields with no detector binning, six turbulence levels, four pilot beams per sample.  Small
enough that ``scripts/generate_dataset.sh smoke`` produces the whole thing on a laptop CPU in under
a minute, which makes it the right dataset for checking that the pipeline runs end to end -- and
the wrong one for drawing any conclusion about the physics.

The dataset names are registered here rather than in ``csc/data/registry.py`` because they describe
a dataset someone generated locally, not one the project ships.  ``csc-train`` and ``csc-eval``
both re-import the config file the run directory keeps, so the names stay resolvable at evaluation
time without this file being on anyone's path.
"""

from csc.cn2 import CN2_GRID_COARSE
from csc.configs.data import (
  AugmentConfig,
  DataConfig,
  MixtureConfig,
  NormaliseConfig,
)
from csc.data.registry import DatasetSpec, register_dataset
from csc.registry import DATASETS

RESOLUTION = 64

#: The turbulence grid ``scripts/generate_dataset.sh`` writes for the cheap presets.  Imported
#: rather than repeated: a level named here that the generator never writes would make this config
#: refuse to resolve, and one it writes but this omits would be silently unused.
CN2_GRID = CN2_GRID_COARSE


def _register(spec: DatasetSpec) -> str:
  """Register a dataset once, tolerating a re-import of this module.

  Args:
    spec: the dataset to register.

  Returns:
    The dataset's name, so call sites can use it inline.
  """
  if spec.name not in DATASETS:
    register_dataset(spec)
  return spec.name


for split in ("train", "val", "test"):
  _register(
    DatasetSpec(
      name=f"smoke64/{split}/all_cn2",
      split=split,
      resolution=RESOLUTION,
      sensor_pool=1,
      description=f"locally generated smoke dataset, {split} split, every Cn2",
    )
  )

#: One evaluation dataset per turbulence level.  Scoring a single mixed dataset reports the average
#: over the grid, which is the one number the study is not about -- the whole question is how
#: accuracy falls as the channel worsens, and that is invisible unless the levels are scored apart.
PER_CN2_TEST = tuple(
  _register(
    DatasetSpec(
      name=f"smoke64/test/cn2_{cn2:.1e}",
      split="test",
      resolution=RESOLUTION,
      sensor_pool=1,
      only_cn2=(cn2,),
      description=f"smoke test split at Cn2={cn2:.1e}",
    )
  )
  for cn2 in CN2_GRID
)


def get_config() -> DataConfig:
  """Build the data configuration.

  Returns:
    A config reading the ``smoke`` dataset at 64px, with its per-Cn2 test sets.
  """
  return DataConfig(
    dataset="smoke64/train/all_cn2",
    val_dataset="smoke64/val/all_cn2",
    array_resolution=RESOLUTION,
    observable="intensity",
    normalise=NormaliseConfig(kind="dataset_zscore"),
    mixture=MixtureConfig(kind="concat"),
    augment=AugmentConfig(
      roll_deg=(-5.0, 5.0),
      shift_px=(-2.0, 2.0),
      shot_noise_photons=1e6,
      read_sigma=0.02,
    ),
    sampling="uniform_class",
    # A laptop CPU: worker processes cost more than they save at this size.
    workers=0,
    prefetch=2,
  )
