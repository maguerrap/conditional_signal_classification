"""Training data from the locally generated ``small`` dataset.

256x256 fields at the study's own transverse spacing (``dx = 1e-4``), over a 1 m path, six
turbulence levels, four pilot beams per sample.  Unlike ``smoke64`` this preset is genuinely in a
scintillation regime -- the beam spans 30 grid points and the inner scale spans 10, so turbulence
strength visibly changes the image and the scintillation index runs 0.70 to 1.33 across the grid.

The aperture is 2.56 cm rather than the 1.28 cm first tried.  At 128px the LG(1,9) ring sits at
70px against a 64px half-width, so under half of the outermost mode's power was inside the frame
and the highest bit of every symbol was half-cut -- which trained perfectly happily and produced a
plausible-looking accuracy curve.  ``GenerateConfig`` now refuses that.

``scripts/generate_dataset.sh small 20 6 6`` produces it in a few minutes on a laptop CPU.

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

RESOLUTION = 256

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
      name=f"small256/{split}/all_cn2",
      split=split,
      resolution=RESOLUTION,
      sensor_pool=1,
      description=f"locally generated small dataset, {split} split, every Cn2",
    )
  )

#: One evaluation dataset per turbulence level.  Scoring a single mixed dataset reports the average
#: over the grid, which is the one number the study is not about -- the whole question is how
#: accuracy falls as the channel worsens, and that is invisible unless the levels are scored apart.
PER_CN2_TEST = tuple(
  _register(
    DatasetSpec(
      name=f"small256/test/cn2_{cn2:.1e}",
      split="test",
      resolution=RESOLUTION,
      sensor_pool=1,
      only_cn2=(cn2,),
      description=f"small test split at Cn2={cn2:.1e}",
    )
  )
  for cn2 in CN2_GRID
)


def get_config() -> DataConfig:
  """Build the data configuration.

  Returns:
    A config reading the ``small`` dataset at 256px, with its per-Cn2 test sets.
  """
  return DataConfig(
    dataset="small256/train/all_cn2",
    val_dataset="small256/val/all_cn2",
    array_resolution=RESOLUTION,
    observable="intensity",
    normalise=NormaliseConfig(kind="dataset_zscore"),
    mixture=MixtureConfig(kind="concat"),
    augment=AugmentConfig(
      roll_deg=(-5.0, 5.0),
      shift_px=(-3.0, 3.0),
      shot_noise_photons=1e6,
      read_sigma=0.02,
    ),
    sampling="uniform_class",
    # A laptop CPU: worker processes cost more than they save at this size.
    workers=0,
    prefetch=2,
  )
