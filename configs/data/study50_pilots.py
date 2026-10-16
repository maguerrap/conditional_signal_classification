"""The 50x50 binned study dataset with 4 basis-mode pilot beams per realization.

Generated at the full 500x500x100 paraxial solver grid with 10x10 square-law detector binning
(``sensor_pool=10`` -> ``50x50``) and ``n_pilots=4`` LG basis modes propagated through each
sample's own 3D refractive-index realization.
"""

from csc.cn2 import CN2_GRID
from csc.configs.data import AugmentConfig, DataConfig, MixtureConfig, NormaliseConfig

FAMILY = "lg15/res50_bin10"
RESOLUTION = 50

PER_CN2_TEST = tuple(f"{FAMILY}/test/cn2_{cn2:.1e}" for cn2 in CN2_GRID)
HELDOUT_TEST = (f"{FAMILY}/test/cn2_interp_only", f"{FAMILY}/test/cn2_extrap_only")


def get_config() -> DataConfig:
  """Build the 50x50 pilot-equipped study data configuration."""
  return DataConfig(
    dataset=f"{FAMILY}/train/all_cn2",
    val_dataset=f"{FAMILY}/val/all_cn2",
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
    workers=4,
    prefetch=4,
    memmap_dir=None,
  )

