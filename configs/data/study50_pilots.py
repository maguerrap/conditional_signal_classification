"""The 50x50 binned anti-aliased study dataset (`study50_pilots_hrmix`) with 4 basis-mode pilots.

Uses mixed-resolution paraxial propagation with identical 1 mm detector pixels (50x50 grid):
  - ``C_n^2 < 2.5e-8 m^-2/3``: 500x500x100 solver grid (``dx = 0.10 mm``, ``sensor_pool = 10``)
  - ``C_n^2 >= 2.5e-8 m^-2/3``: 1000x1000x100 solver grid (``dx = 0.05 mm``, ``sensor_pool = 20``)
and ``n_pilots = 4`` LG basis modes propagated through each sample's own 3D refractive-index
realization. Pass ``--manifest data/v2/study50_pilots_hrmix/manifest.json`` to train/eval CLIs.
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

