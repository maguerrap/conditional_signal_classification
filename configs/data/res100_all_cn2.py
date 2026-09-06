"""Training data at 100x100, mixing every turbulence level.

The 5x sensor binning is physical -- it models a coarser detector and destroys information -- while
the 100px array resolution is what the network receives.  Those are two different things and the
registry tracks them separately; conflating them is what let the previous pipeline run 500x500
arrays that carried only 100x100 of information.
"""

from csc.configs.data import AugmentConfig, DataConfig, MixtureConfig, NormaliseConfig


def get_config() -> DataConfig:
  """Build the data configuration.

  Returns:
    A config reading the 100x100 mixture over every turbulence level.
  """
  return DataConfig(
    dataset="lg15/res100_bin5/train/all_cn2",
    val_dataset="lg15/res100_bin5/val/all_cn2",
    array_resolution=100,
    observable="intensity",
    normalise=NormaliseConfig(kind="dataset_zscore"),
    mixture=MixtureConfig(kind="concat"),
    augment=AugmentConfig(
      # Group A: observation-frame transforms, exactly label-preserving.
      roll_deg=(-5.0, 5.0),
      shift_px=(-3.0, 3.0),
      # Group C: detector physics.
      shot_noise_photons=1e6,
      read_sigma=0.02,
    ),
    # One random class per realization decorrelates symbols from channels and gives far more
    # unique epochs than enumerating all 15 every time.
    sampling="uniform_class",
    workers=8,
    prefetch=4,
  )
