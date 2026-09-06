"""The study dataset: 500x500 unbinned fields over all thirteen turbulence levels.

This is the real thing, and the configuration everything else is a rehearsal for.  Generate it
with::

    GPUS=0-15 scripts/generate_dataset.sh study 200 50 50 data/v2/study

which writes 39 shards -- one per ``(split, Cn2)`` -- at 117 GB and 58,500 field solves.  No pilot
beams: the conditioning this study uses draws its references from other samples at the same Cn2,
and those are already in the shard.

**Two settings here exist because of the size.**  ``use_memmap`` makes concurrent jobs on one host
share a single resident copy of the packed observable instead of each paging its own; ``workers=4``
rather than eight because each sample is 25x the pixels of the 100px family, so fewer workers each
doing more keeps the page cache from thrashing.  Pack the memmap once, after generating::

    python scripts/pack_memmap.py --manifest data/v2/study/manifest.json
"""

from csc.cn2 import CN2_GRID
from csc.configs.data import AugmentConfig, DataConfig, MixtureConfig, NormaliseConfig

#: What the study generates: the native solver grid, no detector binning, so the stored field keeps
#: its phase.  ``lg15/res500_bin1`` is the registry family that matches, and the binning is part of
#: the name because it is part of the dataset's identity rather than a preprocessing choice.
FAMILY = "lg15/res500_bin1"
RESOLUTION = 500

#: One evaluation dataset per turbulence level.  Scoring the mixed dataset reports the average over
#: the grid, which is the one number the study is not about -- the question is how accuracy falls as
#: the channel worsens, and that is invisible unless the levels are scored apart.
PER_CN2_TEST = tuple(f"{FAMILY}/test/cn2_{cn2:.1e}" for cn2 in CN2_GRID)

#: The generalisation datasets, for the experiments that train on a subset of the grid.  Interior
#: levels for interpolation, the strongest two for extrapolation.
HELDOUT_TEST = (f"{FAMILY}/test/cn2_interp_only", f"{FAMILY}/test/cn2_extrap_only")


def get_config() -> DataConfig:
  """Build the data configuration.

  Returns:
    A config reading the unbinned 500x500 mixture over every turbulence level.
  """
  return DataConfig(
    dataset=f"{FAMILY}/train/all_cn2",
    val_dataset=f"{FAMILY}/val/all_cn2",
    array_resolution=RESOLUTION,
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
    # unique epochs than enumerating all fifteen every time.
    sampling="uniform_class",
    workers=4,
    prefetch=4,
    use_memmap=True,
  )
