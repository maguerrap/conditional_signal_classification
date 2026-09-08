"""The study dataset: 500x500 unbinned fields over all thirteen turbulence levels.

This is the real thing, and the configuration everything else is a rehearsal for.  Generate it
with::

    GPUS=0-15 scripts/generate_dataset.sh study 200 50 50 data/v2/study

which writes 39 shards -- one per ``(split, Cn2)`` -- at 117 GB and 58,500 field solves.  No pilot
beams: the conditioning this study uses draws its references from other samples at the same Cn2,
and those are already in the shard.

**Read this before training on it.**  A 500x500 complex frame is 2 MB, and deriving the intensity
and area-averaging it to the network's resolution costs about 0.8 ms per sample -- so a run that
coarsens on the fly is loader-bound long before the GPU is busy.  Pack the observable once, at the
resolution the model will actually see, and point ``memmap_dir`` at it::

    python scripts/pack_memmap.py \
        --manifest data/v2/study/manifest.json \
        --dataset lg15/res500_bin1/train/all_cn2 \
        --resolution 100 --out data/packs/study_train_100

A packed 100px float16 frame reads in about 0.001 ms, and the pack is one file, so concurrent jobs
share a single resident copy through the page cache instead of each paging its own.  The shards
stay the source of truth -- full resolution, phase intact -- and a different training resolution is
a repack rather than a regeneration.

``scripts/bench_pipeline.py`` measures which of the two you are getting::

    python scripts/bench_pipeline.py --config configs/experiments/study_cnn.py \
        --manifest data/v2/study/manifest.json --variants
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


from csc.data.registry import DatasetSpec, register_dataset

for _split in ("train", "val", "test"):
  register_dataset(
    DatasetSpec(
      name=f"study500/{_split}/all_cn2",
      split=_split,
      resolution=RESOLUTION,
      sensor_pool=1,
      description=f"Every turbulence level, {_split} split (study500 alias).",
    )
  )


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
    workers=8,
    prefetch=4,
    # Set to a pack directory -- on the command line with
    # ``--cfg.data.memmap_dir=data/packs/study_train_100``, or in a derived config -- to read the
    # packed observable instead of the shards.  ``None`` reads the shards and coarsens per sample.
    memmap_dir=None,
  )
