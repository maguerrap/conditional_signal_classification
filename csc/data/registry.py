"""Named datasets: a stable label for a filtered view of the manifest.

A config says ``"lg15/res100_bin5/train/all_cn2"`` rather than listing thirteen file paths, which
is what the legacy training scripts did -- and what made changing the data mean editing four
scripts in sync.  The name is recorded in every run's config, so "which data was this?" is
answerable from the run directory alone.

The naming convention is ``family/resolution_sensor/split/selection``:

* ``lg15`` -- 15 symbol classes from 4 Laguerre-Gaussian modes,
* ``res100_bin5`` -- 100px arrays from a 5x5-binned sensor.  Two separate facts: the binning
  destroys information and is part of the dataset's physical identity, the resolution is what the
  network receives,
* ``train`` / ``val`` / ``test``,
* ``all_cn2``, ``cn2_grid``, or a held-out selection.

The held-out selections are the experiment the legacy study never ran: models trained on all
thirteen turbulence levels and tested on the same thirteen cannot show that a *conditional* model
adapts to a channel it has not seen.
"""

from __future__ import annotations

import dataclasses

from csc import cn2 as _cn2
from csc.data.manifest import DatasetManifest, ShardSpec
from csc.registry import DATASETS

__all__ = ["DatasetSpec", "register_dataset", "resolve_dataset"]

# Re-exported so the registry stays the one place a caller has to look, while :mod:`csc.cn2`
# stays the one place the values are written down.
CN2_GRID = _cn2.CN2_GRID
HELDOUT_INTERP = _cn2.HELDOUT_INTERP
HELDOUT_EXTRAP = _cn2.HELDOUT_EXTRAP
heldout_sets = _cn2.heldout_sets


@dataclasses.dataclass(frozen=True)
class DatasetSpec:
  """A named, filtered view of a manifest."""

  name: str
  split: str
  resolution: int | None = None
  sensor_pool: int | None = None
  only_cn2: tuple[float, ...] | None = None
  exclude_cn2: tuple[float, ...] = ()
  require_pilots: bool = False
  description: str = ""

  def resolve(self, manifest: DatasetManifest) -> tuple[ShardSpec, ...]:
    """The shards this name selects, in a deterministic order.

    Raises when nothing matches: an empty dataset would otherwise surface much later as a
    confusing zero-length pipeline.
    """
    shards = manifest.filter(
      split=self.split,
      resolution=self.resolution,
      sensor_pool=self.sensor_pool,
      cn2=self.only_cn2,
      exclude_cn2=self.exclude_cn2,
      require_pilots=self.require_pilots,
    )
    if not shards:
      available = sorted({(s.split, s.resolution, s.sensor_pool) for s in manifest.shards})
      raise ValueError(
        f"dataset {self.name!r} matched no shards in the manifest. It wants "
        f"split={self.split!r}, resolution={self.resolution}, "
        f"sensor_pool={self.sensor_pool}"
        + (", pilots" if self.require_pilots else "")
        + f". The manifest holds (split, resolution, sensor_pool): {available}"
      )
    return shards


def register_dataset(spec: DatasetSpec) -> DatasetSpec:
  """Add a named dataset to the global registry."""
  DATASETS.add(spec.name, spec)
  return spec


def resolve_dataset(name: str, manifest: DatasetManifest) -> tuple[ShardSpec, ...]:
  """Look up a named dataset and resolve it against a manifest."""
  spec = DATASETS.get(name)
  assert isinstance(spec, DatasetSpec)
  return spec.resolve(manifest)


def _register_family(resolution: int, sensor_pool: int) -> None:
  """Register the standard set of views for one (resolution, sensor) combination."""
  prefix = f"lg15/res{resolution}_bin{sensor_pool}"
  common = dict(resolution=resolution, sensor_pool=sensor_pool)

  for split in ("train", "val", "test"):
    register_dataset(
      DatasetSpec(
        name=f"{prefix}/{split}/all_cn2",
        split=split,
        description=f"Every turbulence level, {split} split.",
        **common,
      )
    )

  register_dataset(
    DatasetSpec(
      name=f"{prefix}/test/cn2_grid",
      split="test",
      description="The full turbulence grid, one shard per level: the accuracy-vs-Cn2 curve.",
      **common,
    )
  )

  # The generalisation study: train without three interior levels, then score on exactly those.
  interpolation, extrapolation = heldout_sets()
  for split in ("train", "val"):
    register_dataset(
      DatasetSpec(
        name=f"{prefix}/{split}/cn2_interp_holdout",
        split=split,
        exclude_cn2=interpolation,
        description="Training data with interior turbulence levels withheld.",
        **common,
      )
    )
  register_dataset(
    DatasetSpec(
      name=f"{prefix}/test/cn2_interp_only",
      split="test",
      only_cn2=interpolation,
      description=(
        "Only the withheld interior levels. Tests whether a conditional model adapts to a "
        "channel strength it never trained on -- the experiment the original study never "
        "ran."
      ),
      **common,
    )
  )

  # Extrapolation: train only on the weaker half, then score on the strongest levels.
  for split in ("train", "val"):
    register_dataset(
      DatasetSpec(
        name=f"{prefix}/{split}/cn2_extrap_holdout",
        split=split,
        exclude_cn2=extrapolation,
        description="Training data with the strongest turbulence levels withheld.",
        **common,
      )
    )
  register_dataset(
    DatasetSpec(
      name=f"{prefix}/test/cn2_extrap_only",
      split="test",
      only_cn2=extrapolation,
      description=(
        "Only the strongest levels, never seen in training. The harder generalisation "
        "question, and the one a deployed receiver actually faces."
      ),
      **common,
    )
  )

  # One test dataset per turbulence level.  ``cn2_grid`` mixes them, which reports the average
  # over the grid -- the one number the study is not about.  The whole question is how accuracy
  # falls as the channel worsens, and that curve does not exist unless the levels are scored
  # apart.  Named by the level so a results table sorts sensibly.
  for level in CN2_GRID:
    register_dataset(
      DatasetSpec(
        name=f"{prefix}/test/cn2_{level:.1e}",
        split="test",
        only_cn2=(level,),
        description=f"Test split at Cn2={level:.1e}.",
        **common,
      )
    )

  # Same-realization conditioning needs pilots, so it gets its own view that refuses shards
  # without them rather than failing later inside the sampler.
  register_dataset(
    DatasetSpec(
      name=f"{prefix}/train/all_cn2_with_pilots",
      split="train",
      require_pilots=True,
      description="Training shards carrying pilot beams, for same-realization conditioning.",
      **common,
    )
  )


for _resolution, _pool in ((500, 1), (250, 2), (100, 5), (50, 10)):
  _register_family(_resolution, _pool)
