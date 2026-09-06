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

from csc.data.manifest import DatasetManifest, ShardSpec
from csc.registry import DATASETS

__all__ = ["DatasetSpec", "register_dataset", "resolve_dataset"]

#: The turbulence grid the study uses, ascending.  Recovered from the generation script.
CN2_GRID: tuple[float, ...] = (
  4.4e-10,
  6e-10,
  8e-10,
  1e-9,
  3e-9,
  4.4e-9,
  6e-9,
  8e-9,
  1e-8,
  3e-8,
  4.4e-8,
  6e-8,
  8e-8,
)

#: Interior levels withheld from training, for the interpolation study.  Chosen as interior points
#: so the model has to interpolate between regimes it has seen rather than extrapolate past them.
HELDOUT_INTERP: tuple[float, ...] = (1e-9, 8e-9, 6e-8)

#: The strongest levels, withheld for the *extrapolation* study.  A harder and more honest question
#: than interpolation: a deployed receiver meets weather it was not trained on, and it meets it at
#: the top of the range rather than in a convenient gap.  Conditioning is supposed to help most
#: here -- the reference beams measure the channel directly, so a conditional model has evidence
#: about a regime it has never seen, while an unconditional one has only its priors.
HELDOUT_EXTRAP: tuple[float, ...] = (6e-8, 8e-8)

#: The two studies must not share a held-out level, or "generalises to unseen turbulence" would mix
#: two different claims in one number.  ``6e-8`` appears in both above, so the interpolation study
#: excludes it from its own held-out set when the extrapolation study is in play; see
#: :func:`heldout_sets` for the resolved, disjoint version.


def heldout_sets() -> tuple[tuple[float, ...], tuple[float, ...]]:
  """The interpolation and extrapolation held-out levels, made disjoint.

  Returns ``(interpolation, extrapolation)``.  Extrapolation keeps the strongest levels because
  that is what defines it; interpolation gives up any level it would otherwise share, since an
  interior gap has many candidates and the top of the range has only one.
  """
  extrapolation = HELDOUT_EXTRAP
  interpolation = tuple(c for c in HELDOUT_INTERP if c not in extrapolation)
  return interpolation, extrapolation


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
