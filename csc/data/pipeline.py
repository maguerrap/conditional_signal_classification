"""Assembling a grain pipeline from a config.

The order of operations is a physical argument, not an arbitrary convention:

1. **read** the complex field,
2. **attach references** (still complex, so they get the same observable treatment),
3. **observable** -- intensity, amplitude or complex channels,
4. **resize** to the sensor's pixel pitch,
5. **augment** -- frame transforms then detector noise, at the sensor's own resolution because that
   is where the detector is,
6. **normalise** with statistics computed at that same resolution,
7. **assemble** into the flat arrays grain batches.

Putting the noise before the resize would let area-averaging suppress it, understating the noise
the model has to cope with; normalising with full-resolution statistics after averaging would
overstate the standard deviation, because averaging reduces variance.

The resulting iterator is **deterministic and checkpointable**.  Resuming a run replays the exact
sample order, which is what makes "train 200 steps" and "train 100, checkpoint, resume, train 100"
produce the same model.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import grain

from csc.configs.data import DataConfig
from csc.configs.model import ConditioningConfig
from csc.data.augment import Augment
from csc.data.conditioning import SampleConditioning, attach_conditioning
from csc.data.manifest import DatasetManifest, ShardSpec
from csc.data.sources import HDF5ShardSource
from csc.data.stats import NormalisationStats, compute_stats
from csc.data.transforms import (
  Example,
  Normalise,
  ReduceReferences,
  Resize,
  StackIntoBatch,
  ToArrays,
  ToObservable,
)

__all__ = ["PipelineSpec", "build_pipeline", "build_source"]


def build_source(
  manifest: DatasetManifest,
  shards: list[ShardSpec] | tuple[ShardSpec, ...],
  *,
  conditioning: ConditioningConfig | None = None,
  memmap_dir: str | Path | None = None,
  dataset: str | None = None,
):
  """One source over the selected shards.

  Args:
    manifest: the manifest the shards came from; supplies the root the paths resolve against.
    shards: the selected shards, in flat-index order.
    conditioning: the model's conditioning settings, which decide whether pilots are needed.
    memmap_dir: read a packed memmap instead of the shards.  The pack holds the observable at
      the resolution it was packed for, so the pipeline skips deriving and resizing it.
    dataset: the registered view being read, checked against the one the pack was built from.

  Returns:
    A :class:`~csc.data.sources.HDF5ShardSource`, or a
    :class:`~csc.data.sources.MemmapShardSource` when ``memmap_dir`` is given.

  Raises:
    ValueError: if a pack is requested for a scope that needs pilot beams, which a pack does
      not store.
  """
  needs_pilots = bool(
    conditioning
    and conditioning.needs_reference_images
    and conditioning.scope == "same_realization"
  )
  if memmap_dir is not None:
    if needs_pilots:
      raise ValueError(
        "scope='same_realization' requires pilot beams, which a memmap pack does not store"
      )
    from csc.data.memmap import MemmapPack
    from csc.data.sources import MemmapShardSource

    return MemmapShardSource(
      tuple(shards), MemmapPack(memmap_dir), root=manifest.root, dataset=dataset
    )
  return HDF5ShardSource.from_manifest(manifest, shards, load_pilots=needs_pilots)


@dataclasses.dataclass(frozen=True)
class PipelineSpec:
  """A built pipeline plus the facts about it the trainer needs.

  ``steps_per_epoch`` and ``resolution`` are here because the trainer needs them *before* it
  pulls a batch: the learning-rate schedule is defined over the total step count, and the model's
  resolution validation happens against the data it will actually receive.
  """

  dataset: grain.IterDataset
  source: Any
  num_samples: int
  steps_per_epoch: int
  resolution: int
  num_classes: int
  input_channels: int
  stats: NormalisationStats | None
  has_conditioning: bool
  k_max: int
  shards: tuple[ShardSpec, ...]

  def __iter__(self):
    return iter(self.dataset)

  @property
  def cn2_values(self) -> tuple[float, ...]:
    return tuple(sorted({s.cn2 for s in self.shards}))


def _mix(
  manifest: DatasetManifest,
  shards: tuple[ShardSpec, ...],
  config: DataConfig,
  conditioning: ConditioningConfig | None,
) -> tuple[grain.MapDataset, Any]:
  """Build the mixed dataset and the source that backs it.

  ``concat`` puts every shard behind one source with a flat index, so each sample is seen exactly
  once per epoch and the mixture is proportional to shard size.  ``weighted`` builds one dataset
  per shard and lets grain sample between them -- which is how a study over-samples the strong
  turbulence regimes where the models actually differ.
  """
  source = build_source(manifest, shards, conditioning=conditioning, memmap_dir=config.memmap_dir)

  if config.mixture.kind == "concat":
    return grain.MapDataset.source(source), source

  weights = config.mixture.resolve_weights(len(shards))
  per_shard = []
  for shard_id in range(len(shards)):
    start, end = source.index.shard_slice(shard_id)
    per_shard.append(grain.MapDataset.source(source).slice(slice(start, end)))
  return grain.MapDataset.mix(per_shard, weights=list(weights or [])), source


def _ensure_absl_flags_parsed() -> None:
  """Let grain read its own ``absl`` flags when the program does not use ``absl``.

  Grain reads ``--grain_enable_multiprocess_worker_profiling`` when it spawns workers, and
  ``absl`` raises ``UnparsedFlagAccessError`` for any flag read before a command line has been
  parsed.  Our entrypoints use ``argparse``, so absl's flags are never parsed and never will be:
  without this, ``--workers`` above zero fails at the first batch with an error that names a
  profiling flag nobody set.

  ``mark_as_parsed`` is absl's documented answer for a program that is not an absl program.  It
  binds every flag to its default, which is what we want -- we pass grain's options explicitly.
  """
  from absl import flags

  if not flags.FLAGS.is_parsed():
    flags.FLAGS.mark_as_parsed()


def build_pipeline(
  config: DataConfig,
  *,
  manifest: DatasetManifest,
  shards: tuple[ShardSpec, ...],
  conditioning: ConditioningConfig | None = None,
  seed: int = 0,
  batch_size: int = 32,
  training: bool = True,
  num_epochs: int | None = None,
  stats: NormalisationStats | None = None,
  compute_stats_if_missing: bool = True,
  device: Any | None = None,
) -> PipelineSpec:
  """Build the input pipeline described by ``config``.

  Args:
      config: what to read and how to transform it.
      manifest: the dataset index.
      shards: the shards this pipeline covers, already filtered.
      conditioning: the model's conditioning config.  The pipeline reads its reference
          requirements from the model rather than duplicating them, so the two cannot disagree.
      seed: root seed.  Shuffling, conditioning selection and augmentation all derive from it, so
          one seed reproduces the entire stream.
      batch_size: global batch size.
      training: enables shuffling, per-example K sampling and augmentation.
      num_epochs: repeat count.  ``None`` repeats indefinitely when training, once otherwise.
      stats: normalisation statistics.  Computed from this pipeline's shards if absent, which is
          correct only for the training split -- pass the training statistics explicitly for
          validation and test.
      device: where to stage batches.  ``None`` leaves them on the host, which is what the
          offline tooling wants; a JAX device or sharding enables the double-buffered transfer.
  """
  if not shards:
    raise ValueError("the pipeline needs at least one shard; the filter matched nothing")

  dataset, source = _mix(manifest, shards, config, conditioning)
  resolution = config.array_resolution or source.resolution
  wants_conditioning = bool(conditioning and conditioning.needs_reference_images)

  if stats is None and config.normalise.needs_dataset_statistics and compute_stats_if_missing:
    stats = compute_stats(source, observable=config.observable, resolution=resolution, seed=seed)
  if config.normalise.mean is not None:
    stats = NormalisationStats(
      mean=config.normalise.mean,
      std=config.normalise.std,  # type: ignore[arg-type]
      n_samples=0,
      observable=config.observable,
      resolution=resolution,
    )

  dataset = dataset.seed(seed)
  if config.shuffle and training:
    dataset = dataset.shuffle(seed=seed)
  repeats = num_epochs if num_epochs is not None else (None if training else 1)
  if repeats != 1:
    dataset = dataset.repeat(repeats)

  # A pack stores the observable, already coarsened.  Deriving it again would square an
  # intensity, and resizing again would coarsen a second time.
  prepacked = getattr(source, "observable", None) is not None

  # A pack fixes the geometry, so ``array_resolution`` cannot also decide it.  Left unchecked the
  # model would be built for one size and fed another, which a globally-pooled convnet accepts
  # without complaint.
  if prepacked and config.array_resolution not in (None, source.resolution):
    raise ValueError(
      f"data.array_resolution={config.array_resolution} but the pack at {config.memmap_dir} "
      f"holds {source.resolution}px frames, and a pack is not resized on load. Pack at "
      f"{config.array_resolution}px (scripts/pack_memmap.py --resolution "
      f"{config.array_resolution}), or set array_resolution to {source.resolution}."
    )

  # --- observable, with references attached first so they get the same treatment -------------
  if wants_conditioning:
    sampler = SampleConditioning(
      source=source,
      config=conditioning,  # type: ignore[arg-type]
      observable=None if prepacked else config.observable,
      training=training,
    )
    dataset = dataset.random_map(attach_conditioning(sampler), seed=seed + 1)
  else:
    # ``None`` still builds the Example -- it only skips deriving an observable the packed
    # source has already stored.
    dataset = dataset.map(ToObservable(None if prepacked else config.observable))

  # --- sensor pitch, then the detector, then the fixed mapping to network units --------------
  if not prepacked:
    dataset = dataset.map(Resize(resolution if resolution != source.resolution else None))
  if (training or config.eval_detector_noise) and not config.augment.is_identity:
    dataset = dataset.random_map(Augment(config.augment), seed=seed + 2)

  # The references drop to their own grid only after the frame transform and the detector noise:
  # they come off the same camera as the symbol, so they share its pointing and its pixel pitch.
  # This is a statement about what the encoder needs, and it is what keeps a conditional model at
  # 500px inside a card.
  if conditioning is not None and conditioning.reference_resolution is not None:
    dataset = dataset.map(ReduceReferences(conditioning.reference_resolution))
  dataset = dataset.map(
    Normalise(
      config.normalise,
      mean=stats.mean if stats else 0.0,
      std=stats.std if stats else 1.0,
    )
  )
  dataset = dataset.map(
    ToArrays(
      include_conditioning=wants_conditioning,
      k_max=conditioning.k_max if conditioning else 1,
    )
  )

  num_samples = len(source)
  drop = config.drop_remainder and training
  steps_per_epoch = num_samples // batch_size if drop else -(-num_samples // batch_size)

  # Grain does the collation, straight into the model's own input container.  Handing it the
  # batch function is what lets the training loop read `for batch in iterator` with nothing in
  # between: no dict to unpack, no per-step conversion on the critical path.
  batched = dataset.batch(
    batch_size,
    drop_remainder=drop,
    batch_fn=StackIntoBatch(share_pool=bool(conditioning and conditioning.share_pool_within_batch)),
  ).to_iter_dataset(
    grain.ReadOptions(num_threads=4, prefetch_buffer_size=max(config.prefetch * 2, 4))
  )

  import os

  workers = (
    int(os.environ.get("CSC_GRAIN_WORKERS", str(config.workers))) if training else config.workers
  )
  if workers > 0:
    # Reading, augmenting and collating run in worker processes, overlapped with compute.
    _ensure_absl_flags_parsed()
    batched = batched.mp_prefetch(grain.MultiprocessingOptions(num_workers=workers))
  elif config.prefetch > 0:
    # No worker processes, but still run the host work a few batches ahead of the step.
    batched = grain.experimental.ThreadPrefetchIterDataset(
      batched, prefetch_buffer_size=config.prefetch
    )

  if config.device_prefetch > 0 and device is not None:
    # Double-buffered host-to-device transfer.  Without it the copy sits on the critical path,
    # rather than on the critical path as a per-step `jnp.array(...)` conversion would be.
    batched = grain.experimental.device_put(
      batched, device, device_buffer_size=config.device_prefetch
    )

  return PipelineSpec(
    dataset=batched,
    source=source,
    num_samples=num_samples,
    steps_per_epoch=max(steps_per_epoch, 1),
    resolution=resolution,
    num_classes=source.num_classes,
    input_channels=config.input_channels,
    stats=stats,
    has_conditioning=wants_conditioning,
    k_max=conditioning.k_max if wants_conditioning else 0,
    shards=tuple(shards),
  )


def iterator_state(iterator: Any) -> dict:
  """Snapshot a grain iterator so a run can resume exactly where it stopped."""
  return iterator.get_state()


def restore_iterator(iterator: Any, state: dict) -> Any:
  """Restore a snapshot taken by :func:`iterator_state`."""
  iterator.set_state(state)
  return iterator


# Re-exported so callers can build a bare Example without importing two modules.
__all__ += ["Example", "iterator_state", "restore_iterator"]
