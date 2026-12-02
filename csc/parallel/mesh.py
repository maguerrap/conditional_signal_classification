"""Data-parallel sharding across the devices one job was given.

Most of this study's models fit comfortably on one card, so the default is one job per device and
this module is unused.  It earns its place for the two cases where that breaks down: a ViT at
500x500, and the sweep's tail, where four idle cards are better spent making the last job finish
four times sooner than sitting empty.

Only **data parallelism**.  The parameters are replicated and the batch is split; nothing here
shards a weight matrix.  That is the right trade at this scale -- the largest model in the study is
a few million parameters, so replication costs nothing and tensor parallelism would buy complexity
in exchange for an all-reduce the model does not need.

**Divisibility is checked, never rounded.**  A batch that does not divide evenly across devices is
an error rather than a silent reshape: JAX would either pad, changing the loss by a fraction that
depends on the device count, or drop the remainder, quietly shrinking the epoch.  Both produce runs
that differ from the single-device baseline for reasons nobody would look for.
"""

from __future__ import annotations

import dataclasses

import numpy as np

__all__ = ["MeshSpec", "make_mesh", "shard_batch", "validate_batch_size"]

#: The name of the batch axis.  One string, used by the mesh and by every sharding built from it.
DATA_AXIS = "data"


@dataclasses.dataclass(frozen=True)
class MeshSpec:
  """How many devices a job spans, and what that requires of the batch."""

  num_devices: int

  def __post_init__(self) -> None:
    if self.num_devices < 1:
      raise ValueError(f"num_devices must be >= 1, got {self.num_devices}")

  def validate(self, batch_size: int, *, name: str = "train.batch_size") -> None:
    validate_batch_size(batch_size, self.num_devices, name=name)

  def per_device(self, batch_size: int) -> int:
    self.validate(batch_size)
    return batch_size // self.num_devices


def validate_batch_size(batch_size: int, num_devices: int, *, name: str = "batch_size") -> None:
  """Refuse a batch that does not divide evenly across the devices.

  The alternatives are worse than an error.  Padding changes the mean loss by a factor that
  depends on how many cards happened to be free; dropping the remainder shrinks the epoch.  Either
  way the four-device run stops being comparable with the one-device run it is meant to reproduce.
  """
  if batch_size < 1:
    raise ValueError(f"{name} must be >= 1, got {batch_size}")
  if num_devices < 1:
    raise ValueError(f"num_devices must be >= 1, got {num_devices}")
  if batch_size % num_devices:
    raise ValueError(
      f"{name}={batch_size} does not divide across {num_devices} devices "
      f"({batch_size / num_devices:.2f} per device). Choose a multiple of {num_devices} -- "
      f"{(batch_size // num_devices) * num_devices} or "
      f"{(batch_size // num_devices + 1) * num_devices}."
    )


def make_mesh(devices=None):
  """A one-dimensional mesh over ``devices``, or over every device this process can see."""
  import jax
  from jax.sharding import Mesh

  devices = list(jax.devices()) if devices is None else list(devices)
  if not devices:
    raise ValueError("no devices to build a mesh over")
  return Mesh(np.asarray(devices).reshape(len(devices)), (DATA_AXIS,))


def shard_batch(batch, mesh):
  """Split every leading axis of ``batch`` across the mesh's data axis.

  Parameters stay replicated -- they are not touched here -- so this is the only place the batch
  and the model disagree about layout, and it is one line.
  """
  import jax
  from jax.sharding import NamedSharding, PartitionSpec

  sharding = NamedSharding(mesh, PartitionSpec(DATA_AXIS))
  leaves = jax.tree_util.tree_leaves(batch)
  if leaves:
    validate_batch_size(int(leaves[0].shape[0]), mesh.size, name="batch")
  return jax.tree_util.tree_map(lambda x: jax.device_put(x, sharding), batch)
