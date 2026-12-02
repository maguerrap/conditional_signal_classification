"""Tests for data-parallel sharding.

Almost every run in this study uses one device, so the value of this module is entirely in what it
*refuses*.  A batch that does not divide across the devices is the interesting case: JAX will
happily pad it or drop the remainder, and either produces a multi-device run whose loss differs
from the single-device baseline by an amount that depends on how many cards were free.
"""

from __future__ import annotations

import pytest

from csc.parallel.mesh import MeshSpec, validate_batch_size


@pytest.mark.parametrize(
  ("batch_size", "devices"), [(256, 1), (256, 2), (256, 4), (256, 8), (12, 3), (1, 1)]
)
def test_batches_that_divide_are_accepted(batch_size: int, devices: int) -> None:
  validate_batch_size(batch_size, devices)


@pytest.mark.parametrize(("batch_size", "devices"), [(250, 4), (7, 2), (100, 8), (3, 2)])
def test_batches_that_do_not_divide_are_refused(batch_size: int, devices: int) -> None:
  """**Never rounded.**

  Padding changes the mean loss by a factor that depends on the device count; dropping the
  remainder shrinks the epoch.  Either way the four-device run stops reproducing the one-device
  run it is supposed to.
  """
  with pytest.raises(ValueError, match="does not divide"):
    validate_batch_size(batch_size, devices)


def test_the_error_suggests_a_batch_size_that_works() -> None:
  """The fix is arithmetic the person reading the error should not have to do."""
  with pytest.raises(ValueError) as info:
    validate_batch_size(250, 4)
  message = str(info.value)
  assert "248" in message and "252" in message


def test_the_error_names_the_field() -> None:
  with pytest.raises(ValueError, match=r"train\.batch_size"):
    MeshSpec(4).validate(250)


def test_per_device_batch_is_the_quotient() -> None:
  assert MeshSpec(4).per_device(256) == 64
  assert MeshSpec(1).per_device(32) == 32


def test_per_device_refuses_an_indivisible_batch() -> None:
  with pytest.raises(ValueError, match="does not divide"):
    MeshSpec(3).per_device(256)


@pytest.mark.parametrize("devices", [0, -1])
def test_a_mesh_needs_at_least_one_device(devices: int) -> None:
  with pytest.raises(ValueError, match="num_devices"):
    MeshSpec(devices)


def test_an_empty_batch_is_refused() -> None:
  with pytest.raises(ValueError, match="must be >= 1"):
    validate_batch_size(0, 1)


def test_sharding_a_batch_across_one_device_is_a_no_op() -> None:
  """The single-device path is the one every run in the study takes."""
  import jax
  import jax.numpy as jnp

  from csc.parallel.mesh import make_mesh, shard_batch

  mesh = make_mesh(jax.devices()[:1])
  batch = {"x": jnp.zeros((8, 4)), "y": jnp.zeros((8,), jnp.int32)}
  sharded = shard_batch(batch, mesh)

  assert sharded["x"].shape == (8, 4)
  assert sharded["y"].shape == (8,)


def test_sharding_refuses_a_batch_that_does_not_divide() -> None:
  import jax
  import jax.numpy as jnp

  from csc.parallel.mesh import make_mesh, shard_batch

  devices = jax.devices()
  if len(devices) < 2:
    pytest.skip("needs more than one device")
  mesh = make_mesh(devices[:2])
  with pytest.raises(ValueError, match="does not divide"):
    shard_batch({"x": jnp.zeros((7, 4))}, mesh)


def test_a_mesh_needs_devices() -> None:
  from csc.parallel.mesh import make_mesh

  with pytest.raises(ValueError, match="no devices"):
    make_mesh([])
