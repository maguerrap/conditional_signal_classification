"""Turbulence media.

**The volume is built once per solve.**  The original generator handed the solver a ``delta_n_fn``
that called ``random_medium_spectral`` on every invocation -- and the solver calls it once per
z-step, so a 100-step propagation generated the whole ``(nx, ny, nz)`` volume 100 times and kept
one slice from each.  The solver already supports the right thing: ``solve(..., medium=volume)``
forwards the volume as the second argument of ``delta_n_fn``, which reduces that function to an
index into an array that was built once.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import jax.numpy as jnp
import jax.random as jr

__all__ = ["TurbulenceConfig", "build_volume", "make_delta_n_fn"]


@dataclasses.dataclass(frozen=True)
class TurbulenceConfig:
  """Turbulence spectrum parameters.  Defaults are the tank-experiment estimates.

  Attributes:
    L0: outer scale, metres -- roughly the size of the tank.
    l0: inner scale, metres -- roughly the discretisation scale.
  """

  L0: float = 2e-2
  l0: float = 1e-3

  def __post_init__(self) -> None:
    """Check that the scales are ordered.

    Raises:
      ValueError: unless ``0 < l0 < L0``.
    """
    if not 0 < self.l0 < self.L0:
      raise ValueError(f"need 0 < l0 < L0, got l0={self.l0}, L0={self.L0}")


def build_volume(sim_config, cn2: float, turbulence: TurbulenceConfig, seed: int) -> jnp.ndarray:
  """The refractive-index perturbation volume ``(nx, ny, nz)`` for one medium realization.

  One call per solve.  ``seed`` comes from :func:`csc.generate.seeds.derive_seed`, so it is a
  property of ``(split, cn2, realization, class)`` rather than of the order shards were
  written.

  Args:
    sim_config: the solver's grid.
    cn2: turbulence structure constant, ``m^-2/3``.
    turbulence: outer and inner scales of the spectrum.
    seed: the medium seed for this sample.

  Returns:
    ``(nx, ny, nz)`` real perturbation, one plane per propagation step.
  """
  from paraxial_wave_solver.src.utils import random_medium_spectral

  return random_medium_spectral(
    sim_config,
    Cn2=cn2,
    L0=turbulence.L0,
    l0=turbulence.l0,
    key=jr.PRNGKey(jnp.asarray(seed, dtype=jnp.uint32)),
  )


def make_delta_n_fn(dz: float, nz: int) -> Callable:
  """The ``delta_n_fn`` the solver calls at each step: an index into the prebuilt volume.

  The volume arrives as the ``medium`` argument, so this closes over only the grid spacing and
  does no work.  That is the whole fix -- the function the solver calls must be cheap, because
  it is called ``nz`` times per sample.

  Args:
    dz: longitudinal step, metres, used to turn ``z`` into a plane index.
    nz: number of planes, so the index can be clipped at the far end.

  Returns:
    A ``(z, medium) -> (nx, ny)`` callable.
  """

  def delta_n_fn(z, medium):
    """Look up the plane spanning ``z`` without half-integer rounding ambiguity.

    The second-order Strang split-step solver evaluates the medium at step midpoints
    ``z = (m + 0.5) * dz``, which sit directly on the tie boundary of ``jnp.round``
    and cause IEEE-754 float32 round-to-even to skip odd planes and double-visit even
    ones. Using ``jnp.floor(z / dz + 1e-4)`` maps every midpoint ``m + 0.5`` bijectively
    to plane ``m`` with a ~0.5-step margin on both sides, while also guarding exact node
    lookups ``z = m * dz`` against tiny float32 division underflow (``m - 1e-6``).

    Args:
      z: propagation distance, metres.
      medium: the ``(nx, ny, nz)`` volume for this sample.

    Returns:
      ``(nx, ny)`` perturbation at that plane.
    """
    index = jnp.clip(jnp.floor(z / dz + 1e-4).astype(jnp.int32), 0, nz - 1)
    return medium[:, :, index]

  return delta_n_fn
