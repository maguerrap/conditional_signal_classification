"""Analytic Laguerre-Gaussian modes.

These formulae *are* the definition of the dataset, so they are written out literally rather than
factored for elegance: a rewrite that shifted a Gouy phase or a normalisation would produce a
different problem while every test still passed.

The interface is built for reuse -- :func:`mode_basis` constructs the whole basis once per shard,
because it does not depend on the medium and rebuilding it per sample is the difference between a
generator that finishes and one that does not.
"""

from __future__ import annotations

import dataclasses
from math import factorial

import jax.numpy as jnp
from scipy.special import genlaguerre

__all__ = ["MODES", "BeamConfig", "lg_mode", "mode_basis", "superpose"]

#: The four transmitted modes as ``(p, l)`` pairs, in the order the class bits index them.
MODES: tuple[tuple[int, int], ...] = ((0, 1), (1, 4), (0, -6), (1, 9))


@dataclasses.dataclass(frozen=True)
class BeamConfig:
  """Transmitter optics.  Defaults are the study's values.

  Attributes:
    w0: beam waist, metres.
    power: total optical power per mode, watts.
  """

  w0: float = 3.0e-3
  power: float = 2.0e-3

  def __post_init__(self) -> None:
    """Check that the optics are physical.

    Raises:
      ValueError: if the waist or the power is not positive.
    """
    if self.w0 <= 0:
      raise ValueError(f"w0 must be positive, got {self.w0}")
    if self.power <= 0:
      raise ValueError(f"power must be positive, got {self.power}")


def lg_mode(sim_config, beam: BeamConfig, p: int, l: int, z: float = 0.0) -> jnp.ndarray:
  """The analytic ``LG_{p,l}`` field on the simulation grid at propagation distance ``z``.

  ``l`` is named for the physics (azimuthal index) rather than for the linter.

  Args:
    sim_config: the solver's grid, which supplies the transverse coordinates and ``k0``.
    beam: waist and power of the transmitter.
    p: radial index.
    l: azimuthal index; its sign sets the handedness of the phase winding.
    z: propagation distance, metres.  Zero is the transmitter plane.

  Returns:
    ``(nx, ny)`` complex field, normalised to ``beam.power``.
  """
  k0 = sim_config.k0 * sim_config.n0
  z_R = k0 * beam.w0**2 / 2.0

  x = jnp.arange(sim_config.nx) * sim_config.dx
  y = jnp.arange(sim_config.ny) * sim_config.dy
  grid_x, grid_y = jnp.meshgrid(x, y, indexing="ij")

  offset_x = grid_x - sim_config.lx / 2.0
  offset_y = grid_y - sim_config.ly / 2.0
  r2 = offset_x**2 + offset_y**2
  r = jnp.sqrt(r2)
  phi = jnp.arctan2(offset_y, offset_x)

  w_z = beam.w0 * jnp.sqrt(1 + (z / z_R) ** 2)
  R_z = z * (1 + (z_R / z) ** 2) if z != 0 else jnp.inf
  zeta_z = jnp.arctan(z / z_R)

  laguerre = jnp.polyval(jnp.array(genlaguerre(p, abs(l)).coef), 2 * r2 / w_z**2)
  radial = (r * jnp.sqrt(2) / w_z) ** abs(l)
  norm = jnp.sqrt(2 * factorial(p) / (jnp.pi * factorial(p + abs(l))))
  amplitude = norm * (beam.w0 / w_z) * radial * laguerre * jnp.exp(-r2 / w_z**2)

  gouy = (2 * p + abs(l) + 1) * zeta_z
  curvature = k0 * r2 / (2 * R_z) if z != 0 else 0.0
  psi = amplitude * jnp.exp(1j * (curvature + l * phi + k0 * z) - 1j * gouy)

  # Normalise to the requested power on this grid, so a mode's contribution does not depend on
  # the discretisation.
  current = jnp.sum(jnp.abs(psi) ** 2) * sim_config.dx * sim_config.dy
  return psi * jnp.sqrt(beam.power / current)


def mode_basis(sim_config, beam: BeamConfig, modes=MODES, z: float = 0.0) -> jnp.ndarray:
  """All modes stacked as ``(M, nx, ny)``.

  Built once per shard rather than per sample: the basis does not depend on the medium, and
  rebuilding it inside the loop was pure repeated work.

  Args:
    sim_config: the solver's grid.
    beam: waist and power of the transmitter.
    modes: the ``(p, l)`` pairs to build, in class-bit order.
    z: propagation distance, metres.

  Returns:
    ``(M, nx, ny)`` complex, one plane per mode.
  """
  return jnp.stack([lg_mode(sim_config, beam, p, l, z) for p, l in modes])


def superpose(basis: jnp.ndarray, coefficients: jnp.ndarray) -> jnp.ndarray:
  """``sum_i c_i * basis_i``, the transmitted symbol before propagation.

  Args:
    basis: ``(M, nx, ny)`` mode stack.
    coefficients: ``(M,)`` complex weights.

  Returns:
    ``(nx, ny)`` complex field.
  """
  return jnp.tensordot(coefficients.astype(basis.dtype), basis, axes=(0, 0))
