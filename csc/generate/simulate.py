"""Propagating one sample through its own medium.

Two properties this module exists to guarantee:

**The pilots see the symbol's medium.**  Conditioning with ``scope="same_realization"`` is only
meaningful if the reference beams travelled through the *same* refractive-index volume as the
symbol they accompany.  Generating them against a different draw would leave the model with
references that describe a channel it is not being asked about, and the resulting accuracy would be
an artefact of the generator.

**The symbol and its pilots are one batched solve.**  They share a medium and differ only in the
initial field, so they are the textbook case for ``vmap``: one compiled propagation over a stack of
``1 + P`` fields instead of ``1 + P`` separate ones.  Propagation dominates generation cost, so
this is where the time goes.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from csc.generate.config import GenerateConfig
from csc.generate.lg import superpose
from csc.generate.medium import build_volume, make_delta_n_fn

__all__ = ["Propagator", "SampleFields", "transmit_coefficients"]


@dataclasses.dataclass
class SampleFields:
  """One propagated sample: the symbol, and the pilots that shared its medium.

  Attributes:
    symbol: ``(H, W)`` complex -- the transmitted superposition after the channel.
    pilots: ``(P, H, W)`` complex -- basis modes through the same medium; empty when
      ``n_pilots == 0``.
    coefficients: the coefficients actually transmitted, after jitter.
    seed: the medium seed, so the sample can be regenerated from the file alone.
  """

  symbol: np.ndarray
  pilots: np.ndarray
  coefficients: np.ndarray
  seed: int


def transmit_coefficients(
  nominal: np.ndarray, amp_sigma: float, phase_sigma: float, rng: np.random.Generator
) -> np.ndarray:
  """``a_i = nominal_i * (1 + eps_i) * exp(j * phi_i)``.

  ``nominal`` is the alphabet's coefficient vector for this symbol: a 0/1 pattern for the
  subset code, or arbitrary complex weights for a dictionary constellation.  Jitter multiplies
  it, so a mode the symbol does not use stays off however large the jitter is -- the
  transmitter is noisy, the label is not.

  Jitter is applied at generation and the result stored, so the label and the field never
  disagree.  With both sigmas at zero this is exactly the nominal vector.

  Args:
    nominal: ``(M,)`` complex weights the symbol nominally transmits.
    amp_sigma: relative amplitude jitter, standard deviation.
    phase_sigma: phase jitter, radians, standard deviation.
    rng: source of the jitter draws.

  Returns:
    ``(M,)`` complex64 coefficients actually transmitted.
  """
  nominal = np.asarray(nominal)
  amplitude = 1.0 + amp_sigma * rng.standard_normal(nominal.shape[0])
  phase = phase_sigma * rng.standard_normal(nominal.shape[0])
  return (nominal * amplitude * np.exp(1j * phase)).astype(np.complex64)


class Propagator:
  """A configured solver plus the mode basis, reused across every sample in a shard.

  Both are expensive and neither depends on the medium, so building them once per shard rather
  than once per sample is most of the difference between a generator that finishes and one that
  does not.
  """

  def __init__(self, config: GenerateConfig) -> None:
    """Build the mode basis and compile the propagation.

    Args:
      config: the grid, beam and boundary the solver is built for.
    """
    import paraxial_wave_solver as pws

    from csc.generate.lg import mode_basis

    self.config = config
    self.sim_config = config.simulation_config()
    self.basis = mode_basis(self.sim_config, config.beam, config.modes)

    solver = pws.ParaxialWaveSolver(
      self.sim_config,
      pws.SolverConfig(method="spectral", stepper="split_step"),
      pws.PMLConfig(
        width_x=config.pml_width, width_y=config.pml_width, strength=config.pml_strength
      ),
      make_delta_n_fn(config.dz, config.nz),
    )

    def propagate_one(psi_0, volume):
      """Propagate one initial field through one medium.

      Args:
        psi_0: ``(nx, ny)`` field at the transmitter.
        volume: the ``(nx, ny, nz)`` refractive-index perturbation.

      Returns:
        ``(nx, ny)`` field at the receiver.
      """
      final, _ = solver.solve(psi_0, z_0=0.0, medium=volume, return_history=False)
      return final

    # One compiled propagation, mapped over the stack of initial fields that share a medium.
    self._propagate = jax.jit(jax.vmap(propagate_one, in_axes=(0, None)))
    self._propagate_one = jax.jit(propagate_one)

    n_pilots = config.n_pilots
    num_modes = config.num_modes
    pool = config.sensor_pool
    pilot_rho = float(config.pilot_rho)
    turbulence = config.turbulence
    sim_config = self.sim_config
    basis = self.basis

    def _bin_gpu(field: jnp.ndarray) -> jnp.ndarray:
      if pool == 1:
        return field.astype(jnp.complex64)
      *lead, h, w = field.shape
      inten = (jnp.abs(field) ** 2).reshape(*lead, h // pool, pool, w // pool, pool)
      return jnp.sqrt(inten.mean(axis=(-3, -1))).astype(jnp.complex64)

    def _pilot_volume(
      cn2: float, seed: jnp.ndarray, volume: jnp.ndarray | None = None
    ) -> jnp.ndarray:
      seed_indep = seed ^ jnp.uint32(0x9E3779B9)
      if pilot_rho <= 0.0:
        return build_volume(sim_config, cn2, turbulence, seed_indep)
      if volume is None:
        volume = build_volume(sim_config, cn2, turbulence, seed)
      if pilot_rho >= 1.0:
        return volume
      volume_indep = build_volume(sim_config, cn2, turbulence, seed_indep)
      rho_c = jnp.asarray(pilot_rho, dtype=volume.dtype)
      s_c = jnp.asarray((1.0 - pilot_rho * pilot_rho) ** 0.5, dtype=volume.dtype)
      return rho_c * volume + s_c * volume_indep

    @jax.jit
    def _run_jitted(coefficients: jnp.ndarray, cn2: float, seed: jnp.ndarray):
      volume = build_volume(sim_config, cn2, turbulence, seed)
      symbol_0 = superpose(basis, coefficients)
      if pilot_rho >= 1.0 or n_pilots == 0:
        initial = jnp.concatenate([symbol_0[None], basis[:n_pilots]], axis=0)
        propagated = self._propagate(initial, volume)
        return propagated[0], propagated[1:]
      vol_p = _pilot_volume(cn2, seed, volume)
      symbol = self._propagate_one(symbol_0, volume)
      pilots = self._propagate(basis[:n_pilots], vol_p)
      return symbol, pilots

    @jax.jit
    def _run_binned_jitted(coefficients: jnp.ndarray, cn2: float, seed: jnp.ndarray):
      volume = build_volume(sim_config, cn2, turbulence, seed)
      if pilot_rho >= 1.0:
        if n_pilots == num_modes:
          # All basis modes are propagated as pilots; the symbol is their linear superposition.
          pilots = self._propagate(basis, volume)
          symbol = superpose(pilots, coefficients)
        else:
          symbol_0 = superpose(basis, coefficients)
          initial = jnp.concatenate([symbol_0[None], basis[:n_pilots]], axis=0)
          propagated = self._propagate(initial, volume)
          symbol, pilots = propagated[0], propagated[1:]
      else:
        symbol_0 = superpose(basis, coefficients)
        symbol = self._propagate_one(symbol_0, volume)
        vol_p = _pilot_volume(cn2, seed, volume)
        pilots = self._propagate(basis[:n_pilots], vol_p)
      return _bin_gpu(symbol), _bin_gpu(pilots)

    @jax.jit
    def _run_pilots_only_binned_jitted(cn2: float, seed: jnp.ndarray):
      vol_p = _pilot_volume(cn2, seed, None)
      pilots = self._propagate(basis[:n_pilots], vol_p)
      return _bin_gpu(pilots)

    @jax.jit
    def _build_one_vol(cn2: float, seed: jnp.ndarray):
      return build_volume(sim_config, cn2, turbulence, seed)

    @jax.jit
    def _prop_pilots_from_pair(v0: jnp.ndarray, v1: jnp.ndarray, rho: jnp.ndarray):
      rho_c = rho.astype(v0.dtype)
      s_c = jnp.sqrt(jnp.maximum(1.0 - rho_c * rho_c, 0.0)).astype(v0.dtype)
      vol_p = rho_c * v0 + s_c * v1
      return _bin_gpu(self._propagate(basis[:n_pilots], vol_p))

    self._run_jitted = _run_jitted
    self._run_binned_jitted = _run_binned_jitted
    self._run_pilots_only_binned_jitted = _run_pilots_only_binned_jitted
    self._build_one_vol = _build_one_vol
    self._prop_pilots_from_pair = _prop_pilots_from_pair

  def run(self, coefficients: np.ndarray, cn2: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Propagate one symbol and its pilots through a freshly drawn medium.

    Args:
      coefficients: ``(M,)`` complex weights actually transmitted.
      cn2: turbulence structure constant for this sample.
      seed: the medium seed, which fixes the draw.

    Returns:
      The propagated symbol ``(nx, ny)``, and the propagated pilots ``(P, nx, ny)`` -- empty
      when ``n_pilots`` is zero.  Both travelled the same medium, so the symbol is their
      superposition.
    """
    symbol, pilots = self._run_jitted(
      jnp.asarray(coefficients, dtype=jnp.complex64),
      float(cn2),
      jnp.asarray(seed, dtype=jnp.uint32),
    )
    return np.asarray(symbol), np.asarray(pilots)

  def run_binned(
    self, coefficients: np.ndarray, cn2: float, seed: int
  ) -> tuple[np.ndarray, np.ndarray]:
    """Propagate and apply detector binning on device."""
    symbol, pilots = self._run_binned_jitted(
      jnp.asarray(coefficients, dtype=jnp.complex64),
      float(cn2),
      jnp.asarray(seed, dtype=jnp.uint32),
    )
    return np.asarray(symbol), np.asarray(pilots)

  def run_pilots_only_binned(self, cn2: float, seed: int) -> np.ndarray:
    """Propagate only the pilot basis modes through the (possibly decorrelated) medium and bin on device."""
    pilots = self._run_pilots_only_binned_jitted(
      float(cn2),
      jnp.asarray(seed, dtype=jnp.uint32),
    )
    return np.asarray(pilots)

  def run_pilots_multi_rho_binned(
    self, cn2: float, seed: int, rhos: tuple[float, ...] | list[float]
  ) -> list[np.ndarray]:
    """Build (delta_n, delta_n_indep) once per sample on GPU and propagate pilots for all rhos."""
    v0 = self._build_one_vol(float(cn2), jnp.asarray(seed, dtype=jnp.uint32))
    v1 = self._build_one_vol(float(cn2), jnp.asarray(seed ^ 0x9E3779B9, dtype=jnp.uint32))
    out: list[np.ndarray] = []
    for r in rhos:
      p_dev = self._prop_pilots_from_pair(v0, v1, jnp.asarray(r, dtype=jnp.float32))
      out.append(np.asarray(p_dev))
      p_dev.delete()
    v0.delete()
    v1.delete()
    return out
