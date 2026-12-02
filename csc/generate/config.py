"""Configuration for data generation.

Every physical quantity that shapes a shard lives here, so its provenance is a dataclass that gets
written into the file rather than something to be reconstructed from a script.  The defaults are the
study's; the presets below trade fidelity for time when the point is to exercise the pipeline rather
than to produce publishable data.
"""

from __future__ import annotations

import dataclasses

from csc.alphabet import Alphabet, subset_alphabet
from csc.generate.lg import MODES, BeamConfig
from csc.generate.medium import TurbulenceConfig

__all__ = ["PRESETS", "GenerateConfig"]


@dataclasses.dataclass(frozen=True)
class GenerateConfig:
  """One generation run: a grid, a beam, a medium and how much to write.

  Two fields decide what a dataset *is*, and both are recorded in the shard so it stays
  self-describing.  ``alphabet`` decides what a class means -- ``None`` builds the subset code over
  ``modes``, every non-empty subset, which is what the companion note describes; a dictionary
  alphabet generates a prescribed constellation instead.  ``sensor_pool`` decides what a sample is:
  binning is physical and destroys phase, so it is part of the dataset's identity rather than a
  preprocessing choice.

  ``n_pilots`` is zero by default, and that is the largest single lever on cost.  A pilot is a full
  propagated field the same size as the symbol, and each ``(realization, class)`` pair has its own
  medium, so pilots cannot be shared: four of them are four fifths of the dataset and five times the
  solves -- 585 GB against 117 GB at the study grid.  They buy only ``scope="same_realization"``
  conditioning.  The conditioning the note describes draws its references from other samples at the
  same Cn2, which are already in the shard.

  Attributes:
    resolution: transverse samples per side; 500 is the study's value.
    dx: transverse spacing, metres.
    dz: longitudinal step, metres.
    nz: propagation steps; ``nz * dz`` is the path length, 100 x 2.5 cm = 2.5 m.
    wavelength: source wavelength, metres.
    n0: refractive index of the medium -- 1.33 is water, 1.0 is vacuum.
    pml_width: absorbing-boundary thickness, in pixels per side.
    pml_strength: absorption coefficient of that boundary.
    beam: transmitter optics.
    modes: the ``(p, l)`` pairs the transmitter can switch on.
    alphabet: what a class is; ``None`` means the subset code over ``modes``.
    coeff_amp_sigma: amplitude jitter on the transmitted coefficients; zero is a clean
      transmitter, and small non-zero values stop the network keying on an exactly reproducible
      amplitude.
    coeff_phase_sigma: phase jitter on those coefficients, radians.
    turbulence: the medium's spectrum parameters.
    n_pilots: reference beams propagated through the symbol's own medium.
    sensor_pool: detector binning applied before writing.
  """

  # -- solver grid -------------------------------------------------------
  resolution: int = 500
  dx: float = 1e-4
  dz: float = 2.5e-2
  nz: int = 100
  wavelength: float = 632.8e-9
  n0: float = 1.33

  # -- absorbing boundary ------------------------------------------------
  pml_width: int = 40
  pml_strength: float = 2.0

  # -- transmitter -------------------------------------------------------
  beam: BeamConfig = dataclasses.field(default_factory=BeamConfig)
  modes: tuple[tuple[int, int], ...] = MODES
  alphabet: Alphabet | None = None
  coeff_amp_sigma: float = 0.0
  coeff_phase_sigma: float = 0.0

  # -- channel -----------------------------------------------------------
  turbulence: TurbulenceConfig = dataclasses.field(default_factory=TurbulenceConfig)

  # -- what to write -----------------------------------------------------
  n_pilots: int = 0
  sensor_pool: int = 1
  pilot_rho: float = 1.0

  def __post_init__(self) -> None:
    """Check the grid, the alphabet and the aperture against each other.

    Raises:
      ValueError: if the grid is degenerate, the alphabet indexes different modes than the
        run propagates, the binning does not divide the resolution, or the aperture clips
        the outermost mode.
    """
    if self.resolution < 8:
      raise ValueError(f"resolution must be >= 8, got {self.resolution}")
    if self.nz < 1:
      raise ValueError(f"nz must be >= 1, got {self.nz}")
    if not 0.0 <= self.pilot_rho <= 1.0:
      raise ValueError(f"pilot_rho must be in [0, 1], got {self.pilot_rho}")
    if self.alphabet is not None and tuple(self.alphabet.modes) != tuple(self.modes):
      raise ValueError(
        f"the alphabet describes modes {self.alphabet.modes} but the config generates "
        f"{self.modes}; a symbol's coefficients have to index the beams being propagated"
      )
    if not 0 <= self.n_pilots <= len(self.modes):
      raise ValueError(f"n_pilots must be between 0 and {len(self.modes)}, got {self.n_pilots}")
    if self.sensor_pool < 1 or self.resolution % self.sensor_pool:
      raise ValueError(
        f"sensor_pool ({self.sensor_pool}) must divide resolution ({self.resolution})"
      )
    if 2 * self.pml_width >= self.resolution:
      raise ValueError(
        f"pml_width {self.pml_width} leaves no interior at resolution {self.resolution}"
      )
    if not self.aperture_contains_modes:
      needed = int(2 * 1.35 * self.mode_radius_pixels) + 1
      raise ValueError(
        f"a {self.resolution}px grid at dx={self.dx:g} m spans "
        f"{self.resolution * self.dx * 100:.2f} cm, which clips the outermost mode: its "
        f"ring sits {self.mode_radius_pixels:.0f}px from the centre and the half-width is "
        f"only {self.resolution // 2}px. Measured on the default mode set, a 128px grid "
        "keeps just 49% of the LG(1,9) power, so the highest bit of every symbol is "
        f"half-missing. Use at least {needed}px, widen dx (at the cost of resolving the "
        "medium), or use a mode set with a smaller outermost |l|."
      )

  @property
  def symbols(self) -> Alphabet:
    """The alphabet this run transmits."""
    return self.alphabet if self.alphabet is not None else subset_alphabet(self.modes)

  @property
  def num_classes(self) -> int:
    """How many distinct symbols the alphabet defines."""
    return self.symbols.num_classes

  @property
  def num_modes(self) -> int:
    """How many modes the transmitter can switch on."""
    return len(self.modes)

  @property
  def mode_radius_pixels(self) -> float:
    """Where the outermost mode's ring sits, in pixels.

    For ``LG_{p,l}`` the intensity peaks near ``w0 * sqrt(|l| / 2 + p)``.  The highest mode in
    the default set is ``(1, 9)``, whose ring is about 2.4 waists out -- far enough that a grid
    chosen for the *waist* can clip it badly while looking perfectly reasonable.
    """
    waist_pixels = self.beam.w0 / self.dx
    return waist_pixels * max((abs(l) / 2 + p) ** 0.5 for p, l in self.modes)

  @property
  def aperture_contains_modes(self) -> bool:
    """Whether the grid holds the outermost ring with room for its tail.

    The half-width has to exceed the ring radius by a margin, not merely reach it: at the ring
    the intensity is still at its maximum, and half of a Gaussian-enveloped lobe lies beyond.
    """
    return (self.resolution / 2) >= 1.35 * self.mode_radius_pixels

  @property
  def output_resolution(self) -> int:
    """What actually lands on disk, after detector binning."""
    return self.resolution // self.sensor_pool

  @property
  def path_length(self) -> float:
    """Total propagation distance, metres."""
    return self.nz * self.dz

  def bytes_per_sample(self) -> int:
    """On-disk bytes for one ``(realization, class)`` sample.

    The symbol plus its pilots, at the stored resolution.  Pilots dominate when present -- four of
    them are four fifths of the dataset -- which is why ``n_pilots`` defaults to zero.

    Returns:
      Bytes, before compression.
    """
    pixels = self.output_resolution**2
    complex64 = 8
    return (1 + self.n_pilots) * pixels * complex64

  def estimate(self, counts: dict, cn2_levels: int, *, compression: float = 1.0) -> dict:
    """Size and workload of a whole dataset.

    Args:
      counts: realizations per split, e.g. ``{"train": 200, "val": 50, "test": 50}``.
      cn2_levels: how many turbulence strengths the grid has.
      compression: ratio to divide the raw bytes by.  One by default, because shards are
        written uncompressed: gzip measures 1.08x on speckle and writes 135x slower, which is a
        trade nothing about this data justifies.

    Returns:
      Sample, solve and byte counts, plus the size of the float16 memmap pack training reads.
    """
    realizations = sum(counts.values()) * cn2_levels
    samples = realizations * self.num_classes
    raw = samples * self.bytes_per_sample()
    # Training reads the packed observable: one real float16 image per sample, no pilots.
    pack = samples * self.output_resolution**2 * 2
    return {
      "shards": len(counts) * cn2_levels,
      "realizations": realizations,
      "samples": samples,
      # One vmapped solve per sample covers the symbol and its pilots together.
      "solves": samples,
      "field_solves": samples * (1 + self.n_pilots),
      "bytes_raw": raw,
      "bytes_stored": int(raw / compression),
      "bytes_pack": pack,
    }

  def simulation_config(self):
    """The solver's own config object."""
    import paraxial_wave_solver as pws

    return pws.SimulationConfig(
      nx=self.resolution,
      ny=self.resolution,
      dx=self.dx,
      dy=self.dx,
      dz=self.dz,
      nz=self.nz,
      wavelength=self.wavelength,
      n0=self.n0,
    )


#: Named grids.  ``study`` is the real thing; the smaller ones exist so the pipeline can be
#: exercised without a GPU, where a single 500x500x100 solve takes minutes on a CPU.
#:
#: **The transverse spacing is not free to shrink.**  A smaller grid is cheap if you coarsen ``dx``
#: to keep the aperture, but that also coarsens the *medium*: with ``dx = 8e-4`` the 3 mm beam
#: spans four points and the 1 mm inner scale spans one, so the beam sees an essentially uniform
#: refractive index.  A uniform index is piston phase, which does not change intensity at all -- so
#: the scintillation index comes out flat across four decades of Cn2 and every turbulence level
#: produces the same picture.  Keeping ``dx`` at the study's ``1e-4`` and shrinking the *aperture*
#: instead preserves the regime; ``small`` runs 0.70 -> 1.33 in scintillation index over the same
#: range, which is the dependence the whole study is about.
PRESETS: dict[str, GenerateConfig] = {
  "study": GenerateConfig(),
  # Half the aperture and the full path.  Minutes per shard on a CPU, seconds on a GPU.
  "medium": GenerateConfig(resolution=250, dx=1e-4, nz=100, pml_width=25),
  # The smallest grid that both scintillates *and* holds the whole mode set.  128px was tried
  # first and is what the aperture check above exists because of: it looks fine, trains fine, and
  # silently keeps under half of the outermost mode.
  "small": GenerateConfig(resolution=256, dx=1e-4, nz=40, pml_width=20),
  # Fast enough for a whole dataset in under a minute, and **not** in a scintillation regime --
  # dx is deliberately coarse to keep the aperture at 5 cm on a 64-point grid.  Use it to check
  # that the pipeline runs, never to draw a conclusion about turbulence.  Keeps pilots so the
  # `same_realization` path stays exercised by the tests.
  "smoke": GenerateConfig(resolution=64, dx=8e-4, nz=8, pml_width=6, n_pilots=4),
}
