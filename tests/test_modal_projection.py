"""Tests for the physics-informed modal projection baseline.

This backbone exists to give the study a **floor with a known value**.  Every other model learns
its features; this one is handed the four Laguerre-Gaussian intensity patterns the transmitter
actually uses, so on turbulence-free fields it should separate the classes almost perfectly.  If it
does not, the fault is in the basis or the data rather than in anyone's architecture -- which is
exactly the diagnostic the baseline is for, and why it is worth a test of its own.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from csc.alphabet import class_bit_table
from csc.models.backbones.modal_projection import (
  ModalProjectionConfig,
  mode_intensity_basis,
)
from csc.models.build import build_model

RESOLUTION = 64
W0_PIXELS = 6.0
NUM_MODES = 4
MODES = ((0, 1), (1, 4), (0, -6), (1, 9))


def clean_fields() -> tuple[np.ndarray, np.ndarray]:
  """One noiseless image per class: the superposed mode intensities, no turbulence."""
  basis = mode_intensity_basis(RESOLUTION, MODES, w0_pixels=W0_PIXELS)
  bits = class_bit_table(NUM_MODES)
  images = np.einsum("cm,mhw->chw", bits.astype(np.float32), basis)
  return images[..., None], np.arange(len(bits))


# --------------------------------------------------------------------------- the basis


def test_the_basis_has_one_pattern_per_mode() -> None:
  basis = mode_intensity_basis(RESOLUTION, MODES, w0_pixels=W0_PIXELS)
  assert basis.shape == (NUM_MODES, RESOLUTION, RESOLUTION)
  assert np.isfinite(basis).all()


def test_intensity_patterns_are_non_negative() -> None:
  basis = mode_intensity_basis(RESOLUTION, MODES, w0_pixels=W0_PIXELS)
  assert (basis >= 0).all(), "an intensity cannot be negative"


def test_each_pattern_is_normalised() -> None:
  basis = mode_intensity_basis(RESOLUTION, MODES, w0_pixels=W0_PIXELS)
  np.testing.assert_allclose(basis.sum(axis=(1, 2)), 1.0, rtol=1e-5)


def test_higher_order_modes_sit_further_out() -> None:
  """The physical signature that says the basis is the right one, not just some smooth blobs.

  ``l`` is the azimuthal index, and the ring of an ``LG_{p,l}`` mode grows with ``|l|``.
  """
  basis = mode_intensity_basis(RESOLUTION, MODES, w0_pixels=W0_PIXELS)
  centre = (RESOLUTION - 1) / 2.0
  y, x = np.mgrid[0:RESOLUTION, 0:RESOLUTION]
  radius = np.sqrt((x - centre) ** 2 + (y - centre) ** 2)

  mean_radius = [(pattern * radius).sum() / pattern.sum() for pattern in basis]
  by_l = sorted(range(NUM_MODES), key=lambda i: abs(MODES[i][1]))
  ordered = [mean_radius[i] for i in by_l]
  assert ordered == sorted(ordered), f"mode rings are not ordered by |l|: {mean_radius}"


def test_the_modes_are_distinguishable() -> None:
  """Every pair must differ; two identical patterns would make two classes indistinguishable."""
  basis = mode_intensity_basis(RESOLUTION, MODES, w0_pixels=W0_PIXELS)
  for i in range(NUM_MODES):
    for j in range(i + 1, NUM_MODES):
      assert not np.allclose(basis[i], basis[j]), f"modes {i} and {j} have the same pattern"


# --------------------------------------------------------------------------- the sanity floor


def test_projections_recover_the_transmitted_modes_on_clean_fields() -> None:
  """**The sanity floor.**

  On a turbulence-free field the overlap with a transmitted mode must exceed the overlap with an
  absent one, for every class.  This is the matched filter working, before any learning.
  """
  images, _ = clean_fields()
  config = ModalProjectionConfig(resolution=RESOLUTION, w0_pixels=W0_PIXELS)
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()

  overlaps = np.asarray(model.project(jnp.asarray(images)))
  bits = class_bit_table(NUM_MODES)

  for class_index, row in enumerate(bits):
    present = overlaps[class_index][row == 1]
    absent = overlaps[class_index][row == 0]
    if absent.size:
      assert present.min() > absent.max(), (
        f"class {class_index} ({row}): a transmitted mode overlapped less than an absent "
        f"one -- present={present}, absent={absent}"
      )


def test_a_linear_readout_of_the_projections_is_perfect_on_clean_fields() -> None:
  """**The claim the baseline makes.**

  The projections separate the fifteen classes on clean data, so a least-squares readout of them
  classifies perfectly.  Fitted in closed form rather than trained, because the point is that the
  *features* carry the information -- no optimiser, no schedule, nothing to tune.
  """
  images, labels = clean_fields()
  config = ModalProjectionConfig(resolution=RESOLUTION, w0_pixels=W0_PIXELS)
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()

  overlaps = np.asarray(model.project(jnp.asarray(images)), dtype=np.float64)
  design = np.concatenate([overlaps, np.ones((len(overlaps), 1))], axis=1)
  targets = np.eye(len(labels))[labels]

  weights, *_ = np.linalg.lstsq(design, targets, rcond=None)
  predicted = (design @ weights).argmax(axis=1)

  accuracy = float((predicted == labels).mean())
  assert accuracy == 1.0, f"clean-field accuracy was {accuracy:.3f}, expected 1.0"


def test_turbulence_degrades_the_projections() -> None:
  """The floor has to move for the right reason: blur smears the modes into each other."""
  from scipy.ndimage import gaussian_filter

  images, _ = clean_fields()
  config = ModalProjectionConfig(resolution=RESOLUTION, w0_pixels=W0_PIXELS)
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()

  clean = np.asarray(model.project(jnp.asarray(images)))
  blurred_images = gaussian_filter(images, sigma=(0, 3, 3, 0))
  blurred = np.asarray(model.project(jnp.asarray(blurred_images)))

  def contrast(overlaps: np.ndarray) -> float:
    bits = class_bit_table(NUM_MODES)
    gaps = [
      overlaps[c][row == 1].min() - overlaps[c][row == 0].max()
      for c, row in enumerate(bits)
      if (row == 0).any()
    ]
    return float(np.mean(gaps))

  assert contrast(blurred) < contrast(clean), "blurring did not reduce modal separation"


# --------------------------------------------------------------------------- configuration


def test_the_basis_is_not_learnable_by_default() -> None:
  """ "Physics-informed" has to mean the features are given, not initialised."""
  model = build_model(
    ModalProjectionConfig(resolution=RESOLUTION, w0_pixels=W0_PIXELS), rngs=nnx.Rngs(0)
  )
  assert not isinstance(model.basis, nnx.Param)


def test_the_basis_can_be_made_learnable_deliberately() -> None:
  model = build_model(
    ModalProjectionConfig(resolution=RESOLUTION, w0_pixels=W0_PIXELS, learnable_basis=True),
    rngs=nnx.Rngs(0),
  )
  assert isinstance(model.basis, nnx.Param)


def test_a_grid_too_small_for_the_mode_rings_is_refused() -> None:
  """The l=9 ring sits well outside the waist; a tight crop measures the aperture, not the beam."""
  config = ModalProjectionConfig(resolution=100, w0_pixels=20.0)
  with pytest.raises(ValueError, match="clips the outer modes"):
    config.validate_for_input(100, 100)


def test_a_positive_waist_is_required() -> None:
  with pytest.raises(ValueError, match="w0_pixels"):
    ModalProjectionConfig(w0_pixels=0.0)


def test_whitening_is_what_makes_the_estimate_unbiased() -> None:
  """Whitening against the Gram matrix is what makes the projection unbiased.

  LG *fields* are orthogonal; their intensities are not.  A raw overlap with one mode therefore
  picks up energy from every other mode that is on, and for the multi-mode classes a transmitted
  mode can score *below* an absent one -- putting the physics-informed floor under chance for
  exactly the classes it should handle best.
  """
  images, _ = clean_fields()
  bits = class_bit_table(NUM_MODES)

  def worst_gap(whiten: bool) -> float:
    model = build_model(
      ModalProjectionConfig(resolution=RESOLUTION, w0_pixels=W0_PIXELS, whiten=whiten),
      rngs=nnx.Rngs(0),
    )
    model.eval()
    overlaps = np.asarray(model.project(jnp.asarray(images)))
    return min(
      float(overlaps[c][row == 1].min() - overlaps[c][row == 0].max())
      for c, row in enumerate(bits)
      if (row == 0).any()
    )

  assert worst_gap(whiten=False) < 0, "the raw overlaps were expected to be biased"
  assert worst_gap(whiten=True) > 0, "whitening did not separate present from absent modes"


def test_the_basis_patterns_really_are_correlated() -> None:
  """The premise of the whitening: a diagonal Gram matrix would make it unnecessary."""
  basis = mode_intensity_basis(RESOLUTION, MODES, w0_pixels=W0_PIXELS)
  flat = basis.reshape(len(basis), -1)
  gram = flat @ flat.T
  off_diagonal = gram - np.diag(np.diag(gram))
  assert np.abs(off_diagonal).max() > 0.05 * np.abs(np.diag(gram)).min()
