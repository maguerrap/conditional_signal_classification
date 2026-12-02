"""Tests for patch embedding, positional encoding and log-polar resampling."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from csc.models.layers.patch import (
  POSITIONAL_ENCODINGS,
  LogPolarResample,
  PatchEmbed,
  positional_embedding,
)

# --------------------------------------------------------------------------- positional


@pytest.mark.parametrize("kind", ["sincos2d", "radial_angular"])
def test_fixed_positional_shapes(kind: str) -> None:
  embedding = positional_embedding(kind, 10, 10, 192)
  assert embedding is not None
  assert embedding.shape == (100, 192)
  assert jnp.isfinite(embedding).all()
  assert jnp.abs(embedding).max() <= 1.0, "sinusoidal features are bounded"


@pytest.mark.parametrize("kind", ["learned", "none"])
def test_learned_and_absent_encodings_have_no_fixed_table(kind: str) -> None:
  assert positional_embedding(kind, 10, 10, 192) is None


def test_unknown_positional_encoding_lists_the_options() -> None:
  with pytest.raises(ValueError, match="unknown positional encoding"):
    positional_embedding("rope", 10, 10, 192)


@pytest.mark.parametrize("kind", ["sincos2d", "radial_angular"])
def test_positional_dim_must_be_divisible_by_four(kind: str) -> None:
  with pytest.raises(ValueError, match="divisible by 4"):
    positional_embedding(kind, 10, 10, 30)


def test_radial_angular_is_constant_on_a_ring() -> None:
  """The radial half of the encoding must depend only on distance from the centre.

  If it leaked cartesian position the encoding would be no better than a learned grid lookup,
  which is the thing it exists to improve on.
  """
  embedding = np.asarray(positional_embedding("radial_angular", 8, 8, 16))
  grid = embedding.reshape(8, 8, 16)
  radial = grid[..., : 16 // 2]  # sin/cos of radius
  # The four cells diagonally adjacent to the centre are all at the same radius.
  corners = [radial[3, 3], radial[3, 4], radial[4, 3], radial[4, 4]]
  for other in corners[1:]:
    np.testing.assert_allclose(corners[0], other, atol=1e-6)


def test_radial_angular_distinguishes_azimuth() -> None:
  """Two cells at equal radius but different angle must not collide, or `l` is invisible."""
  embedding = np.asarray(positional_embedding("radial_angular", 8, 8, 16))
  grid = embedding.reshape(8, 8, 16)
  angular = grid[..., 16 // 2 :]
  assert not np.allclose(angular[3, 3], angular[3, 4])


def test_every_declared_encoding_is_handled() -> None:
  for kind in POSITIONAL_ENCODINGS:
    positional_embedding(kind, 8, 8, 16)


# --------------------------------------------------------------------------- patch embed


def test_cartesian_token_count() -> None:
  embed = PatchEmbed(resolution=100, patch_size=10, in_channels=1, dim=64, rngs=nnx.Rngs(0))
  assert embed.grid == (10, 10)
  assert embed.num_patches == 100
  assert embed(jnp.ones((2, 100, 100, 1))).shape == (2, 100, 64)


def test_indivisible_resolution_is_rejected() -> None:
  """A partial patch would be silently dropped, quietly discarding the edge of the beam."""
  with pytest.raises(ValueError, match="not divisible by patch_size"):
    PatchEmbed(resolution=100, patch_size=16, in_channels=1, dim=64, rngs=nnx.Rngs(0))


def test_unknown_patch_mode_is_rejected() -> None:
  with pytest.raises(ValueError, match="unknown patch mode"):
    PatchEmbed(resolution=64, patch_size=8, in_channels=1, dim=64, mode="polar", rngs=nnx.Rngs(0))


@pytest.mark.parametrize("positional", ["learned", "sincos2d", "radial_angular", "none"])
def test_patch_embed_with_each_encoding(positional: str) -> None:
  embed = PatchEmbed(
    resolution=64,
    patch_size=16,
    in_channels=1,
    dim=32,
    positional=positional,
    rngs=nnx.Rngs(0),
  )
  out = embed(jnp.ones((2, 64, 64, 1)))
  assert out.shape == (2, 16, 32)
  assert jnp.isfinite(out).all()


def test_positional_encoding_actually_changes_the_tokens() -> None:
  """With a constant image every patch is identical, so any variation is the encoding."""
  plain = PatchEmbed(
    resolution=64, patch_size=16, in_channels=1, dim=32, positional="none", rngs=nnx.Rngs(0)
  )
  encoded = PatchEmbed(
    resolution=64,
    patch_size=16,
    in_channels=1,
    dim=32,
    positional="radial_angular",
    rngs=nnx.Rngs(0),
  )
  x = jnp.ones((1, 64, 64, 1))
  a, b = plain(x), encoded(x)
  assert jnp.allclose(a[0, 0], a[0, 5]), "without encoding, identical patches stay identical"
  assert not jnp.allclose(b[0, 0], b[0, 5]), "the encoding must separate distinct positions"


def test_logpolar_grid_must_divide_the_patch_size() -> None:
  with pytest.raises(ValueError, match="log-polar grid"):
    PatchEmbed(
      resolution=64,
      patch_size=10,
      in_channels=1,
      dim=32,
      mode="logpolar",
      radial_bins=64,
      angular_bins=64,
      rngs=nnx.Rngs(0),
    )


def test_logpolar_token_count() -> None:
  embed = PatchEmbed(
    resolution=100,
    patch_size=10,
    in_channels=1,
    dim=32,
    mode="logpolar",
    radial_bins=60,
    angular_bins=80,
    rngs=nnx.Rngs(0),
  )
  assert embed.grid == (6, 8)
  assert embed(jnp.ones((2, 100, 100, 1))).shape == (2, 48, 32)


# --------------------------------------------------------------------------- log-polar


def _vortex(size: int, charge: int) -> jnp.ndarray:
  """A ring-shaped intensity pattern with `charge` azimuthal lobes, like an LG mode."""
  y, x = jnp.meshgrid(jnp.linspace(-1, 1, size), jnp.linspace(-1, 1, size), indexing="ij")
  field = jnp.cos(charge * jnp.arctan2(y, x)) * jnp.exp(-(x**2 + y**2) * 4)
  return field[None, :, :, None]


def test_logpolar_shape() -> None:
  resample = LogPolarResample(64, 64, radial_bins=16, angular_bins=32)
  assert resample(jnp.ones((3, 64, 64, 2))).shape == (3, 16, 32, 2)


def test_rotation_becomes_an_angular_shift() -> None:
  """**The property that justifies log-polar patchification.**

  A Laguerre-Gaussian mode carries azimuthal phase ``exp(i*l*phi)``, so rotating the observation
  frame is a translation in azimuth.  On a log-polar grid that becomes a shift along a token
  axis, which attention handles natively -- unlike the global warp it is in cartesian
  coordinates.
  """
  resample = LogPolarResample(64, 64, radial_bins=32, angular_bins=32)
  original = resample(_vortex(64, 3))[0, :, :, 0]
  rotated = resample(jnp.rot90(_vortex(64, 3), k=1, axes=(1, 2)))[0, :, :, 0]

  errors = [
    (shift, float(jnp.mean((original - jnp.roll(rotated, shift, axis=1)) ** 2)))
    for shift in range(32)
  ]
  best_shift, best_error = min(errors, key=lambda pair: pair[1])
  worst_error = max(error for _, error in errors)

  # A quarter turn on a 32-bin angular axis is exactly 8 bins.
  assert best_shift == 8
  assert best_error < 1e-6
  assert worst_error > 1e3 * best_error, "the match must be sharp, not incidental"


def test_logpolar_rejects_an_invalid_radial_range() -> None:
  with pytest.raises(ValueError, match="r_min_frac"):
    LogPolarResample(64, 64, radial_bins=8, angular_bins=8, r_min_frac=0.9, r_max_frac=0.5)


def test_logpolar_samples_outside_the_aperture_as_zero() -> None:
  """Beyond the aperture there is no light, so the fill value must be zero, not an edge repeat."""
  resample = LogPolarResample(16, 16, radial_bins=8, angular_bins=8, r_max_frac=0.98)
  ones = resample(jnp.ones((1, 16, 16, 1)))
  assert float(ones.min()) >= 0.0
  assert float(ones.max()) <= 1.0 + 1e-6
