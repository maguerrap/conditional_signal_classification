"""Patch embedding and positional encoding, including a log-polar variant for LG modes.

Two things here are specific to this problem rather than generic ViT plumbing.

**Log-polar patchification.**  A Laguerre-Gaussian mode is separable in ``(r, phi)`` and carries
azimuthal phase ``exp(i*l*phi)``, so on a log-polar grid a change of mode index becomes a
*translation* along the angular axis and a change of beam width becomes a translation along the
radial axis.  Attention handles translation along a token axis natively, so resampling the image
into log-polar coordinates before patchifying hands the network a representation in which the
class structure is a shift rather than a global warp.  Cartesian remains the default because it is
the honest baseline; log-polar is a config option worth ablating.

**Radial/angular positional embeddings.**  The natural coordinates of this problem are ``(r, phi)``,
not ``(x, y)``.  A Fourier expansion in those is a better inductive bias than a learned lookup over
a square grid, and it costs no parameters.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.scipy.ndimage import map_coordinates

__all__ = [
  "POSITIONAL_ENCODINGS",
  "LogPolarResample",
  "PatchEmbed",
  "positional_embedding",
]

#: Positional encoding schemes.  ``radial_angular`` is the physics-aware one.
POSITIONAL_ENCODINGS = ("learned", "sincos2d", "radial_angular", "none")


def _sincos_2d(height: int, width: int, dim: int) -> np.ndarray:
  """Standard 2-D sine-cosine positional embedding, ``(height * width, dim)``."""
  if dim % 4:
    raise ValueError(f"sincos2d needs a dim divisible by 4, got {dim}")
  quarter = dim // 4
  omega = 1.0 / (10_000 ** (np.arange(quarter, dtype=np.float64) / quarter))

  rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
  out = []
  for grid in (rows, cols):
    angles = grid.reshape(-1, 1) * omega.reshape(1, -1)
    out.extend([np.sin(angles), np.cos(angles)])
  return np.concatenate(out, axis=1).astype(np.float32)


def _radial_angular(height: int, width: int, dim: int) -> np.ndarray:
  """Fourier features of the polar coordinates of each patch centre, ``(height * width, dim)``.

  The beam is centred in the frame, so radius and azimuth are the coordinates the physics is
  written in; encoding them directly is a stronger prior than a learned square-grid lookup.
  """
  if dim % 4:
    raise ValueError(f"radial_angular needs a dim divisible by 4, got {dim}")
  quarter = dim // 4

  ys = (np.arange(height) + 0.5) / height * 2.0 - 1.0
  xs = (np.arange(width) + 0.5) / width * 2.0 - 1.0
  yy, xx = np.meshgrid(ys, xs, indexing="ij")
  radius = np.sqrt(xx**2 + yy**2).reshape(-1, 1)
  azimuth = np.arctan2(yy, xx).reshape(-1, 1)

  # Integer angular frequencies so that the azimuthal features are single-valued on the circle,
  # which matters because the mode index `l` enters the field as exp(i*l*phi).
  radial_freqs = np.arange(1, quarter + 1, dtype=np.float64) * np.pi
  angular_freqs = np.arange(1, quarter + 1, dtype=np.float64)

  features = [
    np.sin(radius * radial_freqs),
    np.cos(radius * radial_freqs),
    np.sin(azimuth * angular_freqs),
    np.cos(azimuth * angular_freqs),
  ]
  return np.concatenate(features, axis=1).astype(np.float32)


def positional_embedding(kind: str, height: int, width: int, dim: int) -> jax.Array | None:
  """A fixed positional embedding ``(height * width, dim)``, or ``None`` if it is learned."""
  if kind in ("learned", "none"):
    return None
  if kind == "sincos2d":
    return jnp.asarray(_sincos_2d(height, width, dim))
  if kind == "radial_angular":
    return jnp.asarray(_radial_angular(height, width, dim))
  raise ValueError(
    f"unknown positional encoding {kind!r}; expected one of {', '.join(POSITIONAL_ENCODINGS)}"
  )


class LogPolarResample(nnx.Module):
  """Resample an NHWC image onto a log-polar grid centred on the frame.

  The output axes are ``(log r, phi)``.  Bilinear sampling, with the sampling grid precomputed
  once at construction so the forward pass is a single gather.
  """

  def __init__(
    self,
    height: int,
    width: int,
    *,
    radial_bins: int,
    angular_bins: int,
    r_min_frac: float = 0.02,
    r_max_frac: float = 0.98,
  ) -> None:
    if not 0 < r_min_frac < r_max_frac <= 1.0:
      raise ValueError(f"need 0 < r_min_frac < r_max_frac <= 1, got {r_min_frac}, {r_max_frac}")
    centre_y, centre_x = (height - 1) / 2.0, (width - 1) / 2.0
    max_radius = min(centre_y, centre_x)

    # Logarithmic radial spacing: the LG rings crowd toward the centre, so uniform sampling
    # would spend most of its budget on the sparse outer region.
    radii = np.geomspace(max(r_min_frac * max_radius, 1e-3), r_max_frac * max_radius, radial_bins)
    angles = np.linspace(0.0, 2.0 * np.pi, angular_bins, endpoint=False)
    rr, tt = np.meshgrid(radii, angles, indexing="ij")

    self.rows = jnp.asarray((centre_y + rr * np.sin(tt)).astype(np.float32))
    self.cols = jnp.asarray((centre_x + rr * np.cos(tt)).astype(np.float32))
    self.out_shape = (radial_bins, angular_bins)

  def __call__(self, x: jax.Array) -> jax.Array:
    """``(B, H, W, C) -> (B, radial_bins, angular_bins, C)``."""
    rows, cols = self.rows.reshape(-1), self.cols.reshape(-1)

    def sample(plane: jax.Array) -> jax.Array:
      # `cval=0` is right here: outside the aperture there is no light.
      return map_coordinates(plane, [rows, cols], order=1, mode="constant", cval=0.0)

    # vmap over batch, then over channels.
    sampled = jax.vmap(jax.vmap(sample, in_axes=-1, out_axes=-1))(x)
    return sampled.reshape(x.shape[0], *self.out_shape, x.shape[-1])


class PatchEmbed(nnx.Module):
  """Split an image into patches and project each to ``dim``.

  Implemented as a strided convolution, which is exactly a per-patch linear projection and lets
  XLA fuse it.  Optionally resamples to log-polar coordinates first.
  """

  def __init__(
    self,
    *,
    resolution: int,
    patch_size: int,
    in_channels: int,
    dim: int,
    mode: str = "cartesian",
    positional: str = "radial_angular",
    radial_bins: int | None = None,
    angular_bins: int | None = None,
    rngs: nnx.Rngs,
  ) -> None:
    if mode not in ("cartesian", "logpolar"):
      raise ValueError(f"unknown patch mode {mode!r}; expected 'cartesian' or 'logpolar'")

    if mode == "logpolar":
      radial = radial_bins or resolution
      angular = angular_bins or resolution
      if radial % patch_size or angular % patch_size:
        raise ValueError(
          f"log-polar grid {radial}x{angular} is not divisible by patch_size {patch_size}"
        )
      self.resample = LogPolarResample(
        resolution, resolution, radial_bins=radial, angular_bins=angular
      )
      grid_h, grid_w = radial // patch_size, angular // patch_size
    else:
      if resolution % patch_size:
        raise ValueError(
          f"resolution {resolution} is not divisible by patch_size {patch_size}; a "
          f"partial patch would be silently dropped"
        )
      self.resample = None
      grid_h = grid_w = resolution // patch_size

    self.projection = nnx.Conv(
      in_channels,
      dim,
      (patch_size, patch_size),
      strides=(patch_size, patch_size),
      padding="VALID",
      rngs=rngs,
    )
    self.grid = (grid_h, grid_w)
    self.num_patches = grid_h * grid_w
    self.dim = dim
    self.positional_kind = positional

    fixed = positional_embedding(positional, grid_h, grid_w, dim)
    self.fixed_positional = None if fixed is None else nnx.Variable(fixed)
    self.learned_positional = (
      nnx.Param(nnx.initializers.normal(stddev=0.02)(rngs.params(), (self.num_patches, dim)))
      if positional == "learned"
      else None
    )

  def __call__(self, x: jax.Array) -> jax.Array:
    """``(B, H, W, C) -> (B, num_patches, dim)``."""
    if self.resample is not None:
      x = self.resample(x)
    tokens = self.projection(x)
    tokens = tokens.reshape(tokens.shape[0], -1, self.dim)

    if self.learned_positional is not None:
      tokens = tokens + self.learned_positional[...][None]
    elif self.fixed_positional is not None:
      tokens = tokens + self.fixed_positional[...][None]
    return tokens
