"""Augmentations, grouped by whether the physics says they preserve the label.

That grouping is the point.  A transform that is not label-preserving here does not raise an error
or look wrong -- it quietly trains the model on samples that could never occur, and the result is
a number that means nothing.  So each group is documented with the argument for or against it, and
only the safe ones are on by default.

**Group A -- observation frame.**  Roll, rotation, flip and translation are *exactly*
label-preserving: they change where the camera is, not what was transmitted, and turbulence is
isotropic so the rotated frame is still in-distribution.  The subtlety is that free rotation, while
valid, discards absolute orientation -- which is a genuine discriminative cue, since the
transmitted superposition has a fixed orientation.  So small roll jitter (a realistic mount
tolerance) is on by default and free rotation is off.

**Group C -- detector.**  Shot noise, read noise, gain drift, dark current, hot pixels, saturation
and ADC quantisation are label-preserving by construction: they model the measurement, not the
signal.  Applied *after* the resize, because they happen at the sensor's own pixel pitch.

**Group D -- generic ML.**  Mixup and CutMix are not physical here: fields superpose, intensities
do not, so a pixel-space blend of two intensity images is not the intensity of any field.  They are
available as pure regularisers, off by default, and enabling one sets a flag in the run metadata so
the results are never silently compared with physically clean ones.

References go through the identical pipeline as the symbol: they are measurements of the same
channel by the same detector, so applying different noise or a different frame to them would make
the conditioning code a function of the augmentation.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy import ndimage

from csc.configs.data import AugmentConfig
from csc.data.transforms import Example

__all__ = ["Augment", "apply_detector_noise", "apply_frame_transform"]


def _uniform(rng: np.random.Generator, span: tuple[float, float]) -> float:
  low, high = span
  return float(low) if low == high else float(rng.uniform(low, high))


def apply_frame_transform(
  image: np.ndarray, rng: np.random.Generator, config: AugmentConfig
) -> np.ndarray:
  """Group A: move the observation frame, leaving the transmitted field alone.

  Operates on ``(..., H, W, C)`` and applies the *same* frame to every leading element, so a
  symbol and its references stay mutually aligned -- they were recorded by one camera.
  """
  angle = 0.0
  if config.rotate_deg is not None:
    angle += _uniform(rng, config.rotate_deg)
  if config.roll_deg != (0.0, 0.0):
    angle += _uniform(rng, config.roll_deg)

  shift_y = _uniform(rng, config.shift_px)
  shift_x = _uniform(rng, config.shift_px)
  flip_h = bool(config.flip_horizontal and rng.random() < 0.5)
  flip_v = bool(config.flip_vertical and rng.random() < 0.5)

  if angle == 0.0 and shift_y == 0.0 and shift_x == 0.0 and not flip_h and not flip_v:
    return image

  out = image
  if flip_h:
    out = out[..., :, ::-1, :]
  if flip_v:
    out = out[..., ::-1, :, :]

  if angle != 0.0 or shift_y != 0.0 or shift_x != 0.0:
    import math

    h, w = out.shape[-3], out.shape[-2]
    planes = np.moveaxis(out, (-3, -2), (-2, -1)).reshape(-1, h, w)
    res_planes = np.empty_like(planes, dtype=np.float32)
    if angle != 0.0:
      rad = math.radians(angle)
      c, s = math.cos(rad), math.sin(rad)
      m = np.array([[c, s], [-s, c]])
      center = np.array([(h - 1) / 2.0, (w - 1) / 2.0])
      off = center - m @ (center + np.array([shift_y, shift_x]))
      for i in range(planes.shape[0]):
        res_planes[i] = ndimage.affine_transform(
          planes[i], m, offset=off, output_shape=(h, w), order=1, mode="constant", cval=0.0
        )
    else:
      for i in range(planes.shape[0]):
        res_planes[i] = ndimage.shift(
          planes[i], (shift_y, shift_x), order=1, mode="constant", cval=0.0
        )
    out = np.moveaxis(res_planes.reshape(*out.shape[:-3], out.shape[-1], h, w), -3, -1)

  return np.ascontiguousarray(out, dtype=np.float32)


def apply_detector_noise(
  image: np.ndarray, rng: np.random.Generator, config: AugmentConfig
) -> np.ndarray:
  """Group C: model the measurement chain, in the order a real detector applies it."""
  out = image.astype(np.float32, copy=True)

  if config.gain_sigma > 0:
    # One gain per frame, not per pixel: it models laser power drift between exposures.
    out *= np.float32(1.0 + rng.normal(0.0, config.gain_sigma))

  if config.shot_noise_photons is not None:
    # Poisson counting statistics.  Scale to a photon budget, sample, scale back, so the noise
    # is signal-dependent -- bright pixels are relatively cleaner, which is the whole character
    # of shot noise and what distinguishes it from additive noise.
    total = float(out.sum())
    if total > 0:
      scale = config.shot_noise_photons / total
      out = (rng.poisson(np.maximum(out, 0.0) * scale) / scale).astype(np.float32)

  if config.dark_offset:
    out += np.float32(config.dark_offset)

  if config.read_sigma > 0:
    out += rng.normal(0.0, config.read_sigma, size=out.shape).astype(np.float32)

  if config.hot_pixel_rate > 0:
    hot = rng.random(out.shape) < config.hot_pixel_rate
    if hot.any():
      out = np.where(hot, np.float32(out.max()), out)

  if config.full_well is not None:
    out = np.clip(out, 0.0, config.full_well, dtype=np.float32)

  if config.adc_bits is not None:
    levels = float(2**config.adc_bits - 1)
    peak = float(np.max(np.abs(out))) or 1.0
    out = (np.round(out / peak * levels) / levels * peak).astype(np.float32)

  return out


def apply_random_erasing(
  image: np.ndarray, rng: np.random.Generator, config: AugmentConfig
) -> np.ndarray:
  """Group D: occlude a rectangle.  A regulariser, not a physical model."""
  if config.random_erasing_p <= 0 or rng.random() >= config.random_erasing_p:
    return image
  height, width = image.shape[-3], image.shape[-2]
  box_h = max(1, int(height * rng.uniform(0.05, 0.25)))
  box_w = max(1, int(width * rng.uniform(0.05, 0.25)))
  top = int(rng.integers(0, height - box_h + 1))
  left = int(rng.integers(0, width - box_w + 1))
  out = image.copy()
  out[..., top : top + box_h, left : left + box_w, :] = 0.0
  return out


@dataclasses.dataclass(frozen=True)
class Augment:
  """Apply the configured augmentations to a sample and its references."""

  config: AugmentConfig

  def __call__(self, example: Example, rng: np.random.Generator) -> Example:
    if self.config.is_identity:
      return example

    # One frame transform for the symbol and its references together: they came from one
    # camera, so a different pointing for each would be physically incoherent.
    if example.cond is None:
      example.image = apply_frame_transform(example.image, rng, self.config)
    else:
      stacked = np.concatenate([example.image[None], example.cond], axis=0)
      stacked = apply_frame_transform(stacked, rng, self.config)
      example.image, example.cond = stacked[0], stacked[1:]

    # Detector noise is drawn independently per frame: two exposures do not share their shot
    # noise, even through the same optics.
    example.image = apply_detector_noise(example.image, rng, self.config)
    if example.cond is not None:
      example.cond = np.stack(
        [apply_detector_noise(frame, rng, self.config) for frame in example.cond]
      )

    if self.config.random_erasing_p > 0:
      example.image = apply_random_erasing(example.image, rng, self.config)

    return example
