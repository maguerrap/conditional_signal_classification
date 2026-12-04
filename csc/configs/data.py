"""Data pipeline configuration: observable, normalisation, mixing and augmentation.

The augmentation config is organised by **whether a transform is label-preserving under the
physical model**, because getting that wrong invalidates results silently rather than loudly:

``Group A -- observation frame``
    Roll, rotation, flip, translation, crop.  Exactly label-preserving: a rotated or mirrored
    *camera* observes the same transmitted field, and turbulence is isotropic.  Small roll and
    pointing jitter are on by default as realistic mount tolerance; free rotation is off, because
    it discards absolute orientation, which is a genuine discriminative cue.

``Group B -- transmitter coefficients``
    Applied at *generation* time, not here.  With an independent medium per sample a symbol cannot
    be re-synthesised after the fact, so amplitude and phase jitter enter when psi_0 is built.
    See ``csc.generate``.

``Group C -- detector``
    Shot noise, read noise, gain, dark current, hot pixels, saturation, quantisation.
    Label-preserving by construction; the physically correct noise model for a camera.

``Group D -- generic ML``
    Mixup, CutMix, random erasing.  **Not physical here**: fields superpose, intensities do not.
    All off by default, and enabling any of them sets ``uses_nonphysical_augmentation``, which the
    run metadata records so these results are never silently compared with clean ones.
"""

from __future__ import annotations

import dataclasses
from typing import Literal

__all__ = [
  "OBSERVABLES",
  "AugmentConfig",
  "DataConfig",
  "MixtureConfig",
  "NormaliseConfig",
]

#: What the network sees.  The stored fields are complex; a camera measures intensity, but a
#: coherent receiver measures phase too, so this is a recorded experimental choice rather than a
#: hardcoded ``np.abs``.
OBSERVABLES = ("intensity", "amplitude", "log_intensity", "complex_2ch")


@dataclasses.dataclass(frozen=True, kw_only=True)
class NormaliseConfig:
  """Input normalisation.

  ``dataset_zscore`` is the default: statistics computed once over the training split and stored
  in the manifest, so the mapping is identical for train, val and test and is recoverable from a
  checkpoint.  ``per_image_max`` is the right choice only if the receiver has automatic gain
  control, because it destroys the absolute intensity that scintillation-based turbulence
  estimation relies on.
  """

  kind: Literal["dataset_zscore", "per_image_max", "per_image_zscore", "log1p", "none"] = (
    "dataset_zscore"
  )
  #: Overrides for the dataset statistics.  Normally ``None``: they come from the manifest.
  mean: float | None = None
  std: float | None = None
  eps: float = 1e-8

  def __post_init__(self) -> None:
    if self.eps <= 0:
      raise ValueError(f"eps must be positive, got {self.eps}")
    if (self.mean is None) != (self.std is None):
      raise ValueError("set both mean and std, or neither")
    if self.std is not None and self.std <= 0:
      raise ValueError(f"std must be positive, got {self.std}")
    if self.kind != "dataset_zscore" and self.mean is not None:
      raise ValueError(f"explicit mean/std only apply to dataset_zscore, not {self.kind!r}")

  @property
  def needs_dataset_statistics(self) -> bool:
    return self.kind == "dataset_zscore" and self.mean is None


@dataclasses.dataclass(frozen=True, kw_only=True)
class MixtureConfig:
  """How the per-turbulence-level shards are combined into one stream.

  ``concat`` sees every shard in proportion to its size; ``weighted`` samples shards according to
  explicit weights, which is how a study over-samples the hard regimes where the models actually
  differ.
  """

  kind: Literal["concat", "weighted"] = "concat"
  #: Per-shard weights, in registry order.  ``None`` with ``weighted`` means uniform per shard
  #: (as opposed to uniform per sample, which is what ``concat`` gives).
  weights: tuple[float, ...] | None = None

  def __post_init__(self) -> None:
    if self.kind == "concat" and self.weights is not None:
      raise ValueError("weights only apply to mixture kind 'weighted'")
    if self.weights is not None:
      if not self.weights:
        raise ValueError("weights must be non-empty")
      if any(w < 0 for w in self.weights):
        raise ValueError(f"weights must be non-negative, got {self.weights}")
      if sum(self.weights) <= 0:
        raise ValueError("weights must sum to a positive value")

  def resolve_weights(self, n_shards: int) -> tuple[float, ...] | None:
    """Normalised weights for ``n_shards`` shards, or ``None`` for plain concatenation."""
    if self.kind == "concat":
      return None
    weights = self.weights or (1.0,) * n_shards
    if len(weights) != n_shards:
      raise ValueError(
        f"mixture has {len(weights)} weights but the dataset resolves to {n_shards} shards"
      )
    total = sum(weights)
    return tuple(w / total for w in weights)


@dataclasses.dataclass(frozen=True, kw_only=True)
class AugmentConfig:
  """Augmentations, grouped by physical validity.  See the module docstring."""

  # -- Group A: observation frame (exactly label-preserving) ------------
  #: Receiver roll in degrees, as a (low, high) range.  A few degrees models mount tolerance.
  roll_deg: tuple[float, float] = (-5.0, 5.0)
  #: Free rotation.  Off by default: valid, but it discards absolute orientation as a cue.
  rotate_deg: tuple[float, float] | None = None
  flip_horizontal: bool = False
  flip_vertical: bool = False
  #: Pointing jitter / beam wander, in pixels.
  shift_px: tuple[float, float] = (-3.0, 3.0)
  #: Aperture jitter as a fraction of the frame.  ``None`` disables cropping.
  crop_frac: tuple[float, float] | None = None

  # -- Group C: detector (label-preserving by construction) -------------
  #: Photons per frame for the Poisson shot-noise model.  ``None`` disables it.
  shot_noise_photons: float | None = 1e6
  #: Additive Gaussian read noise, in units of the normalised signal.
  read_sigma: float = 0.02
  dark_offset: float = 0.0
  #: Per-frame multiplicative gain jitter, modelling laser power drift.
  gain_sigma: float = 0.0
  hot_pixel_rate: float = 0.0
  #: Full-well clipping level.  ``None`` disables saturation.
  full_well: float | None = None
  #: ADC bit depth.  ``None`` disables quantisation.
  adc_bits: int | None = None
  #: Gaussian sensor PSF sigma in pixels.  0 disables blurring.
  psf_sigma_px: float = 0.0

  # -- Group D: generic ML (NOT physical here) --------------------------
  mixup_alpha: float = 0.0
  cutmix_alpha: float = 0.0
  random_erasing_p: float = 0.0

  def __post_init__(self) -> None:
    for name in ("roll_deg", "rotate_deg", "shift_px", "crop_frac"):
      value = getattr(self, name)
      if value is not None and value[0] > value[1]:
        raise ValueError(f"{name} must be an ordered (low, high) range, got {value}")
    if self.crop_frac is not None and not 0.0 < self.crop_frac[0] <= self.crop_frac[1] <= 1.0:
      raise ValueError(f"crop_frac must lie in (0, 1], got {self.crop_frac}")
    if self.shot_noise_photons is not None and self.shot_noise_photons <= 0:
      raise ValueError("shot_noise_photons must be positive or None")
    for name in ("read_sigma", "gain_sigma", "psf_sigma_px", "mixup_alpha", "cutmix_alpha"):
      if getattr(self, name) < 0:
        raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
    if not 0.0 <= self.hot_pixel_rate <= 1.0:
      raise ValueError(f"hot_pixel_rate must be in [0, 1], got {self.hot_pixel_rate}")
    if not 0.0 <= self.random_erasing_p <= 1.0:
      raise ValueError(f"random_erasing_p must be in [0, 1], got {self.random_erasing_p}")
    if self.adc_bits is not None and not 1 <= self.adc_bits <= 32:
      raise ValueError(f"adc_bits must be in [1, 32] or None, got {self.adc_bits}")

  @property
  def uses_nonphysical_augmentation(self) -> bool:
    """Whether any Group D transform is active.

    Recorded in the run metadata so results produced with unphysical augmentation are never
    silently compared against physically clean ones.
    """
    return bool(self.mixup_alpha or self.cutmix_alpha or self.random_erasing_p)

  @property
  def is_identity(self) -> bool:
    """Whether this config performs no augmentation at all -- the eval setting."""
    return self == AugmentConfig.none()

  @classmethod
  def none(cls) -> AugmentConfig:
    """Every augmentation disabled.  Used for validation and test pipelines."""
    return cls(
      roll_deg=(0.0, 0.0),
      rotate_deg=None,
      shift_px=(0.0, 0.0),
      crop_frac=None,
      shot_noise_photons=None,
      read_sigma=0.0,
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class DataConfig:
  """Everything about how batches are produced.

  Conditioning is deliberately absent: it is described once on the model
  (``ModelConfig.conditioning``) and the pipeline reads its requirements from there.  Two configs
  that must agree eventually will not.
  """

  #: Registry name of the training dataset, e.g. ``"lg15/res100_bin5/train/all_cn2"``.
  dataset: str
  val_dataset: str | None = None

  #: Resolution handed to the network.  ``None`` uses the shards' stored resolution; a smaller
  #: value downsamples on the fly.  Distinct from ``sensor_pool``, which is physical binning and
  #: part of the dataset's identity.
  array_resolution: int | None = None

  observable: str = "intensity"
  normalise: NormaliseConfig = dataclasses.field(default_factory=NormaliseConfig)
  mixture: MixtureConfig = dataclasses.field(default_factory=MixtureConfig)
  augment: AugmentConfig = dataclasses.field(default_factory=AugmentConfig)

  #: ``uniform_class`` draws one random class per realization, decorrelating symbols from
  #: channels and giving many more unique epochs; ``all_classes`` emits all 15, which makes an
  #: evaluation set exactly enumerable and comparable across runs.
  sampling: Literal["uniform_class", "all_classes"] = "uniform_class"

  shuffle: bool = True
  shuffle_buffer: int = 10_000
  drop_remainder: bool = True

  workers: int = 8
  prefetch: int = 4
  #: Double-buffered host-to-device prefetch depth.  0 disables it and leaves the batch on the
  #: host, which is what the offline tooling wants; anything above 0 overlaps the transfer with
  #: compute so the copy never sits on the critical path.
  device_prefetch: int = 2
  #: Read from a packed memmap instead of HDF5.  Essential when many jobs share one host: the
  #: dataset is then resident once in the page cache rather than once per process.
  #: Read a packed memmap instead of the shards.  The pack holds the observable at the
  #: resolution it was packed for, so the pipeline neither derives nor resizes it -- which is the
  #: difference between a loader that keeps a GPU busy and one that does not.  A pack covers one
  #: dataset, so training and validation need their own; ``None`` reads the shards.
  memmap_dir: str | None = None
  #: The pack for ``val_dataset``.  Separate because a pack is a cache of one shard list, and the
  #: validation shards are a different list.
  val_memmap_dir: str | None = None
  #: Root of a tree of packs, one per ``(resolution, dataset view)``, laid out by
  #: :func:`csc.data.memmap.pack_directory`.  Evaluation scores a dozen test views per run -- the
  #: whole point being per-Cn2 metrics -- and naming a directory for each would be a dozen chances
  #: to name one wrong, so :meth:`for_eval` derives them.  A view with no pack under this root is
  #: an error rather than a silent fall back to the shards, which reads the same numbers an order
  #: of magnitude slower.
  #: Apply detector noise (shot_noise_photons, read_sigma, etc., without frame transforms) during
  #: validation and test evaluation as well as training (used in Experiment E8).
  eval_detector_noise: bool = False
  memmap_root: str | None = None

  def __post_init__(self) -> None:
    if not self.dataset:
      raise ValueError("dataset must be a non-empty registry name")
    if self.observable not in OBSERVABLES:
      raise ValueError(
        f"unknown observable {self.observable!r}; expected one of {', '.join(OBSERVABLES)}"
      )
    if self.array_resolution is not None and self.array_resolution < 1:
      raise ValueError(f"array_resolution must be positive or None, got {self.array_resolution}")
    if self.shuffle_buffer < 1:
      raise ValueError("shuffle_buffer must be >= 1")
    if self.workers < 0:
      raise ValueError("workers must be >= 0")
    if self.prefetch < 0:
      raise ValueError("prefetch must be >= 0")
    if self.device_prefetch < 0:
      raise ValueError("device_prefetch must be >= 0")

  @property
  def input_channels(self) -> int:
    """Channels the network receives -- 2 for the complex representation, 1 otherwise."""
    return 2 if self.observable == "complex_2ch" else 1

  def for_eval(self, dataset: str) -> DataConfig:
    """Derive a deterministic evaluation pipeline from this training config.

    Augmentation off, no shuffling, every class enumerated, no dropped remainder -- so two
    evaluations of the same checkpoint agree exactly.  Everything that defines the *mapping*
    from field to network input (observable, normalisation, resolution) is preserved, because
    changing it between training and evaluation would silently measure a different model.

    Args:
      dataset: the dataset to score.

    Returns:
      A config for that dataset, reading its own pack when one is available and the shards
      otherwise.  A pack is a cache of one shard list, so the training pack cannot serve another
      dataset: the validation pack is used for the validation split, ``memmap_root`` supplies the
      rest, and with neither the shards are read directly -- always correct, only slower.
    """
    memmap_dir = None
    if dataset == self.val_dataset:
      memmap_dir = self.val_memmap_dir
    elif self.memmap_root is not None and self.array_resolution is not None:
      from csc.data.memmap import pack_directory

      memmap_dir = str(pack_directory(self.memmap_root, self.array_resolution, dataset))
    elif self.array_resolution is not None:
      from pathlib import Path

      from csc.data.memmap import pack_directory

      for ref_dir in (self.val_memmap_dir, self.memmap_dir):
        if ref_dir:
          candidate_root = Path(ref_dir).parent.parent
          cand_dir = pack_directory(candidate_root, self.array_resolution, dataset)
          if cand_dir.is_dir():
            memmap_dir = str(cand_dir)
            break

    eval_augment = (
      AugmentConfig.none()
      if not self.eval_detector_noise
      else AugmentConfig(
        roll_deg=(0.0, 0.0),
        rotate_deg=None,
        shift_px=(0.0, 0.0),
        crop_frac=None,
        shot_noise_photons=self.augment.shot_noise_photons,
        read_sigma=self.augment.read_sigma,
        dark_offset=self.augment.dark_offset,
        gain_sigma=self.augment.gain_sigma,
        hot_pixel_rate=self.augment.hot_pixel_rate,
        full_well=self.augment.full_well,
        adc_bits=self.augment.adc_bits,
        psf_sigma_px=self.augment.psf_sigma_px,
      )
    )
    return dataclasses.replace(
      self,
      dataset=dataset,
      val_dataset=None,
      memmap_dir=memmap_dir,
      val_memmap_dir=None,
      memmap_root=None,
      augment=eval_augment,
      sampling="all_classes",
      shuffle=False,
      drop_remainder=False,
      workers=0,
    )
