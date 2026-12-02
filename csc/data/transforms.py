"""Turning a stored complex field into a network input.

The stored data is complex, because that is what the solver produces and because throwing phase
away is a *modelling* decision, not a storage one.  The observable is a recorded config field, so
"what does the network see?" is answerable from a run's configuration alone.  The four choices are
four different receivers:

``intensity``
    ``|psi|^2`` -- what a camera measures.  The default.
``amplitude``
    ``|psi|`` -- a square-root-compressed intensity, which weights the speckle halo more heavily.
``log_intensity``
    ``log1p`` of the intensity, which compresses the enormous dynamic range between the bright core
    and the speckle halo.
``complex_2ch``
    Real and imaginary parts as two channels -- a coherent receiver that measures phase.

Normalisation is likewise explicit, and the choice matters: per-image max scaling destroys the
absolute intensity that scintillation-based turbulence estimation depends on, while feeding raw
``|psi|`` leaves the network an arbitrary absolute power.  Both are available, neither is implicit.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from csc.alphabet import class_bit_table
from csc.configs.data import NormaliseConfig
from csc.data.sources import SymbolRecord

__all__ = [
  "Example",
  "ReduceReferences",
  "StackIntoBatch",
  "ToArrays",
  "resize_area",
  "to_observable",
]


@dataclasses.dataclass
class Example:
  """A sample in flight through the pipeline.

  Mutable and deliberately not a pytree: it exists only between the source and the final
  :class:`ToArrays` step, which emits the plain numpy dict that grain batches.
  """

  image: np.ndarray  # (H, W, C) float32
  label: int
  log_cn2: float
  shard_id: int
  realization_id: int
  class_index: int
  #: Reference measurements, ``(K_max, H, W, C)``.  ``None`` for unconditional pipelines.
  cond: np.ndarray | None = None
  #: Character identities/values of the references, ``(K_max,)`` or ``(K_max, D)``.
  cond_chars: np.ndarray | None = None
  #: Which reference slots hold a real measurement, ``(K_max,)``.
  cond_mask: np.ndarray | None = None
  #: Realization ids of the references, kept so leakage can be checked after the fact.
  cond_realization_ids: np.ndarray | None = None


def to_observable(field: np.ndarray, observable: str) -> np.ndarray:
  """Map a complex field ``(..., H, W)`` to a real image ``(..., H, W, C)``."""
  if observable == "intensity":
    return (np.abs(field) ** 2).astype(np.float32)[..., None]
  if observable == "amplitude":
    return np.abs(field).astype(np.float32)[..., None]
  if observable == "log_intensity":
    return np.log1p(np.abs(field) ** 2).astype(np.float32)[..., None]
  if observable == "complex_2ch":
    return np.stack([field.real, field.imag], axis=-1).astype(np.float32)
  raise ValueError(f"unknown observable {observable!r}")


def resize_area(image: np.ndarray, target: int) -> np.ndarray:
  """Box-average an image ``(..., H, W, C)`` down to ``target x target``.

  Area averaging, not subsampling: a coarser sensor *integrates* the light falling on a larger
  pixel, so averaging is the physically right reduction and subsampling would alias the speckle.

  Only integral ratios are allowed.  A non-integral resize would need interpolation, which
  invents a sensor geometry nothing in the experiment has -- better to refuse and let the caller
  pick a divisor.
  """
  height, width = image.shape[-3], image.shape[-2]
  if height != width:
    raise ValueError(f"expected square frames, got {height}x{width}")
  if target == height:
    return image
  if target > height:
    raise ValueError(
      f"cannot upsample {height} -> {target}: a finer image than the sensor recorded would "
      "be invented detail"
    )
  if height % target:
    raise ValueError(
      f"{height} is not divisible by {target}; a non-integral resize needs interpolation, "
      f"which models no real sensor. Use a divisor of {height}."
    )

  factor = height // target
  lead = image.shape[:-3]
  reshaped = image.reshape(*lead, target, factor, target, factor, image.shape[-1])
  return reshaped.mean(axis=(-4, -2), dtype=np.float32)


@dataclasses.dataclass(frozen=True)
class ToObservable:
  """Turn a record into an :class:`Example`, deriving the observable from the complex field.

  Attributes:
    observable: which observable to derive, or ``None`` when the source already yields it -- a
      memmap pack stores the observable, and deriving an intensity from an intensity squares it.
  """

  observable: str | None = "intensity"

  def __call__(self, record: SymbolRecord) -> Example:
    """Wrap one record.

    Args:
      record: the sample as the source produced it.

    Returns:
      The example the rest of the pipeline operates on.
    """
    return Example(
      image=(
        record.field if self.observable is None else to_observable(record.field, self.observable)
      ),
      label=record.label,
      log_cn2=record.log_cn2,
      shard_id=record.shard_id,
      realization_id=record.realization_id,
      class_index=record.class_index,
    )


@dataclasses.dataclass(frozen=True)
class Normalise:
  """Scale the image, and the references the same way.

  References must go through the identical mapping as the symbol: they are measurements of the
  same channel by the same detector, and normalising them differently would make the conditioning
  code a function of the normalisation rather than of the channel.
  """

  config: NormaliseConfig
  mean: float = 0.0
  std: float = 1.0

  def _apply(self, image: np.ndarray) -> np.ndarray:
    kind, eps = self.config.kind, self.config.eps
    if kind == "none":
      return image
    if kind == "log1p":
      return np.log1p(np.maximum(image, 0.0)).astype(np.float32)
    if kind == "dataset_zscore":
      return ((image - self.mean) / (self.std + eps)).astype(np.float32)
    if kind == "per_image_max":
      peak = np.max(np.abs(image), axis=(-3, -2, -1), keepdims=True)
      return (image / (peak + eps)).astype(np.float32)
    if kind == "per_image_zscore":
      mean = image.mean(axis=(-3, -2, -1), keepdims=True)
      std = image.std(axis=(-3, -2, -1), keepdims=True)
      return ((image - mean) / (std + eps)).astype(np.float32)
    raise ValueError(f"unknown normalisation {kind!r}")

  def __call__(self, example: Example) -> Example:
    example.image = self._apply(example.image)
    if example.cond is not None:
      example.cond = self._apply(example.cond)
    return example


@dataclasses.dataclass(frozen=True)
class Resize:
  """Reduce the array resolution to the sensor's pixel pitch, symbol and references alike.

  Both are measured by the same detector, so both arrive at the same resolution.  Feeding the
  encoder something coarser is a *modelling* choice made later, by :class:`ReduceReferences`.
  """

  target: int | None = None

  def __call__(self, example: Example) -> Example:
    """Reduce one example.

    Args:
      example: the example to resize, modified in place.

    Returns:
      The same example.
    """
    if self.target is None:
      return example
    example.image = resize_area(example.image, self.target)
    if example.cond is not None:
      example.cond = resize_area(example.cond, self.target)
    return example


@dataclasses.dataclass(frozen=True)
class ReduceReferences:
  """Encode the references on a coarser grid than the symbol.

  Not a detector effect -- the references come off the same camera as the symbol, and this runs
  *after* the frame transform and the detector noise so they still do.  It is a statement about
  what the conditioning encoder needs: the symbol's resolution is what the classifier is being
  asked about, while the references only have to characterise the channel, and scintillation
  strength and speckle scale survive a much coarser grid.

  It is also the largest lever on a conditional model's memory.  The encoder runs over ``B * K``
  images, so at 500px with ``B=64, K=4`` its first convolution alone allocates 4.1 GB and the
  trunk's forward activations come to 9.8 GB -- before the backward pass, and before the
  classifier.  At 100px that is 0.39 GB.

  Attributes:
    target: side length for the references, or ``None`` to leave them at the symbol's.
  """

  target: int | None = None

  def __call__(self, example: Example) -> Example:
    """Reduce one example's references.

    Args:
      example: the example, modified in place.

    Returns:
      The same example.
    """
    if self.target is not None and example.cond is not None:
      example.cond = resize_area(example.cond, self.target)
    return example


@dataclasses.dataclass(frozen=True)
class StackIntoBatch:
  """Grain ``batch_fn``: stack per-example dicts straight into a :class:`Batch`.

  Giving grain the collation function means the pipeline yields the model's own input container,
  already batched, instead of a dict the trainer has to unpack.  The loop becomes
  ``for batch in iterator`` with nothing in between.

  The arrays stay ``numpy`` here.  This runs inside grain's worker processes, where a device
  array would be meaningless; the host-to-device move is a separate, double-buffered stage in
  the main process.
  """

  #: Detect a shared reference pool and pass it alongside the references (P8).  Costs a
  #: dictionary lookup per slot on the host and saves ``B*K - P`` encoder forwards on device.
  share_pool: bool = False

  def __call__(self, examples):
    from csc.models.protocol import Batch

    def stack(key: str):
      return np.stack([example[key] for example in examples])

    has_cond = "cond" in examples[0]
    cond = stack("cond") if has_cond else None
    cond_chars = stack("cond_chars") if (has_cond and "cond_chars" in examples[0]) else None
    cond_mask = stack("cond_mask") if has_cond else None
    ids = stack("cond_realization_ids") if has_cond else None

    # Deduplicating here rather than in the model is deliberate: the data is still numpy on the
    # host, where identifying repeats is a dict lookup.  Under jit it would need a
    # content-addressed comparison of B*K images, costing more than the encoding it saves.
    pool = index = None
    if self.share_pool and cond is not None and ids is not None:
      from csc.data.pool import dedupe_references

      deduped = dedupe_references(cond, ids, cond_mask)
      if deduped is not None:
        pool, index = deduped

    return Batch(
      x=stack("x"),
      y=stack("y"),
      y_modes=stack("y_modes"),
      log_cn2=stack("log_cn2"),
      cond=cond,
      cond_chars=cond_chars,
      cond_mask=cond_mask,
      cond_pool=pool,
      cond_index=index,
      cond_realization_ids=ids,
      shard_id=stack("shard_id"),
      realization_id=stack("realization_id"),
    )


@dataclasses.dataclass(frozen=True)
class ToArrays:
  """Emit the plain numpy dict that grain batches and the trainer turns into a ``Batch``.

  ``y_modes`` is always populated, whichever head the model uses: per-mode bit error rate is a
  headline metric and it must be computable from any run.
  """

  num_modes: int = 4
  include_conditioning: bool = False
  k_max: int = 1

  def __call__(self, example: Example) -> dict[str, np.ndarray]:
    table = class_bit_table(self.num_modes)
    arrays: dict[str, np.ndarray] = {
      "x": np.ascontiguousarray(example.image, dtype=np.float32),
      "y": np.int32(example.label),
      "y_modes": table[example.label].astype(np.int32),
      "log_cn2": np.float32(example.log_cn2),
      "shard_id": np.int32(example.shard_id),
      "realization_id": np.int32(example.realization_id),
    }
    if self.include_conditioning:
      if example.cond is None:
        raise ValueError(
          "the pipeline was built for a conditional model but no references were "
          "attached; SampleConditioning must run before ToArrays"
        )
      arrays["cond"] = np.ascontiguousarray(example.cond, dtype=np.float32)
      if example.cond_chars is not None:
        arrays["cond_chars"] = np.ascontiguousarray(example.cond_chars)
      arrays["cond_mask"] = example.cond_mask.astype(np.bool_)  # type: ignore[union-attr]
      arrays["cond_realization_ids"] = example.cond_realization_ids.astype(  # type: ignore[union-attr]
        np.int32
      )
    return arrays
