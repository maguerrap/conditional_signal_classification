"""The interface every model implements, and the batch it consumes.

One signature covers conditional and unconditional models alike::

    output = model(x, cond=..., cond_mask=..., cond_scalar=..., train=...)

An unconditional model simply ignores what it does not use.  That is the single decision that
collapses four near-identical training scripts into one: the train step never asks "is this a FiLM
model?", it just calls the model.

Both containers are registered pytrees, so they cross ``nnx.jit`` boundaries without unpacking and
``ModelOutput`` can be returned from a jitted step alongside the loss.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from flax import struct

if TYPE_CHECKING:  # pragma: no cover - typing only
  from jaxtyping import Array, Bool, Float, Int

__all__ = ["Batch", "Classifier", "ModelOutput"]


@struct.dataclass
class ModelOutput:
  """What every model returns.

  ``logits`` is always the symbol posterior over the transmittable words, whichever task the
  head was given: the multilabel head decodes its per-mode logits into symbol logits itself, so
  losses, metrics, checkpoint selection and the results writer never branch on the task.

  ``mode_logits`` is present only for the multilabel task, and only its *loss* needs it.
  Bit-level *reporting* does not: per-mode BER and detection AUROC are marginalised from
  the symbol posterior for every run, so a classification model reports them too.
  """

  #: Symbol logits, ``(B, num_classes)``.  Unnormalised -- losses and metrics apply their own
  #: softmax.  Log-softmax here would forbid temperature scaling and make label smoothing
  #: subtly wrong, so the head emits raw scores and every consumer normalises for itself.
  logits: Float[Array, "B C"]

  #: Per-mode presence logits, ``(B, M)``.  Only the multilabel task emits them.
  mode_logits: Float[Array, "B M"] | None = None

  #: The pooled conditioning code, ``(B, D)``.  Kept so it can be probed, plotted against the
  #: true turbulence strength, or fed to an auxiliary head.
  cond_embedding: Float[Array, "B D"] | None = None

  #: Predicted ``log10(Cn2)``, ``(B,)``, when the auxiliary regression head is enabled.
  cn2_pred: Float[Array, " B"] | None = None

  @property
  def batch_size(self) -> int:
    return int(self.logits.shape[0])

  @property
  def num_classes(self) -> int:
    return int(self.logits.shape[-1])

  def predictions(self) -> Int[Array, " B"]:
    """Hard symbol predictions."""
    return jnp.argmax(self.logits, axis=-1)

  def probabilities(self) -> Float[Array, "B C"]:
    return jax.nn.softmax(self.logits, axis=-1)


@struct.dataclass
class Batch:
  """One batch of symbols, with everything needed to train, score and slice results.

  The conditioning slots are always allocated at ``K_max`` and masked, never resized.  A batch
  whose shape depends on how many references an example happens to have would retrigger
  compilation on every distinct K, which is exactly what makes variable-K training viable here.
  """

  #: The observed symbol, ``(B, H, W, C)``.  NHWC: the layout cuDNN wants on A100, and what
  #: flax convolutions expect natively.
  x: Float[Array, "B H W C"]

  #: Symbol label in ``[0, num_classes)``.
  y: Int[Array, " B"]

  #: Mode-presence bits, ``(B, M)``.  Always populated -- the bit-level metrics need them and
  #: per-mode bit error rate is computed from them regardless of which head was used.
  y_modes: Int[Array, "B M"]

  #: True ``log10(Cn2)``.  For metric slicing and for the oracle ceiling; never an input to a
  #: deployable model.
  log_cn2: Float[Array, " B"]

  #: Reference measurements, ``(B, K_max, H, W, C)``.  ``None`` for unconditional pipelines.
  cond: Float[Array, "B K H W C"] | None = None

  #: Character values/identities of the pilots, ``(B, K_max)`` int or ``(B, K_max, M)`` float.
  #: For example, mode indices `m_k in [0, M)` or modal coefficient vectors.  ``None`` when
  #: character conditioning is not used or for unconditional pipelines.
  cond_chars: Int[Array, "B K"] | Float[Array, "B K M"] | None = None

  #: Which reference slots are real, ``(B, K_max)``.  Padding is masked, not zeroed, because a
  #: zeroed image is a valid input and would be encoded as one.
  cond_mask: Bool[Array, "B K"] | None = None

  #: A shared reference pool, ``(P, H, W, C)``, with ``cond_index`` selecting each slot from it.
  #: Set only when every example in the batch draws from the same pool, which the collate step
  #: detects from ``cond_realization_ids``.  It carries exactly the same references as ``cond``
  #: -- it is a deduplicated encoding of them, not different data -- so a model may use either.
  cond_pool: Float[Array, "P H W C"] | None = None
  cond_index: Int[Array, "B K"] | None = None

  #: Which shard each example came from, for per-turbulence-level metric slicing.
  shard_id: Int[Array, " B"] | None = None

  #: Which realization each example came from, so leakage between a target and its own
  #: references can be checked after the fact.
  realization_id: Int[Array, " B"] | None = None

  #: Which realizations the references came from, ``(B, K_max)``, with ``-1`` in padded slots.
  #: Carried for the same reason as ``realization_id``: it makes "did the target leak into its
  #: own conditioning?" checkable on a real batch rather than only inside the sampler.  A
  #: ``(B, K)`` integer array is negligible next to the images beside it.
  cond_realization_ids: Int[Array, "B K"] | None = None

  @property
  def batch_size(self) -> int:
    return int(self.x.shape[0])

  @property
  def has_conditioning(self) -> bool:
    return self.cond is not None

  @property
  def k_max(self) -> int:
    return 0 if self.cond is None else int(self.cond.shape[1])

  @property
  def image_shape(self) -> tuple[int, int, int]:
    return tuple(self.x.shape[1:])  # type: ignore[return-value]

  def conditioning_dict(self) -> dict[str, Any]:
    """Package conditioning inputs into a dictionary for clean passing to models."""
    return {
      "cond": self.cond,
      "cond_chars": self.cond_chars,
      "cond_mask": self.cond_mask,
      "cond_scalar": self.log_cn2,
      "cond_pool": self.cond_pool,
      "cond_index": self.cond_index,
    }


@runtime_checkable
class Classifier(Protocol):
  """The interface a model must satisfy to be trainable by :mod:`csc.train`."""

  num_classes: int
  num_modes: int

  def __call__(
    self,
    x: Float[Array, "B H W C"],
    *,
    cond: Float[Array, "B K H W C"] | dict[str, Any] | None = None,
    cond_chars: Int[Array, "B K"] | Float[Array, "B K M"] | None = None,
    cond_mask: Bool[Array, "B K"] | None = None,
    cond_scalar: Float[Array, "B S"] | None = None,
    cond_pool: Float[Array, "P H W C"] | None = None,
    cond_index: Int[Array, "B K"] | None = None,
    train: bool = False,
  ) -> ModelOutput:
    """Classify a batch of symbols.

    Args:
        x: observed symbols, ``(B, H, W, C)``.
        cond: reference measurements, ``(B, K_max, H, W, C)``, or a dictionary containing
            ``{'cond': ..., 'cond_chars': ..., 'cond_mask': ..., ...}``.
        cond_chars: known transmitted character/identity of the pilots (e.g. mode indices
            ``(B, K_max)`` or modal coefficient vectors ``(B, K_max, M)``).
        cond_mask: boolean mask ``(B, K_max)`` distinguishing real reference measurements
            from padding slots, ensuring varying K never triggers XLA recompilation.
        cond_scalar: scalar side-information such as true ``log10(Cn2)`` ``(B,)``, used by
            the ``oracle_cn2`` ceiling baseline.
        cond_pool: deduplicated reference pool ``(P, H, W, C)`` for ``same_cn2`` eval.
        cond_index: index into ``cond_pool`` per slot ``(B, K_max)``.
        train: whether dropout and other stochastic layers are active.  Modules also honour
            ``nnx`` train/eval mode; this flag exists so a single call site can switch without
            mutating the module.
    """
    ...
