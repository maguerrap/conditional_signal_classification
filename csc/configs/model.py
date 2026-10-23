"""Model configuration: the interface every architecture implements.

Three ideas carry the whole model layer:

**The config is the builder.**  A :class:`ModelConfig` is a frozen description *and* knows how to
turn itself into a module (:meth:`ModelConfig.build`).  There is no separate factory table to keep
in sync, and ``dataclasses.replace`` on a config is all a sweep file needs to derive a variant.

**Conditioning is composed, not baked in.**  A backbone declares which injection mechanisms it can
host; :class:`ConditioningConfig` picks one.  That turns {backbone} x {mechanism} into a cross
product rather than a combinatorial explosion of hand-written classes: adding a mechanism reaches
every backbone that declares it, and adding a backbone inherits every mechanism it can host.

**The resolution is validated.**  Global average pooling means most of these networks *accept* any
input size, which is exactly why a 25x resolution mismatch went unnoticed for the whole project.
:meth:`ModelConfig.validate_for_input` is called from ``ExperimentConfig``, so an architecture that
degenerates at the configured resolution fails at config load rather than after hours of training.
"""

from __future__ import annotations

import abc
import dataclasses
from typing import TYPE_CHECKING, Literal

from csc.alphabet import AlphabetSpec

if TYPE_CHECKING:  # pragma: no cover - typing only
  from flax import nnx

  from csc.models.protocol import Classifier

__all__ = [
  "CONDITIONING_MECHANISMS",
  "REFERENCE_ALIGNED_MECHANISMS",
  "REFERENCE_ENCODERS",
  "ConditioningConfig",
  "HeadConfig",
  "ModelConfig",
]

#: Injection mechanisms.  See ``docs/plan`` section 6.3 for what each one does and why it exists.
CONDITIONING_MECHANISMS = (
  "none",
  "film",
  "adaln",
  "adaln_zero",
  "xattn",
  "xattn_rope",
  "token_concat",
  "token_concat_mid",
  "token_concat_resampled",
  "channel_concat",
  "hypernet_lora",
  "oracle_cn2",
  "bn_adapt",
)

#: Permutation-invariant encoders for the reference set.
REFERENCE_ENCODERS = (
  "cnn_mean",
  "cnn_deepsets",
  "lct",
  "fct",
  "set_transformer",
  "shared_backbone",
  "perceiver_resampler",
)

#: Where a conditioning reference may be drawn from.
#:
#: ``same_realization``
#:     A pilot beam through the *identical* medium as the symbol.  The physically meaningful
#:     setting, and the only one that measures channel inversion rather than turbulence-strength
#:     estimation.  Requires shards that carry pilot beams.
#: ``same_cn2``
#:     A different realization at the same turbulence strength.  Free: already in the shard.
#: ``global``
#:     Any shard.  A control that should destroy the benefit.
#: ``shuffled``
#:     References permuted within the batch.  The null test: if accuracy holds up, the model is
#:     ignoring its references entirely.
CONDITIONING_SCOPES = ("same_realization", "same_cn2", "global", "shuffled")

#: Mechanisms that consume the references as *spatial* input aligned to the symbol, rather than as
#: a pooled code.  ``channel_concat`` stacks them onto the image as extra channels; the token
#: mechanisms embed them with the image's own patch grid and positional table.  All of them need
#: the references at the symbol's resolution, so none can use ``reference_resolution``.
REFERENCE_ALIGNED_MECHANISMS = (
  "channel_concat",
  "xattn",
  "xattn_rope",
  "token_concat",
  "token_concat_mid",
  "token_concat_resampled",
)


# --------------------------------------------------------------------------- heads


#: The two learning problems the same generated data supports.
TASKS = ("classification", "multilabel")


@dataclasses.dataclass(frozen=True, kw_only=True)
class HeadConfig:
  """What the network is asked to predict, and how it is scored.

  The dataset is the same either way -- symbols are generated as bit patterns over the ``M``
  modes, exactly as the companion note's Appendix B.2 describes -- but there are two defensible
  learning problems on top of it, and they are optimal for *different* reported metrics.

  ``classification`` (default)
      One softmax over the ``C`` symbols, trained with cross-entropy.  Minimises 0/1 loss, so it
      is the right objective when **symbol error rate** is the headline, and it is what the note
      specifies: log-softmax over 15, NLL, MAP decode (Section 4.2).  It models the joint
      posterior, so it can represent correlations between modes -- which matters here, because
      turbulence causes crosstalk *between* them.

  ``multilabel``
      ``M`` independent sigmoids over the mode-presence bits, trained with binary cross-entropy.
      Minimises Hamming loss, so it is the right objective when **bit error rate** is the
      headline.  It also scales as ``M`` rather than ``2**M``, which is what would make a much
      larger mode set tractable at all.  Its costs are real: a factorised posterior cannot
      represent mode correlations, and it can place mass on the all-zero word -- so the symbol
      decode scores only the valid code words instead of taking an unconstrained argmax.

  These are two problems, not two solutions to one.  Reporting SER from a model fitted to Hamming
  loss, or BER from one fitted to 0/1 loss, measures an estimator against a criterion it was not
  trained for.  That is a real and interesting result, and this flag is what makes it measurable
  rather than assumed.

  Bit-level *reporting* does not require the multilabel task: per-mode BER and detection AUROC
  are marginalised from the symbol posterior for every run, whatever the head
  (:func:`csc.eval.metrics.comms.mode_marginal_llr`).  The flag changes what is *optimised*.
  """

  task: str = "classification"
  label_smoothing: float = 0.0
  #: Positive-class weight for the multilabel task, if the mode marginals turn out imbalanced.
  pos_weight: float = 1.0

  def __post_init__(self) -> None:
    if self.task not in TASKS:
      raise ValueError(f"unknown task {self.task!r}; expected one of {', '.join(TASKS)}")
    if not 0.0 <= self.label_smoothing < 1.0:
      raise ValueError(f"label_smoothing must be in [0, 1), got {self.label_smoothing}")
    if self.pos_weight <= 0:
      raise ValueError(f"pos_weight must be positive, got {self.pos_weight}")

  @property
  def kind(self) -> str:
    """Short identifier used in run names and result metadata."""
    return "softmax" if self.task == "classification" else "multilabel"

  @property
  def predicts_bits(self) -> bool:
    """Whether the head emits per-mode logits.  Only a binary alphabet has them."""
    return self.task == "multilabel"


@dataclasses.dataclass(frozen=True, kw_only=True)
class ConditioningConfig:
  """How a model consumes reference measurements of the channel.

  This single object drives both the model (which mechanism, which encoder) and the data
  pipeline (which scope, how many references).  Splitting it across a model config and a data
  config would create two values that must agree and will eventually not; instead the data
  pipeline reads its conditioning requirements from the model.
  """

  mechanism: str = "none"
  encoder: str = "cnn_mean"
  scope: str = "same_realization"

  #: Width of the conditioning embedding handed to the injection mechanism.
  embed_dim: int = 128
  #: Channel widths of the reference encoder's convolutional trunk.
  encoder_channels: tuple[int, ...] = (16, 32, 64, 128)

  #: Maximum number of references.  Batches are always padded to this, with ``cond_mask``
  #: marking the real ones, so a varying K never triggers recompilation.  The default is the
  #: neutral value 1, so that a non-default ``k_max`` on an unconditional model is detectable as
  #: the mistake it is rather than an inherited default.
  k_max: int = 1
  #: ``"uniform"`` samples K ~ U{1..k_max} per example; ``"fixed"`` always uses k_max.
  #: Uniform means one model serves every K and evaluation yields an accuracy-vs-K curve, rather
  #: than needing one trained model per K.
  k_train: Literal["uniform", "fixed"] = "uniform"

  #: Override the number of reference samples evaluated during testing (defaults to k_max).
  k_eval: int | None = None

  #: Weight of an auxiliary log-Cn2 regression head on the conditioning embedding.  A small
  #: positive value regularises the encoder and makes the embedding interpretable; 0 disables it.
  aux_cn2_weight: float = 0.0

  #: Side length the *references* are reduced to before the encoder sees them.  ``None`` uses the
  #: symbol's own resolution.
  #:
  #: This is the largest single lever on a conditional model's memory.  The encoder runs over
  #: ``B * K`` images, so at 500px with ``B=64, K=4`` its first convolution alone allocates 4.1 GB
  #: and the trunk's forward activations come to 9.8 GB -- before the backward pass, and before
  #: the classifier.  Coarsening the references to 100px cuts that 25x.
  #:
  #: It costs little, because the reference encoder's job is to characterise the *channel* rather
  #: than to classify the symbol: scintillation strength and speckle scale survive a coarse grid.
  #: Must divide the symbol's resolution, since the reduction is an area average.
  reference_resolution: int | None = None

  #: Encode a shared reference pool once per batch and gather, instead of B*K encoder passes.
  #: Only valid when every example in the batch draws from the same pool.
  share_pool_within_batch: bool = False

  #: Rank of the conditional low-rank weight update used by ``hypernet_lora``.  Small on
  #: purpose: the question the mechanism asks is whether *any* off-diagonal structure helps, and
  #: a rank approaching the feature width answers a different, much cheaper-to-overfit question.
  lora_rank: int = 8

  #: Apply the injection at these stage indices.  ``None`` means every stage.
  stages: tuple[int, ...] | None = None

  #: Initialisation scale of the modulation generators.  ``0`` (the default) makes the
  #: conditional model numerically identical to its unconditional twin at step 0, so any measured
  #: benefit is attributable to conditioning rather than to the perturbation of adding it.  The
  #: generator bootstraps on the first step; see :class:`csc.models.layers.modulation.FiLM` for
  #: why that means the reference encoder gets no gradient until step 2.  A small positive value
  #: keeps the near-identity start while letting gradient reach the references immediately.
  init_scale: float = 0.0

  #: How pilot character is represented: ``"index"`` (discrete mode index, default),
  #: ``"coeffs"`` (continuous modal coefficient vector), or ``"none"`` (ignore character).
  pilot_char_type: Literal["index", "coeffs", "none"] = "index"
  #: Number of modes or alphabet characters (embedding table size or coefficient length).
  num_modes: int = 15
  #: Dimension of the embedded character vector before fusion with image features.
  char_embed_dim: int = 32
  #: When True, the first K pilots are taken deterministically; False randomizes subset and slots.
  deterministic_pilots: bool = False
  #: Whether candidate pilot pool can include the target class itself.
  include_target_in_pilots: bool = False
  #: Conditioning fidelity diagnostic: feed the target answer as the pilot.
  target_fed_oracle: bool = False
  #: If set during evaluation, forces the pilot to be this specific character index.
  fixed_pilot_char: int | None = None
  #: Optional subset of basis pilot indices (e.g. (0,) or (3,)) to restrict pilot selection to.
  pilot_subset: tuple[int, ...] | None = None

  def __post_init__(self) -> None:
    if self.mechanism not in CONDITIONING_MECHANISMS:
      raise ValueError(
        f"unknown conditioning mechanism {self.mechanism!r}; "
        f"expected one of {', '.join(CONDITIONING_MECHANISMS)}"
      )
    if self.encoder not in REFERENCE_ENCODERS:
      raise ValueError(
        f"unknown reference encoder {self.encoder!r}; "
        f"expected one of {', '.join(REFERENCE_ENCODERS)}"
      )
    if self.reference_resolution is not None and self.mechanism in REFERENCE_ALIGNED_MECHANISMS:
      raise ValueError(
        f"conditioning.reference_resolution is set but {self.mechanism!r} consumes the references "
        "as spatial input aligned to the symbol -- as extra channels, or through the image's own "
        "patch grid -- so they have to arrive at the symbol's resolution. Use a pooled-code "
        "mechanism (film, adaln, adaln_zero, hypernet_lora), or leave reference_resolution unset."
      )

    if self.scope not in CONDITIONING_SCOPES:
      raise ValueError(
        f"unknown conditioning scope {self.scope!r}; "
        f"expected one of {', '.join(CONDITIONING_SCOPES)}"
      )
    if self.k_max < 1:
      raise ValueError(f"k_max must be >= 1, got {self.k_max}")
    if self.k_eval is not None and self.k_eval < 0:
      raise ValueError(f"k_eval must be >= 0, got {self.k_eval}")
    if self.pilot_subset is not None:
      if not self.pilot_subset or any(i < 0 for i in self.pilot_subset):
        raise ValueError(f"pilot_subset must be non-empty non-negative indices, got {self.pilot_subset}")
    if self.embed_dim < 1:
      raise ValueError(f"embed_dim must be >= 1, got {self.embed_dim}")
    if self.aux_cn2_weight < 0:
      raise ValueError(f"aux_cn2_weight must be >= 0, got {self.aux_cn2_weight}")
    if self.init_scale < 0:
      raise ValueError(f"init_scale must be >= 0, got {self.init_scale}")
    if self.lora_rank < 1:
      raise ValueError(f"lora_rank must be >= 1, got {self.lora_rank}")
    if self.mechanism == "channel_concat" and self.aux_cn2_weight:
      raise ValueError(
        "channel_concat forms no conditioning embedding -- the references enter as input "
        "channels -- so there is nothing for an auxiliary Cn2 head to read"
      )
    if self.mechanism == "oracle_cn2" and self.aux_cn2_weight:
      raise ValueError(
        "oracle_cn2 already receives the true log Cn2; an auxiliary head predicting it "
        "would be trivially solved and would not regularise anything"
      )
    if self.stages is not None and not self.stages:
      raise ValueError(f"stages must be non-empty indices, got {self.stages}")

  def resolve_stages(self, num_stages: int) -> tuple[int, ...]:
    """Resolve stage indices against the actual number of stages in a backbone.

    Negative indices count backwards from the final stage (e.g. -1 is the last stage).
    """
    if self.stages is None:
      return tuple(range(num_stages))
    resolved = tuple(s if s >= 0 else num_stages + s for s in self.stages)
    if any(s < 0 or s >= num_stages for s in resolved):
      raise ValueError(
        f"conditioning.stages={self.stages} exceeds the {num_stages} stages of this backbone (resolved: {resolved})"
      )
    return resolved

  @property
  def enabled(self) -> bool:
    """Whether this model consumes conditioning at all."""
    return self.mechanism != "none"

  @property
  def needs_reference_images(self) -> bool:
    """Whether the data pipeline must supply reference *images*.

    ``oracle_cn2`` is the exception: it conditions on the true scalar turbulence strength and
    needs no reference measurement.  It is a ceiling, not a deployable receiver.
    """
    return self.enabled and self.mechanism != "oracle_cn2"

  @property
  def needs_pilots(self) -> bool:
    """Whether the dataset must carry pilot beams (only ``same_realization`` does)."""
    return self.needs_reference_images and self.scope == "same_realization"


#: Shared by every unconditional model, so ``model.conditioning`` is never ``None``.
NO_CONDITIONING = ConditioningConfig(mechanism="none")


# --------------------------------------------------------------------------- models


@dataclasses.dataclass(frozen=True, kw_only=True)
class ModelConfig(abc.ABC):
  """Base class for every architecture.

  Subclasses add their own hyperparameters, implement :meth:`build`, and register themselves
  with ``@MODELS.register("name")``.  Registration is what lets the test suite parameterise over
  every model in existence without a hand-maintained list.
  """

  #: What a class *is*.  The default is the subset code over the four study modes -- every
  #: non-empty subset, which is what the companion note describes.  ``num_modes`` and
  #: ``num_classes`` both follow from it, so there is one source of truth rather than three
  #: fields that can disagree, and ``validate_against_dataset`` can check the model's alphabet
  #: against the one the shards were generated with.
  alphabet: AlphabetSpec = dataclasses.field(default_factory=AlphabetSpec)
  head: HeadConfig = dataclasses.field(default_factory=HeadConfig)
  conditioning: ConditioningConfig = NO_CONDITIONING
  dropout: float = 0.0

  def __post_init__(self) -> None:
    if self.head.task == "multilabel" and not self.alphabet.build().is_binary:
      raise ValueError(
        f"the multilabel task predicts mode-presence bits, but {self.alphabet.describe()} "
        "is not a binary code -- its symbols carry amplitudes or phases that a bit pattern "
        "cannot express. Use task='classification' for this alphabet."
      )
    if not 0.0 <= self.dropout < 1.0:
      raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
    if self.conditioning.enabled and self.conditioning.mechanism not in self.supports:
      raise ValueError(
        f"{type(self).__name__} does not support conditioning mechanism "
        f"{self.conditioning.mechanism!r}; it supports {', '.join(sorted(self.supports))}"
      )

  @property
  def num_classes(self) -> int:
    """How many symbols the transmitter can send.

    Derived from the alphabet rather than stored.  When it was a field it had to be
    cross-checked against the mode count on every construction, and a config file could still
    write the two out of step; deriving it makes that disagreement unrepresentable.
    """
    return self.alphabet.num_classes

  @property
  def num_modes(self) -> int:
    """How many modes the transmitter can switch on."""
    return self.alphabet.num_modes

  # -- interface ---------------------------------------------------------

  @property
  @abc.abstractmethod
  def name(self) -> str:
    """The registry name of this architecture."""

  @property
  def supports(self) -> frozenset[str]:
    """Conditioning mechanisms this backbone can host.

    The mechanism-agnostic ones work anywhere; backbones extend this with the mechanisms that
    depend on their internal structure (per-channel FiLM for convnets, AdaLN and attention for
    transformers).
    """
    return frozenset({"none", "oracle_cn2", "bn_adapt", "hypernet_lora"})

  @abc.abstractmethod
  def build(self, *, rngs: nnx.Rngs) -> Classifier:
    """Instantiate the module this config describes."""

  def validate_for_input(self, height: int, width: int) -> None:
    """Raise if this architecture degenerates or explodes at ``height`` x ``width``.

    The default is permissive; backbones with a fixed downsampling factor or a patch-size
    divisibility requirement override it.
    """
    if height < 1 or width < 1:
      raise ValueError(f"input resolution must be positive, got {height}x{width}")

  @property
  def requires_conditioning(self) -> bool:
    """Whether the data pipeline must supply reference measurements."""
    return self.conditioning.needs_reference_images
