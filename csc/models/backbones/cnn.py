"""The baseline convolutional backbone.

The conditional and unconditional networks are one class, because they differ only in whether a
modulation step runs between normalisation and activation.  The mechanism is a field:
``conditioning.mechanism="none"`` gives the plain network, ``"film"`` inserts per-stage modulation,
``"oracle_cn2"`` drives the same modulation from the true turbulence strength, and ``"bn_adapt"``
needs no parameters at all.

Two conventions it shares with every other backbone here:

* **NHWC, batch-first.**  No ``jax.vmap`` wrapper at the call site, and the layout cuDNN wants.
* **Raw logits, not log-softmax.**  Normalising inside the model rules out temperature scaling and
  makes label smoothing wrong; it belongs in the loss and the metrics.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from flax import nnx

from csc.configs.model import ConditioningConfig, ModelConfig
from csc.models.backbones.base import ConditionedBackbone
from csc.models.heads import build_head
from csc.models.layers.conv import ConvBlock, global_average_pool, max_pool
from csc.models.layers.mlp import MLP
from csc.models.layers.modulation import FiLM
from csc.models.protocol import ModelOutput
from csc.registry import MODELS

if TYPE_CHECKING:  # pragma: no cover
  from jaxtyping import Array, Bool, Float, Int

__all__ = ["CNN", "CNNConfig"]

#: Mechanisms this backbone can host.  FiLM is per-channel, so it fits a convnet naturally;
#: token-level mechanisms (AdaLN, cross-attention, sequence concatenation) do not.
_CNN_MECHANISMS = frozenset(
  {"none", "film", "oracle_cn2", "bn_adapt", "hypernet_lora", "channel_concat"}
)


@MODELS.register("cnn")
@dataclasses.dataclass(frozen=True, kw_only=True)
class CNNConfig(ModelConfig):
  """Four convolutional stages, global average pooling, an MLP head.

  Defaults are the reference architecture: channels ``(20, 40, 80, 160)``, GroupNorm with 4
  groups, 2x2 max pooling after each stage, and an ``160 -> 80 -> 40 -> 15`` head.
  """

  channels: tuple[int, ...] = (20, 40, 80, 160)
  norm_groups: int = 4
  mlp_hidden: tuple[int, ...] = (80, 40)
  in_channels: int = 1
  dropout: float = 0.5

  def __post_init__(self) -> None:
    super().__post_init__()
    if not self.channels:
      raise ValueError("channels must be non-empty")
    if any(c < 1 for c in self.channels):
      raise ValueError(f"channel widths must be positive, got {self.channels}")

  @property
  def name(self) -> str:
    return "cnn"

  @property
  def supports(self) -> frozenset[str]:
    return _CNN_MECHANISMS

  @property
  def downsample_factor(self) -> int:
    """Total spatial reduction: one 2x2 max pool per stage."""
    return 2 ** len(self.channels)

  def validate_for_input(self, height: int, width: int) -> None:
    super().validate_for_input(height, width)
    smallest = min(height, width) // self.downsample_factor
    if smallest < 4:
      raise ValueError(
        f"{self.name} pools {len(self.channels)} times ({self.downsample_factor}x total), "
        f"so a {height}x{width} input leaves a {smallest}px feature map. Global average "
        f"pooling over that averages almost nothing. Use at least "
        f"{4 * self.downsample_factor}px, or reduce the number of stages."
      )

  def build(self, *, rngs: nnx.Rngs) -> CNN:
    return CNN(self, rngs=rngs)


class CNN(ConditionedBackbone):
  """The backbone described by :class:`CNNConfig`."""

  def __init__(self, config: CNNConfig, *, rngs: nnx.Rngs) -> None:
    self.config = config
    self.num_classes = config.num_classes
    self.num_modes = config.num_modes

    # ``channel_concat`` feeds the references in as extra input channels, so the stem is wider
    # by k_max of them.  Every other mechanism leaves the input alone.
    stem_channels = config.in_channels
    if config.conditioning.mechanism == "channel_concat":
      stem_channels += config.conditioning.k_max * config.in_channels

    widths = [stem_channels, *config.channels]
    self.blocks = nnx.List(
      [
        ConvBlock(widths[i], widths[i + 1], norm_groups=config.norm_groups, rngs=rngs)
        for i in range(len(widths) - 1)
      ]
    )

    conditioning: ConditioningConfig = config.conditioning
    self.setup_conditioning(
      conditioning, config.in_channels, rngs=rngs, feature_dim=config.channels[-1]
    )

    # A FiLM generator per stage, but only for the stages the config selects.  Restricting
    # modulation to the deeper stages is a real ablation: early features are largely generic
    # edge detectors and conditioning them mostly wastes parameters.
    if conditioning.mechanism in ("film", "oracle_cn2"):
      selected = set(conditioning.resolve_stages(len(config.channels)))
      # One slot per stage, `None` where conditioning is not applied, so the forward pass
      # indexes positionally instead of carrying a dict through the pytree.
      self.film = nnx.List(
        [
          FiLM(
            conditioning.embed_dim,
            width,
            init_scale=conditioning.init_scale,
            rngs=rngs,
          )
          if index in selected
          else None
          for index, width in enumerate(config.channels)
        ]
      )
    else:
      self.film = nnx.List([None] * len(config.channels))

    # The trunk ends at the last hidden width and the head does the final projection, so the
    # layer sequence is `160 -> 80 -> 40 -> 15` rather than one layer more.
    # `activate_output=True` puts the ReLU and the dropout after fc2, immediately before the
    # classifier, so the representation the head sees is the activated one.
    trunk_out = config.mlp_hidden[-1] if config.mlp_hidden else config.channels[-1]
    self.head_trunk = MLP(
      config.channels[-1],
      config.mlp_hidden[:-1],
      trunk_out,
      dropout=config.dropout,
      activate_output=bool(config.mlp_hidden),
      rngs=rngs,
    )
    self.head = build_head(
      config.head,
      trunk_out,
      config.num_classes,
      num_modes=config.num_modes,
      bit_table=config.alphabet.build().bits(),
      rngs=rngs,
    )

  # -- forward -----------------------------------------------------------

  def __call__(
    self,
    x: Float[Array, "B H W C"],
    *,
    cond: Float[Array, "B K H W C"] | dict | None = None,
    cond_chars: Int[Array, "B K"] | Float[Array, "B K M"] | None = None,
    cond_mask: Bool[Array, "B K"] | None = None,
    cond_scalar: Float[Array, " B"] | None = None,
    cond_pool: Float[Array, "P H W C"] | None = None,
    cond_index: Int[Array, "B K"] | None = None,
    train: bool = False,
  ) -> ModelOutput:
    """Forward pass of the standard convolutional classifier.

    Args:
      x: Observed optical intensity image batch of shape ``(B, H, W, C)`` to classify.
      cond: Reference pilot measurements of shape ``(B, K, H, W, C)``, or a dictionary packaging
        conditioning fields ``{'cond': ..., 'cond_chars': ..., 'cond_mask': ..., ...}``.
      cond_chars: Known transmitted character/identity of the pilots (e.g. mode indices
        ``(B, K)`` or modal coefficient vectors ``(B, K, M)``). Bound with each pilot observation
        to preserve pair correspondence before set pooling.
      cond_mask: Boolean mask of shape ``(B, K)`` indicating valid reference slots (vs padding),
        ensuring variable K never triggers XLA recompilation.
      cond_scalar: Scalar side-information of shape ``(B,)`` (e.g. true log10 Cn2 for oracle ceiling).
      cond_pool: Deduplicated reference pool of shape ``(P, H, W, C)`` shared across the batch.
      cond_index: Integer indices of shape ``(B, K)`` selecting each slot from ``cond_pool``.
      train: Whether the forward pass runs in training mode.

    Returns:
      A :class:`~csc.models.protocol.ModelOutput` container carrying symbol logits,
      optional mode logits, pooled conditioning embedding, and auxiliary Cn2 prediction.
    """
    cond, cond_mask, cond_scalar, cond_pool, cond_index, cond_chars = self.unpack_conditioning(
      cond, cond_mask, cond_scalar, cond_pool, cond_index, cond_chars
    )
    code = self.encode_cond(
      cond, cond_mask, cond_scalar, cond_pool, cond_index, cond_chars=cond_chars, train=train
    )
    x = self.adapt_input(x, cond, cond_mask)
    x = self.concat_references(x, cond, cond_mask)

    for index, block in enumerate(self.blocks):
      film = self.film[index]
      modulate = None
      if film is not None and code is not None:
        modulate = lambda h, f=film: f(h, code)  # noqa: E731
      x = max_pool(block(x, modulate=modulate), window=2)

    pooled = self.condition_features(global_average_pool(x), code)
    features = self.head_trunk(pooled, train=train)
    logits, mode_logits = self.head(features)

    return ModelOutput(
      logits=logits,
      mode_logits=mode_logits,
      cond_embedding=code,
      cn2_pred=self.predict_cn2(code, train=train),
    )
