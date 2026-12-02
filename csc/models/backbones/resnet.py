"""ResNet-18 with GroupNorm.

The standard vision baseline, and the one a reviewer will ask about first.  Two deliberate
departures from the textbook version, both forced by this problem rather than by taste:

**GroupNorm, not BatchNorm.**  The batch here mixes turbulence levels by construction -- that is
the point of the mixture loader -- so batch statistics are an average over channel conditions that
no single sample experienced.  Worse, they make the prediction for one symbol depend on the others
in its batch, which is exactly the leak the ``bn_adapt`` control is meant to isolate as a
*deliberate* mechanism.  GroupNorm keeps every sample independent.

**No 7x7 stride-2 stem, and no max pool after it.**  ImageNet's stem throws away 4x resolution
immediately, which is sensible for a 224px photograph of a dog and destructive for a 100px speckle
pattern whose information is in fine interference structure.  The stem here is a single 3x3.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import nnx

from csc.configs.model import ConditioningConfig, ModelConfig
from csc.models.backbones.base import ConditionedBackbone
from csc.models.heads import build_head
from csc.models.layers.conv import global_average_pool, make_norm
from csc.models.layers.modulation import FiLM
from csc.models.protocol import ModelOutput
from csc.registry import MODELS

if TYPE_CHECKING:  # pragma: no cover
  from jaxtyping import Array, Bool, Float, Int

__all__ = ["ResNet", "ResNetConfig"]

_RESNET_MECHANISMS = frozenset(
  {"none", "film", "oracle_cn2", "bn_adapt", "hypernet_lora", "channel_concat"}
)


class BasicBlock(nnx.Module):
  """Two 3x3 convolutions and a residual connection.

  The second norm is **zero-initialised on its scale**, so the block starts as the identity.  A
  deep stack that begins as a no-op trains from a well-conditioned point rather than from a random
  function of its depth, which is most of why ResNets train at all.
  """

  def __init__(
    self, in_features: int, out_features: int, *, stride: int, groups: int, rngs: nnx.Rngs
  ) -> None:
    self.conv1 = nnx.Conv(
      in_features, out_features, (3, 3), strides=(stride, stride), padding="SAME", rngs=rngs
    )
    self.norm1 = make_norm(out_features, groups, rngs=rngs)
    self.conv2 = nnx.Conv(out_features, out_features, (3, 3), padding="SAME", rngs=rngs)
    self.norm2 = make_norm(out_features, groups, rngs=rngs)
    self.norm2.scale[...] = jnp.zeros_like(self.norm2.scale[...])

    self.projection = (
      nnx.Conv(
        in_features,
        out_features,
        (1, 1),
        strides=(stride, stride),
        padding="SAME",
        use_bias=False,
        rngs=rngs,
      )
      if stride != 1 or in_features != out_features
      else None
    )

  def __call__(self, x: jax.Array, modulate=None) -> jax.Array:
    shortcut = x if self.projection is None else self.projection(x)
    h = jax.nn.relu(self.norm1(self.conv1(x)))
    h = self.norm2(self.conv2(h))
    if modulate is not None:
      h = modulate(h)
    return jax.nn.relu(shortcut + h)


@MODELS.register("resnet18_gn")
@dataclasses.dataclass(frozen=True, kw_only=True)
class ResNetConfig(ModelConfig):
  """ResNet-18: four stages of two basic blocks, widths ``(64, 128, 256, 512)``."""

  channels: tuple[int, ...] = (64, 128, 256, 512)
  blocks_per_stage: tuple[int, ...] = (2, 2, 2, 2)
  stem_features: int = 64
  norm_groups: int = 8
  in_channels: int = 1
  dropout: float = 0.0

  def __post_init__(self) -> None:
    super().__post_init__()
    if len(self.channels) != len(self.blocks_per_stage):
      raise ValueError(
        f"channels ({len(self.channels)}) and blocks_per_stage "
        f"({len(self.blocks_per_stage)}) must describe the same number of stages"
      )
    if any(c % self.norm_groups for c in (*self.channels, self.stem_features)):
      raise ValueError(
        f"every width must be divisible by norm_groups={self.norm_groups}; "
        f"got {(self.stem_features, *self.channels)}"
      )

  @property
  def name(self) -> str:
    return "resnet18_gn"

  @property
  def supports(self) -> frozenset[str]:
    return _RESNET_MECHANISMS

  @property
  def downsample_factor(self) -> int:
    """Stride 2 on every stage but the first; no ImageNet stem to throw away 4x up front."""
    return 2 ** (len(self.channels) - 1)

  def validate_for_input(self, height: int, width: int) -> None:
    super().validate_for_input(height, width)
    smallest = min(height, width) // self.downsample_factor
    if smallest < 4:
      raise ValueError(
        f"{self.name} reduces by {self.downsample_factor}x, so a {height}x{width} input "
        f"leaves {smallest}px. Use at least {4 * self.downsample_factor}px or fewer stages."
      )

  def build(self, *, rngs: nnx.Rngs) -> ResNet:
    return ResNet(self, rngs=rngs)


class ResNet(ConditionedBackbone):
  """The backbone described by :class:`ResNetConfig`."""

  def __init__(self, config: ResNetConfig, *, rngs: nnx.Rngs) -> None:
    self.config = config
    self.num_classes = config.num_classes
    self.num_modes = config.num_modes

    stem_channels = config.in_channels
    if config.conditioning.mechanism == "channel_concat":
      stem_channels += config.conditioning.k_max * config.in_channels

    self.stem = nnx.Conv(
      stem_channels, config.stem_features, (3, 3), padding="SAME", rngs=rngs
    )
    self.stem_norm = make_norm(config.stem_features, config.norm_groups, rngs=rngs)

    stages = []
    in_features = config.stem_features
    for index, (width, count) in enumerate(
      zip(config.channels, config.blocks_per_stage, strict=True)
    ):
      blocks = []
      for block_index in range(count):
        blocks.append(
          BasicBlock(
            in_features,
            width,
            # The first stage keeps full resolution; the rest halve it.
            stride=2 if (block_index == 0 and index > 0) else 1,
            groups=config.norm_groups,
            rngs=rngs,
          )
        )
        in_features = width
      stages.append(nnx.List(blocks))
    self.stages = nnx.List(stages)

    conditioning: ConditioningConfig = config.conditioning
    self.setup_conditioning(
      conditioning, config.in_channels, rngs=rngs, feature_dim=config.channels[-1]
    )

    if conditioning.mechanism in ("film", "oracle_cn2"):
      selected = set(conditioning.resolve_stages(len(config.channels)))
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

    self.dropout = nnx.Dropout(config.dropout, rngs=rngs) if config.dropout > 0 else None
    self.head = build_head(
      config.head,
      config.channels[-1],
      config.num_classes,
      num_modes=config.num_modes,
      bit_table=config.alphabet.build().bits(),
      rngs=rngs,
    )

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
    """Forward pass of the ResNet classifier.

    Args:
      x: Observed optical intensity image batch of shape ``(B, H, W, C)`` to classify.
      cond: Reference pilot measurements of shape ``(B, K, H, W, C)``, or a dictionary packaging
        conditioning fields ``{'cond': ..., 'cond_chars': ..., 'cond_mask': ..., ...}``.
      cond_chars: Known transmitted character/identity of the pilots (e.g. mode indices
        ``(B, K)`` or modal coefficient vectors ``(B, K, M)``).
      cond_mask: Boolean mask of shape ``(B, K)`` indicating valid reference slots (vs padding).
      cond_scalar: Optional scalar conditioning array of shape ``(B,)`` (e.g. true log10 Cn2).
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

    x = jax.nn.relu(self.stem_norm(self.stem(x)))
    for index, stage in enumerate(self.stages):
      film = self.film[index]
      for position, block in enumerate(stage):
        # Modulate once per stage, on its last block, so a stage is one conditioning site.
        modulate = None
        if film is not None and code is not None and position == len(stage) - 1:
          modulate = lambda h, f=film: f(h, code)  # noqa: E731
        x = block(x, modulate=modulate)

    features = self.condition_features(global_average_pool(x), code)
    if self.dropout is not None:
      features = self.dropout(features, deterministic=not train)
    logits, mode_logits = self.head(features)
    return ModelOutput(
      logits=logits,
      mode_logits=mode_logits,
      cond_embedding=code,
      cn2_pred=self.predict_cn2(code, train=train),
    )
