"""ConvNeXt.

A convnet built with the design choices that made transformers work: a large depthwise kernel, an
inverted bottleneck, one normalisation per block instead of one per convolution, and GELU.  It is
the right modern convolutional comparison for the ViT -- same training recipe, same data, no
attention -- which is what makes "the transformer wins" a claim about attention rather than about
seven years of unrelated architectural progress.

**LayerScale is what makes the depth trainable**, and it doubles as the natural conditioning site:
each block ends in a per-channel gain initialised near zero, so the block starts as the identity
and FiLM modulates the residual branch before that gain is applied.

The patchify stem is 2x2, not ImageNet's 4x4.  A 100px speckle pattern carries its information in
fine interference structure, and a 4x4 stem discards three quarters of it before the first block.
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
from csc.models.layers.conv import global_average_pool
from csc.models.layers.modulation import FiLM
from csc.models.protocol import ModelOutput
from csc.registry import MODELS

if TYPE_CHECKING:  # pragma: no cover
  from jaxtyping import Array, Bool, Float, Int

__all__ = ["ConvNeXt", "ConvNeXtConfig"]

_CONVNEXT_MECHANISMS = frozenset(
  {"none", "film", "oracle_cn2", "bn_adapt", "hypernet_lora", "channel_concat"}
)


class ConvNeXtBlock(nnx.Module):
  """7x7 depthwise, LayerNorm, 1x1 expand, GELU, 1x1 project, LayerScale, residual."""

  def __init__(
    self, features: int, *, expansion: int = 4, layer_scale: float = 1e-6, rngs: nnx.Rngs
  ) -> None:
    self.depthwise = nnx.Conv(
      features, features, (7, 7), padding="SAME", feature_group_count=features, rngs=rngs
    )
    self.norm = nnx.LayerNorm(features, rngs=rngs)
    self.expand = nnx.Linear(features, features * expansion, rngs=rngs)
    self.project = nnx.Linear(features * expansion, features, rngs=rngs)
    # Near-zero, so the block begins as the identity and depth costs nothing at step 0.
    self.gamma = nnx.Param(jnp.full((features,), layer_scale))

  def __call__(self, x: jax.Array, modulate=None) -> jax.Array:
    h = self.depthwise(x)
    h = self.norm(h)
    h = self.project(jax.nn.gelu(self.expand(h)))
    out = x + self.gamma[...] * h
    # Modulation goes on the block *output*, not on the residual branch.  LayerScale starts at
    # 1e-6, so a FiLM inside the branch would be multiplied by a millionth and the conditioning
    # would be undetectable at initialisation -- the gradient to the encoder starts at noise.
    return out if modulate is None else modulate(out)


class Downsample(nnx.Module):
  """LayerNorm then a strided 2x2 convolution, the ConvNeXt stage transition."""

  def __init__(self, in_features: int, out_features: int, *, rngs: nnx.Rngs) -> None:
    self.norm = nnx.LayerNorm(in_features, rngs=rngs)
    # SAME rather than the reference implementation's VALID: at 100px a VALID stride-2 step
    # drops the last row and column, and four of those quietly crop the aperture.
    self.conv = nnx.Conv(
      in_features, out_features, (2, 2), strides=(2, 2), padding="SAME", rngs=rngs
    )

  def __call__(self, x: jax.Array) -> jax.Array:
    return self.conv(self.norm(x))


@MODELS.register("convnext")
@dataclasses.dataclass(frozen=True, kw_only=True)
class ConvNeXtConfig(ModelConfig):
  """ConvNeXt-Tiny proportions, scaled down for a single-channel 100px input."""

  channels: tuple[int, ...] = (48, 96, 192, 384)
  blocks_per_stage: tuple[int, ...] = (2, 2, 6, 2)
  stem_patch: int = 2
  expansion: int = 4
  layer_scale: float = 1e-6
  in_channels: int = 1
  dropout: float = 0.0

  def __post_init__(self) -> None:
    super().__post_init__()
    if len(self.channels) != len(self.blocks_per_stage):
      raise ValueError(
        f"channels ({len(self.channels)}) and blocks_per_stage "
        f"({len(self.blocks_per_stage)}) must describe the same number of stages"
      )
    if self.stem_patch < 1:
      raise ValueError(f"stem_patch must be >= 1, got {self.stem_patch}")
    if self.expansion < 1:
      raise ValueError(f"expansion must be >= 1, got {self.expansion}")

  @property
  def name(self) -> str:
    return "convnext"

  @property
  def supports(self) -> frozenset[str]:
    return _CONVNEXT_MECHANISMS

  @property
  def downsample_factor(self) -> int:
    return self.stem_patch * 2 ** (len(self.channels) - 1)

  def validate_for_input(self, height: int, width: int) -> None:
    super().validate_for_input(height, width)
    smallest = min(height, width) // self.downsample_factor
    if smallest < 4:
      raise ValueError(
        f"{self.name} reduces by {self.downsample_factor}x, so a {height}x{width} input "
        f"leaves {smallest}px. Use at least {4 * self.downsample_factor}px."
      )

  def build(self, *, rngs: nnx.Rngs) -> ConvNeXt:
    return ConvNeXt(self, rngs=rngs)


class ConvNeXt(ConditionedBackbone):
  """The backbone described by :class:`ConvNeXtConfig`."""

  def __init__(self, config: ConvNeXtConfig, *, rngs: nnx.Rngs) -> None:
    self.config = config
    self.num_classes = config.num_classes
    self.num_modes = config.num_modes

    stem_channels = config.in_channels
    if config.conditioning.mechanism == "channel_concat":
      stem_channels += config.conditioning.k_max * config.in_channels

    self.stem = nnx.Conv(
      stem_channels,
      config.channels[0],
      (config.stem_patch, config.stem_patch),
      strides=(config.stem_patch, config.stem_patch),
      padding="VALID",
      rngs=rngs,
    )
    self.stem_norm = nnx.LayerNorm(config.channels[0], rngs=rngs)

    downsamples = [None]
    stages = []
    for index, (width, count) in enumerate(
      zip(config.channels, config.blocks_per_stage, strict=True)
    ):
      if index > 0:
        downsamples.append(Downsample(config.channels[index - 1], width, rngs=rngs))
      stages.append(
        nnx.List(
          [
            ConvNeXtBlock(
              width,
              expansion=config.expansion,
              layer_scale=config.layer_scale,
              rngs=rngs,
            )
            for _ in range(count)
          ]
        )
      )
    self.downsamples = nnx.List(downsamples)
    self.stages = nnx.List(stages)

    conditioning: ConditioningConfig = config.conditioning
    self.setup_conditioning(
      conditioning, config.in_channels, rngs=rngs, feature_dim=config.channels[-1]
    )

    if conditioning.mechanism in ("film", "oracle_cn2"):
      selected = set(conditioning.resolve_stages(len(config.channels)))
      self.film = nnx.List(
        [
          FiLM(conditioning.embed_dim, width, init_scale=conditioning.init_scale, rngs=rngs)
          if index in selected
          else None
          for index, width in enumerate(config.channels)
        ]
      )
    else:
      self.film = nnx.List([None] * len(config.channels))

    self.dropout = nnx.Dropout(config.dropout, rngs=rngs) if config.dropout > 0 else None
    self.final_norm = nnx.LayerNorm(config.channels[-1], rngs=rngs)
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
    """Forward pass of the ConvNeXt-Femto classifier.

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

    x = self.stem_norm(self.stem(x))
    for index, stage in enumerate(self.stages):
      downsample = self.downsamples[index]
      if downsample is not None:
        x = downsample(x)
      film = self.film[index]
      for position, block in enumerate(stage):
        modulate = None
        if film is not None and code is not None and position == len(stage) - 1:
          modulate = lambda h, f=film: f(h, code)  # noqa: E731
        x = block(x, modulate=modulate)

    features = self.condition_features(self.final_norm(global_average_pool(x)), code)
    if self.dropout is not None:
      features = self.dropout(features, deterministic=not train)
    logits, mode_logits = self.head(features)
    return ModelOutput(
      logits=logits,
      mode_logits=mode_logits,
      cond_embedding=code,
      cn2_pred=self.predict_cn2(code, train=train),
    )
