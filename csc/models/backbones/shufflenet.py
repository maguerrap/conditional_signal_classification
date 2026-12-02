"""ShuffleNetV2.

Every normalisation is sized by the tensor it actually normalises rather than by the block's input
width.  The two are equal only while ``out_channels == 2 * in_channels``, which holds for the
doubling stage widths but not in general, so ``test_shufflenet_widths`` builds a non-doubling
configuration to keep the two from being conflated again.

As with the CNN, one class covers both the plain and the FiLM-conditioned variants.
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
from csc.models.layers.conv import (
  ConvBlock,
  channel_shuffle,
  global_average_pool,
  make_norm,
  max_pool,
)
from csc.models.layers.modulation import FiLM
from csc.models.protocol import ModelOutput
from csc.registry import MODELS

if TYPE_CHECKING:  # pragma: no cover
  from jaxtyping import Array, Bool, Float, Int

__all__ = ["ShuffleNetV2", "ShuffleNetV2Block", "ShuffleNetV2Config"]

_SHUFFLENET_MECHANISMS = frozenset(
  {"none", "film", "oracle_cn2", "bn_adapt", "hypernet_lora", "channel_concat"}
)


class ShuffleNetV2Block(nnx.Module):
  """One ShuffleNetV2 unit.

  ``stride=1`` splits the channels, leaves half untouched, and processes the other half -- the
  cheap path.  ``stride=2`` downsamples both branches and concatenates, so the block doubles the
  channel count while halving the spatial extent.
  """

  def __init__(
    self,
    in_features: int,
    out_features: int,
    *,
    stride: int,
    norm_groups: int = 1,
    rngs: nnx.Rngs,
  ) -> None:
    if stride not in (1, 2):
      raise ValueError(f"stride must be 1 or 2, got {stride}")
    branch = out_features // 2
    if out_features % 2:
      raise ValueError(f"out_features must be even, got {out_features}")
    if stride == 1 and in_features != out_features:
      raise ValueError(
        f"a stride-1 block passes half its input through unchanged, so in_features "
        f"({in_features}) must equal out_features ({out_features})"
      )

    self.stride = stride
    self.branch_features = branch
    self.out_features = out_features

    if stride == 2:
      # The shortcut branch also has to downsample, so it gets its own depthwise conv.
      self.shortcut_dw = nnx.Conv(
        in_features,
        in_features,
        (3, 3),
        strides=(2, 2),
        padding="SAME",
        feature_group_count=in_features,
        use_bias=False,
        rngs=rngs,
      )
      self.shortcut_norm_dw = make_norm(in_features, norm_groups, rngs=rngs)
      self.shortcut_pw = nnx.Conv(in_features, branch, (1, 1), use_bias=False, rngs=rngs)
      self.shortcut_norm_pw = make_norm(branch, norm_groups, rngs=rngs)
      main_in = in_features
    else:
      self.shortcut_dw = None
      self.shortcut_norm_dw = None
      self.shortcut_pw = None
      self.shortcut_norm_pw = None
      main_in = in_features // 2

    self.main_pw_in = nnx.Conv(main_in, branch, (1, 1), use_bias=False, rngs=rngs)
    # Sized by the tensor it normalises -- `branch`, the output of `main_pw_in` -- not by the
    # block's input width.  This is the B6 fix.
    self.main_norm_in = make_norm(branch, norm_groups, rngs=rngs)
    self.main_dw = nnx.Conv(
      branch,
      branch,
      (3, 3),
      strides=(stride, stride),
      padding="SAME",
      feature_group_count=branch,
      use_bias=False,
      rngs=rngs,
    )
    self.main_norm_dw = make_norm(branch, norm_groups, rngs=rngs)
    self.main_pw_out = nnx.Conv(branch, branch, (1, 1), use_bias=False, rngs=rngs)
    self.main_norm_out = make_norm(branch, norm_groups, rngs=rngs)

  def __call__(self, x: jax.Array) -> jax.Array:
    if self.stride == 1:
      half = x.shape[-1] // 2
      shortcut, main = x[..., :half], x[..., half:]
    else:
      shortcut, main = x, x
      shortcut = self.shortcut_norm_dw(self.shortcut_dw(shortcut))
      shortcut = jax.nn.relu(self.shortcut_norm_pw(self.shortcut_pw(shortcut)))

    main = jax.nn.relu(self.main_norm_in(self.main_pw_in(main)))
    main = self.main_norm_dw(self.main_dw(main))
    main = jax.nn.relu(self.main_norm_out(self.main_pw_out(main)))

    return channel_shuffle(jnp.concatenate([shortcut, main], axis=-1))


@MODELS.register("shufflenet")
@dataclasses.dataclass(frozen=True, kw_only=True)
class ShuffleNetV2Config(ModelConfig):
  """Lightweight backbone: a strided stem, then three stages of shuffle blocks.

  Defaults are the reference network: a 24-channel stride-2 stem, a stride-2 max pool, stages
  of width ``(48, 96, 192)`` with two blocks each, and a 512-channel 1x1 projection before global
  pooling.
  """

  stem_features: int = 24
  stem_stride: int = 2
  stem_pool: bool = True
  stage_features: tuple[int, ...] = (48, 96, 192)
  blocks_per_stage: int = 2
  final_features: int = 512
  norm_groups: int = 1
  in_channels: int = 1
  dropout: float = 0.5

  def __post_init__(self) -> None:
    super().__post_init__()
    if not self.stage_features:
      raise ValueError("stage_features must be non-empty")
    if any(f % 2 for f in self.stage_features):
      raise ValueError(f"stage widths must be even, got {self.stage_features}")
    if self.blocks_per_stage < 1:
      raise ValueError("blocks_per_stage must be >= 1")
    if self.stem_stride not in (1, 2):
      raise ValueError(f"stem_stride must be 1 or 2, got {self.stem_stride}")

  @property
  def name(self) -> str:
    return "shufflenet"

  @property
  def supports(self) -> frozenset[str]:
    return _SHUFFLENET_MECHANISMS

  @property
  def downsample_factor(self) -> int:
    """Stem stride, optional pool, then one stride-2 block per stage."""
    factor = self.stem_stride * (2 if self.stem_pool else 1)
    return factor * 2 ** len(self.stage_features)

  def validate_for_input(self, height: int, width: int) -> None:
    super().validate_for_input(height, width)
    smallest = min(height, width) // self.downsample_factor
    if smallest < 2:
      raise ValueError(
        f"{self.name} reduces the input {self.downsample_factor}x (stem stride "
        f"{self.stem_stride}, pool={self.stem_pool}, "
        f"{len(self.stage_features)} stages), so "
        f"a {height}x{width} input collapses to a {smallest}px feature map. Set "
        f"stem_stride=1 or stem_pool=False for low-resolution data, or use at least "
        f"{2 * self.downsample_factor}px."
      )

  def build(self, *, rngs: nnx.Rngs) -> ShuffleNetV2:
    return ShuffleNetV2(self, rngs=rngs)


class ShuffleNetV2(ConditionedBackbone):
  """The backbone described by :class:`ShuffleNetV2Config`."""

  def __init__(self, config: ShuffleNetV2Config, *, rngs: nnx.Rngs) -> None:
    self.config = config
    self.num_classes = config.num_classes
    self.num_modes = config.num_modes
    self.stem_pool = config.stem_pool

    stem_channels = config.in_channels
    if config.conditioning.mechanism == "channel_concat":
      stem_channels += config.conditioning.k_max * config.in_channels

    self.stem = ConvBlock(
      stem_channels,
      config.stem_features,
      stride=config.stem_stride,
      norm_groups=config.norm_groups,
      use_bias=False,
      rngs=rngs,
    )

    stages = []
    in_features = config.stem_features
    for width in config.stage_features:
      blocks = [
        ShuffleNetV2Block(in_features, width, stride=2, norm_groups=config.norm_groups, rngs=rngs)
      ]
      blocks += [
        ShuffleNetV2Block(width, width, stride=1, norm_groups=config.norm_groups, rngs=rngs)
        for _ in range(config.blocks_per_stage - 1)
      ]
      stages.append(nnx.List(blocks))
      in_features = width
    self.stages = nnx.List(stages)

    self.final = ConvBlock(
      in_features,
      config.final_features,
      kernel_size=1,
      norm_groups=config.norm_groups,
      use_bias=False,
      rngs=rngs,
    )

    conditioning: ConditioningConfig = config.conditioning
    self.setup_conditioning(
      conditioning, config.in_channels, rngs=rngs, feature_dim=config.final_features
    )

    # Modulation is applied after the stem and after each stage: the points where the channel
    # width changes, so a per-channel scale and shift has a distinct set of channels to act on.
    if conditioning.mechanism in ("film", "oracle_cn2"):
      widths = [config.stem_features, *config.stage_features]
      selected = set(conditioning.resolve_stages(len(widths)))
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
          for index, width in enumerate(widths)
        ]
      )
    else:
      self.film = nnx.List([None] * (1 + len(config.stage_features)))

    self.dropout = nnx.Dropout(config.dropout, rngs=rngs) if config.dropout > 0 else None
    self.head = build_head(
      config.head,
      config.final_features,
      config.num_classes,
      num_modes=config.num_modes,
      bit_table=config.alphabet.build().bits(),
      rngs=rngs,
    )

  def _modulate(self, x: jax.Array, index: int, code: jax.Array | None) -> jax.Array:
    film = self.film[index]
    if film is None or code is None:
      return x
    return film(x, code)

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
    """Forward pass of the ShuffleNet-V2 classifier.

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

    x = self.stem(x)
    if self.stem_pool:
      x = max_pool(x, window=3, stride=2, padding="SAME")
    x = self._modulate(x, 0, code)

    for index, stage in enumerate(self.stages):
      for block in stage:
        x = block(x)
      x = self._modulate(x, index + 1, code)

    features = self.condition_features(global_average_pool(self.final(x)), code)
    if self.dropout is not None:
      features = self.dropout(features, deterministic=not train)
    logits, mode_logits = self.head(features)

    cn2_pred = self.predict_cn2(code, train=train)

    return ModelOutput(
      logits=logits,
      mode_logits=mode_logits,
      cond_embedding=code,
      cn2_pred=cn2_pred,
    )
