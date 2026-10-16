"""Swin: attention inside shifted local windows.

The reason to try it here is physical rather than fashionable.  Turbulence-induced speckle is
**locally correlated**: the field decorrelates over roughly the Fried length, so most of the
mutual information between two pixels lives at short range.  Global attention spends its whole
quadratic budget discovering that, while window attention assumes it and spends the parameters on
resolution instead.

The shift is what stops the windows from becoming independent images.  Alternate blocks displace
the window grid by half a window, so a feature that straddles a boundary in one block sits inside a
window in the next, and information crosses the partition without any block paying the global cost.

**Masking is omitted at the shifted step** and the boundary is handled by rolling the feature map
instead.  Rolling wraps the aperture's opposite edges into the same window, which is physically
wrong -- they are not adjacent -- but those pixels are outside the beam at every resolution this
study uses, so the wrap joins two regions that are both essentially zero.  That is a real
approximation and it is written down here rather than discovered later.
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
from csc.models.layers.attention import TransformerBlock
from csc.models.protocol import ModelOutput
from csc.registry import MODELS

if TYPE_CHECKING:  # pragma: no cover
  from jaxtyping import Array, Bool, Float, Int

__all__ = ["Swin", "SwinConfig", "merge_patches", "window_partition", "window_reverse"]

#: FiLM is deliberately absent.  It is a per-channel affine, which on a token sequence means
#: modulating the embedding dimension uniformly across positions -- AdaLN does exactly that and
#: more, inside the block where it belongs.  Declaring support for a mechanism the forward pass
#: ignores is worse than not supporting it: the model looks conditional and behaves unconditionally.
_SWIN_MECHANISMS = frozenset(
  {"none", "adaln", "adaln_zero", "oracle_cn2", "bn_adapt", "hypernet_lora", "channel_concat"}
)


def window_partition(x: jax.Array, window: int) -> tuple[jax.Array, tuple[int, int]]:
  """``(B, H, W, C)`` -> ``(B * n_windows, window * window, C)``."""
  batch, height, width, channels = x.shape
  if height % window or width % window:
    raise ValueError(f"window {window} does not tile a {height}x{width} feature map")
  grid = (height // window, width // window)
  x = x.reshape(batch, grid[0], window, grid[1], window, channels)
  x = x.transpose(0, 1, 3, 2, 4, 5)
  return x.reshape(batch * grid[0] * grid[1], window * window, channels), grid


def window_reverse(windows: jax.Array, window: int, grid: tuple[int, int], batch: int) -> jax.Array:
  """The inverse of :func:`window_partition`."""
  channels = windows.shape[-1]
  x = windows.reshape(batch, grid[0], grid[1], window, window, channels)
  x = x.transpose(0, 1, 3, 2, 4, 5)
  return x.reshape(batch, grid[0] * window, grid[1] * window, channels)


def merge_patches(x: jax.Array) -> jax.Array:
  """Concatenate each 2x2 neighbourhood into the channel axis, halving the resolution."""
  batch, height, width, channels = x.shape
  if height % 2 or width % 2:
    x = x[:, : height - height % 2, : width - width % 2]
    height, width = x.shape[1], x.shape[2]
  x = x.reshape(batch, height // 2, 2, width // 2, 2, channels)
  x = x.transpose(0, 1, 3, 2, 4, 5)
  return x.reshape(batch, height // 2, width // 2, 4 * channels)


class PatchMerging(nnx.Module):
  """The Swin stage transition: 2x2 merge, LayerNorm, linear projection."""

  def __init__(self, in_features: int, out_features: int, *, rngs: nnx.Rngs) -> None:
    self.norm = nnx.LayerNorm(4 * in_features, rngs=rngs)
    self.reduce = nnx.Linear(4 * in_features, out_features, use_bias=False, rngs=rngs)

  def __call__(self, x: jax.Array) -> jax.Array:
    return self.reduce(self.norm(merge_patches(x)))


class SwinBlock(nnx.Module):
  """One window-attention block, optionally with the window grid shifted."""

  def __init__(
    self,
    dim: int,
    *,
    num_heads: int,
    window: int,
    shift: int,
    mlp_ratio: float,
    dropout: float,
    mode: str,
    cond_dim: int | None,
    init_scale: float,
    rngs: nnx.Rngs,
  ) -> None:
    self.window = window
    self.shift = shift
    self.block = TransformerBlock(
      dim,
      num_heads,
      mlp_ratio=mlp_ratio,
      dropout=dropout,
      mode=mode,
      cond_dim=cond_dim,
      # Forwarded, not defaulted: AdaLN-Zero's gate starts at zero, so a block that does not
      # receive the config's init_scale is conditioned by a path with no gradient -- it looks
      # wired and never learns to use the references.
      init_scale=init_scale,
      rngs=rngs,
    )

  def __call__(self, x: jax.Array, code: jax.Array | None, *, train: bool) -> jax.Array:
    batch = x.shape[0]
    if self.shift:
      x = jnp.roll(x, shift=(-self.shift, -self.shift), axis=(1, 2))

    windows, grid = window_partition(x, self.window)
    # Every window of every image is an independent sequence, so the conditioning code has to
    # be repeated across the windows of the image it belongs to.
    window_code = None
    if code is not None:
      window_code = jnp.repeat(code, grid[0] * grid[1], axis=0)
    windows = self.block(windows, cond=window_code, train=train)

    x = window_reverse(windows, self.window, grid, batch)
    if self.shift:
      x = jnp.roll(x, shift=(self.shift, self.shift), axis=(1, 2))
    return x


@MODELS.register("swin")
@dataclasses.dataclass(frozen=True, kw_only=True)
class SwinConfig(ModelConfig):
  """Swin-Tiny proportions, scaled to a single-channel 100px input."""

  resolution: int = 100
  patch_size: int = 5
  dim: int = 96
  blocks_per_stage: tuple[int, ...] = (2, 2, 6)
  num_heads: tuple[int, ...] = (3, 6, 12)
  window: int = 5
  mlp_ratio: float = 4.0
  in_channels: int = 1
  dropout: float = 0.0

  def __post_init__(self) -> None:
    super().__post_init__()
    if len(self.blocks_per_stage) != len(self.num_heads):
      raise ValueError(
        f"blocks_per_stage ({len(self.blocks_per_stage)}) and num_heads "
        f"({len(self.num_heads)}) must describe the same number of stages"
      )
    if any(count % 2 for count in self.blocks_per_stage):
      raise ValueError(
        f"every stage needs an even number of blocks so each unshifted block is followed "
        f"by a shifted one; got {self.blocks_per_stage}. Without the pair, the windows "
        "never exchange information and the stage is a set of independent images."
      )
    if self.window < 1:
      raise ValueError(f"window must be >= 1, got {self.window}")
    for index, heads in enumerate(self.num_heads):
      width = self.dim * 2**index
      if width % heads:
        raise ValueError(f"stage {index} has width {width} which is not divisible by {heads} heads")

  @property
  def name(self) -> str:
    return "swin"

  @property
  def supports(self) -> frozenset[str]:
    return _SWIN_MECHANISMS

  def tokens_per_side(self, resolution: int) -> int:
    return resolution // self.patch_size

  def validate_for_input(self, height: int, width: int) -> None:
    super().validate_for_input(height, width)
    if height != width:
      raise ValueError(f"{self.name} expects square input, got {height}x{width}")
    if height % self.patch_size:
      raise ValueError(f"{self.name}: patch_size={self.patch_size} does not divide {height}px")
    side = self.tokens_per_side(height)
    for index in range(len(self.blocks_per_stage)):
      if side % self.window:
        raise ValueError(
          f"{self.name}: stage {index} has a {side}x{side} token grid, which "
          f"window={self.window} does not tile. Choose a resolution, patch size and "
          "window whose token grid stays divisible through every stage."
        )
      side //= 2
    if side < 1:
      raise ValueError(
        f"{self.name}: {len(self.blocks_per_stage)} stages exhaust a "
        f"{self.tokens_per_side(height)}-token grid"
      )

  def build(self, *, rngs: nnx.Rngs) -> Swin:
    return Swin(self, rngs=rngs)


class Swin(ConditionedBackbone):
  """The backbone described by :class:`SwinConfig`."""

  def __init__(self, config: SwinConfig, *, rngs: nnx.Rngs) -> None:
    self.config = config
    self.num_classes = config.num_classes
    self.num_modes = config.num_modes
    config.validate_for_input(config.resolution, config.resolution)

    stem_channels = config.in_channels
    if config.conditioning.mechanism == "channel_concat":
      stem_channels += config.conditioning.k_max * config.in_channels

    self.patch = nnx.Conv(
      stem_channels,
      config.dim,
      (config.patch_size, config.patch_size),
      strides=(config.patch_size, config.patch_size),
      padding="VALID",
      rngs=rngs,
    )
    self.patch_norm = nnx.LayerNorm(config.dim, rngs=rngs)

    conditioning: ConditioningConfig = config.conditioning
    self.mechanism = conditioning.mechanism
    mode = conditioning.mechanism if conditioning.mechanism in ("adaln", "adaln_zero") else "none"
    selected = set(conditioning.resolve_stages(len(config.blocks_per_stage)))

    stages, merges = [], [None]
    for index, (count, heads) in enumerate(
      zip(config.blocks_per_stage, config.num_heads, strict=True)
    ):
      stage_mode = mode if index in selected else "none"
      width = config.dim * 2**index
      if index > 0:
        merges.append(PatchMerging(config.dim * 2 ** (index - 1), width, rngs=rngs))
      stages.append(
        nnx.List(
          [
            SwinBlock(
              width,
              num_heads=heads,
              window=config.window,
              # Alternate: even blocks see the grid, odd blocks see it shifted.
              shift=0 if position % 2 == 0 else config.window // 2,
              mlp_ratio=config.mlp_ratio,
              dropout=config.dropout,
              mode=stage_mode,
              cond_dim=conditioning.embed_dim if stage_mode != "none" else None,
              init_scale=conditioning.init_scale,
              rngs=rngs,
            )
            for position in range(count)
          ]
        )
      )
    self.stages = nnx.List(stages)
    self.merges = nnx.List(merges)

    final_width = config.dim * 2 ** (len(config.blocks_per_stage) - 1)
    self.setup_conditioning(
      conditioning, config.in_channels, rngs=rngs, feature_dim=final_width
    )
    self.norm = nnx.LayerNorm(final_width, rngs=rngs)
    self.dropout = nnx.Dropout(config.dropout, rngs=rngs) if config.dropout > 0 else None
    self.head = build_head(
      config.head,
      final_width,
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
    """Forward pass of the hierarchical Swin Transformer classifier.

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

    x = self.patch_norm(self.patch(x))
    for index, stage in enumerate(self.stages):
      merge = self.merges[index]
      if merge is not None:
        x = merge(x)
      for block in stage:
        x = block(x, code, train=train)

    features = self.condition_features(self.norm(jnp.mean(x, axis=(1, 2))), code)
    if self.dropout is not None:
      features = self.dropout(features, deterministic=not train)
    logits, mode_logits = self.head(features)
    return ModelOutput(
      logits=logits,
      mode_logits=mode_logits,
      cond_embedding=code,
      cn2_pred=self.predict_cn2(code, train=train),
    )
