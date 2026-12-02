"""MLP-Mixer.

The ablation that isolates attention.  A Mixer is a ViT with the attention replaced by a second
MLP, this one across tokens instead of channels: same patch embedding, same depth, same residual
structure, same training recipe, no attention anywhere.  So "the ViT beats the CNN" and "the ViT
beats the Mixer" are different claims, and only the second one is about attention.

There is a reason to expect it to do well here specifically.  The token-mixing MLP has a **fixed,
learned** mixing pattern -- the same for every input -- which is exactly right when the spatial
layout is fixed, and the layout here is fixed: every symbol is a beam centred in the same aperture,
imaged by the same sensor. Attention's ability to route differently per input buys less than it
does on natural images, where the object can be anywhere.

The cost is that the token count is baked into the weights, so a Mixer trained at one resolution
cannot be evaluated at another.  :meth:`MixerConfig.validate_for_input` refuses that rather than
letting it fail as a shape error deep in a training run.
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
from csc.models.layers.modulation import FiLM
from csc.models.protocol import ModelOutput
from csc.registry import MODELS

if TYPE_CHECKING:  # pragma: no cover
  from jaxtyping import Array, Bool, Float, Int

__all__ = ["Mixer", "MixerBlock", "MixerConfig"]

_MIXER_MECHANISMS = frozenset(
  {"none", "film", "oracle_cn2", "bn_adapt", "hypernet_lora", "channel_concat"}
)


class MixerBlock(nnx.Module):
  """Token mixing then channel mixing, each pre-normalised and residual."""

  def __init__(
    self,
    *,
    num_tokens: int,
    dim: int,
    token_hidden: int,
    channel_hidden: int,
    dropout: float,
    rngs: nnx.Rngs,
  ) -> None:
    self.token_norm = nnx.LayerNorm(dim, rngs=rngs)
    self.token_in = nnx.Linear(num_tokens, token_hidden, rngs=rngs)
    self.token_out = nnx.Linear(token_hidden, num_tokens, rngs=rngs)

    self.channel_norm = nnx.LayerNorm(dim, rngs=rngs)
    self.channel_in = nnx.Linear(dim, channel_hidden, rngs=rngs)
    self.channel_out = nnx.Linear(channel_hidden, dim, rngs=rngs)

    self.dropout = nnx.Dropout(dropout, rngs=rngs) if dropout > 0 else None

  def _drop(self, x: jax.Array, *, train: bool) -> jax.Array:
    return x if self.dropout is None else self.dropout(x, deterministic=not train)

  def __call__(self, x: jax.Array, modulate=None, *, train: bool) -> jax.Array:
    # Token mixing works on the transposed view, so the linear layers act across positions.
    h = self.token_norm(x).swapaxes(-1, -2)
    h = self.token_out(jax.nn.gelu(self.token_in(h))).swapaxes(-1, -2)
    x = x + self._drop(h, train=train)

    h = self.channel_norm(x)
    h = self.channel_out(jax.nn.gelu(self.channel_in(h)))
    if modulate is not None:
      h = modulate(h)
    return x + self._drop(h, train=train)


@MODELS.register("mixer")
@dataclasses.dataclass(frozen=True, kw_only=True)
class MixerConfig(ModelConfig):
  """Mixer-Small proportions for a single-channel 100px input."""

  resolution: int = 100
  patch_size: int = 10
  dim: int = 192
  depth: int = 8
  token_ratio: float = 0.5
  channel_ratio: float = 4.0
  in_channels: int = 1
  dropout: float = 0.0

  def __post_init__(self) -> None:
    super().__post_init__()
    if self.depth < 1:
      raise ValueError(f"depth must be >= 1, got {self.depth}")
    if self.resolution % self.patch_size:
      raise ValueError(f"patch_size={self.patch_size} does not divide resolution={self.resolution}")
    if self.token_ratio <= 0 or self.channel_ratio <= 0:
      raise ValueError("mixing ratios must be positive")

  @property
  def name(self) -> str:
    return "mixer"

  @property
  def supports(self) -> frozenset[str]:
    return _MIXER_MECHANISMS

  @property
  def num_tokens(self) -> int:
    return (self.resolution // self.patch_size) ** 2

  def validate_for_input(self, height: int, width: int) -> None:
    super().validate_for_input(height, width)
    if height != width:
      raise ValueError(f"{self.name} expects square input, got {height}x{width}")
    if height != self.resolution:
      raise ValueError(
        f"{self.name} mixes across a fixed token grid, so its weights encode the "
        f"{self.resolution}px resolution they were built for and a {height}px input cannot "
        "use them. Rebuild the config at this resolution, or use a backbone whose spatial "
        "operator is shared across positions."
      )

  def build(self, *, rngs: nnx.Rngs) -> Mixer:
    return Mixer(self, rngs=rngs)


class Mixer(ConditionedBackbone):
  """The backbone described by :class:`MixerConfig`."""

  def __init__(self, config: MixerConfig, *, rngs: nnx.Rngs) -> None:
    self.config = config
    self.num_classes = config.num_classes
    self.num_modes = config.num_modes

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

    self.blocks = nnx.List(
      [
        MixerBlock(
          num_tokens=config.num_tokens,
          dim=config.dim,
          token_hidden=max(1, int(config.dim * config.token_ratio)),
          channel_hidden=max(1, int(config.dim * config.channel_ratio)),
          dropout=config.dropout,
          rngs=rngs,
        )
        for _ in range(config.depth)
      ]
    )

    conditioning: ConditioningConfig = config.conditioning
    self.setup_conditioning(
      conditioning, config.in_channels, rngs=rngs, feature_dim=config.dim
    )

    if conditioning.mechanism in ("film", "oracle_cn2"):
      selected = set(conditioning.resolve_stages(config.depth))
      self.film = nnx.List(
        [
          FiLM(
            conditioning.embed_dim,
            config.dim,
            init_scale=conditioning.init_scale,
            rngs=rngs,
          )
          if index in selected
          else None
          for index in range(config.depth)
        ]
      )
    else:
      self.film = nnx.List([None] * config.depth)

    self.norm = nnx.LayerNorm(config.dim, rngs=rngs)
    self.dropout = nnx.Dropout(config.dropout, rngs=rngs) if config.dropout > 0 else None
    self.head = build_head(
      config.head,
      config.dim,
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
    """Forward pass of the MLP-Mixer classifier.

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

    tokens = self.patch(x)
    tokens = tokens.reshape(tokens.shape[0], -1, tokens.shape[-1])

    for index, block in enumerate(self.blocks):
      film = self.film[index]
      modulate = None
      if film is not None and code is not None:
        modulate = lambda h, f=film: f(h, code)  # noqa: E731
      tokens = block(tokens, modulate=modulate, train=train)

    features = self.condition_features(self.norm(jnp.mean(tokens, axis=1)), code)
    if self.dropout is not None:
      features = self.dropout(features, deterministic=not train)
    logits, mode_logits = self.head(features)
    return ModelOutput(
      logits=logits,
      mode_logits=mode_logits,
      cond_embedding=code,
      cn2_pred=self.predict_cn2(code, train=train),
    )
