"""Vision transformer hosting AdaLN-Zero, channel concatenation, and token concatenation.

``adaln`` / ``adaln_zero``
    A pooled code sets the normalisation scale and shift in every block.

``channel_concat``
    Pilot intensities stacked with the signal as extra input channels to the patch stem.

``token_concat``
    Reference tokens appended to the image sequence with a learned modality embedding and mode
    embedding, so joint self-attention sees both.

``token_concat_mid``
    As ``token_concat``, but the reference tokens join the sequence only at block ``depth // 2``.

The default positional encoding is ``radial_angular`` rather than a learned lookup: the natural
coordinates of a Laguerre-Gaussian beam are radius and azimuth, and encoding those costs no
parameters.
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
from csc.models.layers.attention import TransformerBlock, key_padding_mask
from csc.models.layers.patch import POSITIONAL_ENCODINGS, PatchEmbed
from csc.models.protocol import ModelOutput
from csc.registry import MODELS

if TYPE_CHECKING:  # pragma: no cover
  from jaxtyping import Array, Bool, Float, Int

__all__ = ["ViT", "ViTConfig"]

_VIT_MECHANISMS = frozenset(
  {
    "none",
    "adaln",
    "adaln_zero",
    "token_concat",
    "token_concat_mid",
    "channel_concat",
  }
)

#: Mechanisms that need reference *tokens* rather than a pooled code.
_TOKEN_MECHANISMS = frozenset({"token_concat", "token_concat_mid"})

#: Mechanisms that drive AdaLN from a pooled code.
_ADALN_MECHANISMS = {"adaln": "adaln", "adaln_zero": "adaln_zero"}

#: Maximum joint sequence length for ``token_concat``.  At the default 100 patch tokens this
#: permits K_max = 4 -- the headline conditioning setting -- and refuses the configurations whose
#: attention matrices would run to gigabytes at a realistic batch size.
_TOKEN_CONCAT_BUDGET = 512


@MODELS.register("vit")
@dataclasses.dataclass(frozen=True, kw_only=True)
class ViTConfig(ModelConfig):
  """ViT-Tiny scale by default: patch 10, dim 192, depth 6, 3 heads.

  At 100x100 that is 100 patch tokens, which is a sensible sequence length for a dataset of a few
  thousand realizations.  Register tokens are on by default; they are nearly free and reliably
  help small ViTs by giving attention somewhere to park global information instead of hijacking a
  patch token for it.
  """

  patch_size: int = 10
  dim: int = 192
  depth: int = 6
  num_heads: int = 3
  mlp_ratio: float = 4.0
  dropout: float = 0.1
  in_channels: int = 1

  patch_mode: str = "cartesian"
  positional: str = "radial_angular"
  radial_bins: int | None = None
  angular_bins: int | None = None
  register_tokens: int = 4

  #: Resolution the model is built for.  Patchification needs it at construction time, unlike a
  #: convnet, so it is a model hyperparameter rather than purely a data one.
  resolution: int = 100

  def __post_init__(self) -> None:
    super().__post_init__()
    if self.dim % self.num_heads:
      raise ValueError(f"dim {self.dim} is not divisible by num_heads {self.num_heads}")
    if self.dim % 4:
      raise ValueError(f"dim must be divisible by 4 for the positional encodings, got {self.dim}")
    if self.depth < 1:
      raise ValueError("depth must be >= 1")
    if self.register_tokens < 0:
      raise ValueError("register_tokens must be >= 0")
    if self.positional not in POSITIONAL_ENCODINGS:
      raise ValueError(
        f"unknown positional encoding {self.positional!r}; expected one of "
        f"{', '.join(POSITIONAL_ENCODINGS)}"
      )

  @property
  def name(self) -> str:
    return "vit"

  @property
  def supports(self) -> frozenset[str]:
    return _VIT_MECHANISMS

  def num_patches(self, resolution: int) -> int:
    if self.patch_mode == "logpolar":
      radial = self.radial_bins or resolution
      angular = self.angular_bins or resolution
      return (radial // self.patch_size) * (angular // self.patch_size)
    return (resolution // self.patch_size) ** 2

  def validate_for_input(self, height: int, width: int) -> None:
    super().validate_for_input(height, width)
    if height != width:
      raise ValueError(f"{self.name} expects square inputs, got {height}x{width}")
    if self.patch_mode == "cartesian" and height % self.patch_size:
      raise ValueError(
        f"{self.name} patch_size {self.patch_size} does not divide a {height}px input; a "
        f"partial patch would be silently dropped. Pick a divisor of {height}."
      )
    tokens = self.num_patches(height)
    if tokens < 4:
      raise ValueError(
        f"{self.name} would produce only {tokens} tokens at {height}px with patch_size "
        f"{self.patch_size}; there is nothing for attention to do. Use a smaller patch."
      )
    if tokens > 1024:
      raise ValueError(
        f"{self.name} would produce {tokens} tokens at {height}px with patch_size "
        f"{self.patch_size}, and attention is quadratic in that. Increase patch_size to "
        f"{max(1, height // 32)} or more, or use the hybrid conv-stem variant."
      )
    if self.conditioning.mechanism in ("token_concat", "token_concat_mid"):
      total = tokens * (1 + self.conditioning.k_max)
      if total > _TOKEN_CONCAT_BUDGET:
        # Attention is quadratic, so the joint sequence costs (1+K)^2 times the
        # unconditional model.  At K=8 over 100 patches that is 81x, and the attention
        # matrix alone runs to gigabytes at a realistic batch size.
        raise ValueError(
          f"token_concat with K_max={self.conditioning.k_max} over {tokens} patches "
          f"gives a joint sequence of {total} tokens, "
          f"{(1 + self.conditioning.k_max) ** 2}x the attention cost of the "
          f"unconditional model. The budget is {_TOKEN_CONCAT_BUDGET}. Use "
          f"a larger patch_size or a smaller k_max."
        )

  def build(self, *, rngs: nnx.Rngs) -> ViT:
    return ViT(self, rngs=rngs)


class ViT(ConditionedBackbone):
  """The backbone described by :class:`ViTConfig`."""

  def __init__(self, config: ViTConfig, *, rngs: nnx.Rngs) -> None:
    self.config = config
    self.num_classes = config.num_classes
    self.num_modes = config.num_modes
    conditioning: ConditioningConfig = config.conditioning
    self.conditioning = conditioning
    self.char_num_modes = getattr(conditioning, "num_modes", config.num_modes)
    self.mechanism = conditioning.mechanism

    stem_channels = config.in_channels
    if conditioning.mechanism == "channel_concat":
      stem_channels += conditioning.k_max * config.in_channels

    self.patch_embed = PatchEmbed(
      resolution=config.resolution,
      patch_size=config.patch_size,
      in_channels=stem_channels,
      dim=config.dim,
      mode=config.patch_mode,
      positional=config.positional,
      radial_bins=config.radial_bins,
      angular_bins=config.angular_bins,
      rngs=rngs,
    )
    self.num_patches = self.patch_embed.num_patches

    self.registers = (
      nnx.Param(
        nnx.initializers.normal(stddev=0.02)(rngs.params(), (config.register_tokens, config.dim))
      )
      if config.register_tokens
      else None
    )

    # Reference tokens reuse the image patch embedding: the references are the same kind of
    # measurement as the symbol, so a separate projection would be duplicated capacity.  A
    # learned modality embedding keeps them distinguishable in the joint sequence.
    self.modality = (
      nnx.Param(jnp.zeros((config.dim,))) if self.mechanism in _TOKEN_MECHANISMS else None
    )

    block_mode = _ADALN_MECHANISMS.get(self.mechanism, "none")
    selected = set(conditioning.resolve_stages(config.depth))
    self.blocks = nnx.List(
      [
        TransformerBlock(
          config.dim,
          config.num_heads,
          mlp_ratio=config.mlp_ratio,
          dropout=config.dropout,
          mode=block_mode if index in selected else "none",
          cond_dim=conditioning.embed_dim if (block_mode != "none" and index in selected) else None,
          init_scale=conditioning.init_scale,
          rngs=rngs,
        )
        for index in range(config.depth)
      ]
    )

    if self.mechanism in _TOKEN_MECHANISMS:
      if conditioning.pilot_char_type == "index":
        self.char_embed = nnx.Embed(self.char_num_modes + 1, config.dim, rngs=rngs)
      elif conditioning.pilot_char_type == "coeffs":
        self.char_embed = nnx.Linear(self.char_num_modes, config.dim, rngs=rngs)
      else:
        self.char_embed = None
    else:
      self.char_embed = None

    self.norm = nnx.LayerNorm(config.dim, rngs=rngs)
    self.head = build_head(
      config.head,
      config.dim,
      config.num_classes,
      num_modes=config.num_modes,
      bit_table=config.alphabet.build().bits(),
      rngs=rngs,
    )

    # Only the pooled-code mechanisms need a set encoder; the token mechanisms consume the
    # reference tokens directly.
    self.setup_conditioning(
      conditioning,
      config.in_channels,
      rngs=rngs,
      build_pooled_encoder=self.mechanism not in _TOKEN_MECHANISMS,
      feature_dim=config.dim,
    )

  # -- conditioning ------------------------------------------------------

  def _reference_tokens(
    self,
    cond: jax.Array,
    cond_mask: jax.Array | None,
    cond_chars: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array | None]:
    """Patchify ``(B, K, H, W, C)`` references into ``(B, K*N, D)`` plus a validity vector."""
    b, k = cond.shape[:2]
    flat = cond.reshape(b * k, *cond.shape[2:])
    tokens = self.patch_embed(flat).reshape(b, k, self.num_patches, -1)
    tokens = tokens + self.modality[...][None, None, None, :]  # type: ignore[union-attr]

    if cond_chars is not None and self.char_embed is not None:
      if self.conditioning.pilot_char_type == "index":
        safe_indices = jnp.where(cond_chars >= 0, cond_chars, self.char_num_modes)
        char_tokens = self.char_embed(safe_indices)  # (B, K, D)
      elif self.conditioning.pilot_char_type == "coeffs":
        char_tokens = self.char_embed(cond_chars)  # (B, K, D)
      else:
        char_tokens = None

      if char_tokens is not None:
        tokens = tokens + char_tokens[:, :, None, :]

    tokens = tokens.reshape(b, k * self.num_patches, -1)

    valid = None
    if cond_mask is not None:
      # Every token of a padded reference is itself padding.
      valid = jnp.repeat(cond_mask, self.num_patches, axis=1)
    return tokens, valid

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
    """Forward pass of the Vision Transformer (ViT) classifier.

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
    if self.mechanism in _TOKEN_MECHANISMS:
      if cond is None and cond_pool is not None and cond_index is not None:
        cond = cond_pool[cond_index]
      if cond is None:
        raise ValueError(f"{self.mechanism!r} conditioning requires reference images")
    x = self.concat_references(x, cond, cond_mask)

    code = self.encode_cond(
      cond, cond_mask, cond_scalar, cond_pool, cond_index, cond_chars=cond_chars, train=train
    )

    tokens = self.patch_embed(x)
    batch = tokens.shape[0]
    num_image_tokens = tokens.shape[1]

    if self.registers is not None:
      registers = jnp.broadcast_to(
        self.registers[...][None], (batch, self.registers[...].shape[0], tokens.shape[-1])
      )
      tokens = jnp.concatenate([registers, tokens], axis=1)
      num_image_tokens += self.registers[...].shape[0]

    self_valid = None
    mid_reference = mid_self_valid = None
    if self.mechanism in ("token_concat", "token_concat_mid"):
      reference, reference_valid = self._reference_tokens(
        cond, cond_mask, cond_chars=cond_chars
      )  # type: ignore[arg-type]
      joint_valid = None
      if reference_valid is not None:
        joint_valid = jnp.concatenate(
          [jnp.ones((batch, num_image_tokens), bool), reference_valid], axis=1
        )
      if self.mechanism == "token_concat":
        tokens = jnp.concatenate([tokens, reference], axis=1)
        self_valid = joint_valid
      else:
        # Appended at block depth // 2; until then the symbol attends only to itself.
        mid_reference, mid_self_valid = reference, joint_valid

    self_mask = key_padding_mask(tokens.shape[1], self_valid)

    mid_index = len(self.blocks) // 2
    for index, block in enumerate(self.blocks):
      if mid_reference is not None and index == mid_index:
        tokens = jnp.concatenate([tokens, mid_reference], axis=1)
        self_mask = key_padding_mask(tokens.shape[1], mid_self_valid)
      tokens = block(
        tokens,
        cond=code,
        self_mask=self_mask,
        train=train,
      )

    # Pool over the image and register tokens only -- reference tokens carry channel
    # information, not symbol identity, and averaging them in would dilute the classification
    # signal with a quantity that is constant across classes.
    features = self.norm(tokens[:, :num_image_tokens]).mean(axis=1)
    logits, mode_logits = self.head(features)

    cn2_pred = self.predict_cn2(code, train=train)

    return ModelOutput(
      logits=logits,
      mode_logits=mode_logits,
      cond_embedding=code,
      cn2_pred=cn2_pred,
    )
