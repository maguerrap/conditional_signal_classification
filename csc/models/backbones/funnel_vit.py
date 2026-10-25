"""Funnel transformer: progressively pool the token sequence across stages.

A plain ViT keeps every token at full resolution through every block, which is wasteful for a
speckle field whose structure is strongly multi-scale.  The funnel halves the token grid between
stages -- 10x10 to 5x5 to 3x3 at the default 100px resolution, so 100 tokens become 25 then 9 --
and spends the saved compute on depth instead of width.

The important detail, and the one that distinguishes this from naive downsampling: at the first
block of each new stage the **query stream is pooled but the keys and values are not**.  The
pooled queries therefore attend over the full-resolution sequence and pooling loses far less than
it would if keys and values were pooled too.  Subsequent blocks in the stage run at the reduced
length.

Register tokens are carried through unpooled: they are a fixed-size global scratchpad, and
averaging them into their neighbours would defeat the point.

``token_concat`` (see ``docs/TOKEN_CONCAT.md``) carries each of the K pilots as its own grid
alongside the signal grid.  The pilots are tokenized by the shared patch embedding (and so get the
signal's positional encoding), plus a zero-initialised modality vector and a mode-label embedding.
Every pilot grid is pooled with the same ``pool_grid`` as the signal, so pilot and signal tokens
stay spatially aligned through the funnel.  Self-attention runs jointly over
``[registers, signal, pilot_1, ..., pilot_K]``; masked pilot slots are excluded as keys, and since
a slot is masked as a whole its validity is unchanged by pooling.  Only the registers and the
signal grid are pooled for the head.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import nnx

from csc.configs.model import ConditioningConfig, ModelConfig
from csc.models.backbones.base import ConditionedBackbone
from csc.models.heads import build_head
from csc.models.layers.attention import FeedForward, TransformerBlock, key_padding_mask
from csc.models.layers.modulation import AdaLN
from csc.models.layers.patch import POSITIONAL_ENCODINGS, PatchEmbed
from csc.models.protocol import ModelOutput
from csc.registry import MODELS

if TYPE_CHECKING:  # pragma: no cover
  from jaxtyping import Array, Bool, Float, Int

__all__ = ["FunnelViT", "FunnelViTConfig"]

_FUNNEL_MECHANISMS = frozenset(
  {
    "none",
    "adaln",
    "adaln_zero",
    "oracle_cn2",
    "bn_adapt",
    "hypernet_lora",
    "channel_concat",
    "token_concat",
  }
)
_ADALN_MECHANISMS = {"adaln": "adaln", "adaln_zero": "adaln_zero", "oracle_cn2": "adaln_zero"}

#: Maximum stage-0 joint grid length (signal + pilots, registers excluded) for ``token_concat``.
#: Same budget as the ViT: 100 patch tokens with K_max = 4 (500 tokens) is allowed.
_TOKEN_CONCAT_BUDGET = 512


def pool_grid(
  tokens: jax.Array, grid: tuple[int, int], factor: int = 2
) -> tuple[jax.Array, tuple[int, int]]:
  """Mean-pool a token sequence laid out on a 2-D grid.

  Odd grid sizes are handled by padding with the edge value rather than by dropping a row, which
  would silently discard the outermost ring of the beam -- exactly where the high-``l`` modes put
  most of their energy.
  """
  b, n, d = tokens.shape
  height, width = grid
  if n != height * width:
    raise ValueError(f"{n} tokens do not fill a {height}x{width} grid")

  pad_h = (-height) % factor
  pad_w = (-width) % factor
  grid_tokens = tokens.reshape(b, height, width, d)
  if pad_h or pad_w:
    grid_tokens = jnp.pad(grid_tokens, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)), mode="edge")

  padded_h, padded_w = height + pad_h, width + pad_w
  pooled = grid_tokens.reshape(b, padded_h // factor, factor, padded_w // factor, factor, d)
  pooled = pooled.mean(axis=(2, 4))
  new_grid = (padded_h // factor, padded_w // factor)
  return pooled.reshape(b, new_grid[0] * new_grid[1], d), new_grid


class PooledQueryBlock(nnx.Module):
  """Attention whose queries are pooled but whose keys and values are not.

  This is the funnel's stage transition.  Writing it as its own block rather than a flag on
  ``TransformerBlock`` keeps the common path simple and makes the asymmetry explicit.
  """

  def __init__(
    self,
    dim: int,
    num_heads: int,
    *,
    mlp_ratio: float = 4.0,
    dropout: float = 0.0,
    mode: str = "none",
    cond_dim: int | None = None,
    init_scale: float = 0.0,
    rngs: nnx.Rngs,
  ) -> None:
    self.mode = mode
    self.attention = nnx.MultiHeadAttention(
      num_heads=num_heads, in_features=dim, dropout_rate=dropout, decode=False, rngs=rngs
    )
    self.mlp = FeedForward(dim, int(dim * mlp_ratio), dropout=dropout, rngs=rngs)
    if mode == "none":
      self.norm_q = nnx.LayerNorm(dim, rngs=rngs)
      self.norm_kv = nnx.LayerNorm(dim, rngs=rngs)
      self.norm_mlp = nnx.LayerNorm(dim, rngs=rngs)
      self.adaln_q = self.adaln_mlp = None
    else:
      self.norm_q = self.norm_mlp = None
      self.norm_kv = nnx.LayerNorm(dim, rngs=rngs)
      self.adaln_q = AdaLN(dim, cond_dim, init_scale=init_scale, rngs=rngs)  # type: ignore[arg-type]
      self.adaln_mlp = AdaLN(dim, cond_dim, init_scale=init_scale, rngs=rngs)  # type: ignore[arg-type]

  def __call__(
    self,
    queries: jax.Array,
    keys: jax.Array,
    *,
    cond: jax.Array | None = None,
    mask: jax.Array | None = None,
    train: bool = False,
  ) -> jax.Array:
    q = self.adaln_q(queries, cond) if self.adaln_q is not None else self.norm_q(queries)  # type: ignore[misc]
    kv = self.norm_kv(keys)
    # The residual is the pooled queries: that is what makes this a downsampling block rather
    # than a plain cross-attention.
    x = queries + self.attention(q, kv, kv, mask=mask, deterministic=not train)
    h = self.adaln_mlp(x, cond) if self.adaln_mlp is not None else self.norm_mlp(x)  # type: ignore[misc]
    return x + self.mlp(h, train=train)


@MODELS.register("funnel_vit")
@dataclasses.dataclass(frozen=True, kw_only=True)
class FunnelViTConfig(ModelConfig):
  """A three-stage funnel over the patch grid.

  ``blocks_per_stage=(2, 2, 2)`` at ``dim=192`` is roughly ViT-Tiny depth for well under its
  attention cost, because two of the three stages run on a quarter and a sixteenth of the tokens.
  """

  patch_size: int = 10
  dim: int = 192
  blocks_per_stage: tuple[int, ...] = (2, 2, 2)
  num_heads: int = 3
  mlp_ratio: float = 4.0
  dropout: float = 0.1
  in_channels: int = 1
  pool_factor: int = 2

  patch_mode: str = "cartesian"
  positional: str = "radial_angular"
  radial_bins: int | None = None
  angular_bins: int | None = None
  register_tokens: int = 4
  resolution: int = 100

  def __post_init__(self) -> None:
    super().__post_init__()
    if self.dim % self.num_heads:
      raise ValueError(f"dim {self.dim} is not divisible by num_heads {self.num_heads}")
    if self.dim % 4:
      raise ValueError(f"dim must be divisible by 4, got {self.dim}")
    if not self.blocks_per_stage or any(b < 1 for b in self.blocks_per_stage):
      raise ValueError(f"blocks_per_stage must be positive, got {self.blocks_per_stage}")
    if self.pool_factor < 2:
      raise ValueError("pool_factor must be >= 2")
    if self.positional not in POSITIONAL_ENCODINGS:
      raise ValueError(f"unknown positional encoding {self.positional!r}")

  @property
  def name(self) -> str:
    return "funnel_vit"

  @property
  def supports(self) -> frozenset[str]:
    return _FUNNEL_MECHANISMS

  @property
  def depth(self) -> int:
    return sum(self.blocks_per_stage)

  def grid_for(self, resolution: int) -> tuple[int, int]:
    if self.patch_mode == "logpolar":
      radial = self.radial_bins or resolution
      angular = self.angular_bins or resolution
      return radial // self.patch_size, angular // self.patch_size
    side = resolution // self.patch_size
    return side, side

  def validate_for_input(self, height: int, width: int) -> None:
    super().validate_for_input(height, width)
    if height != width:
      raise ValueError(f"{self.name} expects square inputs, got {height}x{width}")
    if self.patch_mode == "cartesian" and height % self.patch_size:
      raise ValueError(
        f"{self.name} patch_size {self.patch_size} does not divide a {height}px input"
      )
    grid = self.grid_for(height)
    # Walk the funnel and check the last stage still has something to attend over.
    for _ in range(len(self.blocks_per_stage) - 1):
      grid = (
        math.ceil(grid[0] / self.pool_factor),
        math.ceil(grid[1] / self.pool_factor),
      )
    if grid[0] * grid[1] < 2:
      raise ValueError(
        f"{self.name} funnels a {height}px input down to a {grid[0]}x{grid[1]} grid over "
        f"{len(self.blocks_per_stage)} stages, which leaves nothing to attend over. Use a "
        f"smaller patch_size, fewer stages, or a larger input."
      )
    if self.conditioning.mechanism == "token_concat":
      grid0 = self.grid_for(height)
      tokens = grid0[0] * grid0[1]
      total = tokens * (1 + self.conditioning.k_max)
      if total > _TOKEN_CONCAT_BUDGET:
        raise ValueError(
          f"token_concat with K_max={self.conditioning.k_max} over {tokens} patches "
          f"gives a joint sequence of {total} tokens at the first funnel stage, "
          f"{(1 + self.conditioning.k_max) ** 2}x the attention cost of the "
          f"unconditional model. The budget is {_TOKEN_CONCAT_BUDGET}. Use a larger "
          f"patch_size or a smaller k_max."
        )

  def build(self, *, rngs: nnx.Rngs) -> FunnelViT:
    return FunnelViT(self, rngs=rngs)


class FunnelViT(ConditionedBackbone):
  """The backbone described by :class:`FunnelViTConfig`."""

  def __init__(self, config: FunnelViTConfig, *, rngs: nnx.Rngs) -> None:
    self.config = config
    self.num_classes = config.num_classes
    self.num_modes = config.num_modes
    conditioning: ConditioningConfig = config.conditioning
    self.conditioning = conditioning
    self.mechanism = conditioning.mechanism
    self.pool_factor = config.pool_factor
    self.num_registers = config.register_tokens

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
    self.grid = self.patch_embed.grid

    # token_concat: pilots reuse the patch embedding (and its positional encoding).  A learned
    # modality vector, zero at init, marks pilot tokens, and a label embedding keyed by the
    # pilot's mode index (num_modes reserved for padding) tells the network which mode it is.
    self.char_num_modes = getattr(conditioning, "num_modes", config.num_modes)
    if self.mechanism == "token_concat":
      self.modality = nnx.Param(jnp.zeros((config.dim,)))
      if conditioning.pilot_char_type == "index":
        self.char_embed = nnx.Embed(self.char_num_modes + 1, config.dim, rngs=rngs)
      elif conditioning.pilot_char_type == "coeffs":
        self.char_embed = nnx.Linear(self.char_num_modes, config.dim, rngs=rngs)
      else:
        self.char_embed = None
    else:
      self.modality = None
      self.char_embed = None

    self.registers = (
      nnx.Param(
        nnx.initializers.normal(stddev=0.02)(rngs.params(), (config.register_tokens, config.dim))
      )
      if config.register_tokens
      else None
    )

    block_mode = _ADALN_MECHANISMS.get(self.mechanism, "none")
    selected = set(conditioning.resolve_stages(len(config.blocks_per_stage)))

    # Stage 0 runs at full length; every later stage opens with a pooled-query block.
    self.transitions = nnx.List(
      [
        PooledQueryBlock(
          config.dim,
          config.num_heads,
          mlp_ratio=config.mlp_ratio,
          dropout=config.dropout,
          mode=block_mode if (stage_idx + 1) in selected else "none",
          cond_dim=conditioning.embed_dim
          if (block_mode != "none" and (stage_idx + 1) in selected)
          else None,
          init_scale=conditioning.init_scale,
          rngs=rngs,
        )
        for stage_idx in range(len(config.blocks_per_stage) - 1)
      ]
    )
    self.stages = nnx.List(
      [
        nnx.List(
          [
            TransformerBlock(
              config.dim,
              config.num_heads,
              mlp_ratio=config.mlp_ratio,
              dropout=config.dropout,
              mode=block_mode if stage_idx in selected else "none",
              cond_dim=conditioning.embed_dim
              if (block_mode != "none" and stage_idx in selected)
              else None,
              init_scale=conditioning.init_scale,
              rngs=rngs,
            )
            for _ in range(count)
          ]
        )
        for stage_idx, count in enumerate(config.blocks_per_stage)
      ]
    )

    self.norm = nnx.LayerNorm(config.dim, rngs=rngs)
    self.head = build_head(
      config.head,
      config.dim,
      config.num_classes,
      num_modes=config.num_modes,
      bit_table=config.alphabet.build().bits(),
      rngs=rngs,
    )
    self.setup_conditioning(
      conditioning,
      config.in_channels,
      rngs=rngs,
      build_pooled_encoder=self.mechanism != "token_concat",
      feature_dim=config.dim,
    )

  def _pilot_grids(self, cond: jax.Array, cond_chars: jax.Array | None) -> jax.Array:
    """Tokenize ``(B, K, H, W, C)`` pilots into ``(B, K, N, D)`` grids with the shared embedding."""
    b, k = cond.shape[:2]
    flat = cond.reshape(b * k, *cond.shape[2:])
    tokens = self.patch_embed(flat)
    tokens = tokens.reshape(b, k, tokens.shape[1], tokens.shape[2])
    tokens = tokens + self.modality[...][None, None, None, :]  # type: ignore[index]
    if cond_chars is not None and self.char_embed is not None:
      if self.conditioning.pilot_char_type == "index":
        safe = jnp.where(cond_chars >= 0, cond_chars, self.char_num_modes)
        tokens = tokens + self.char_embed(safe)[:, :, None, :]
      elif self.conditioning.pilot_char_type == "coeffs":
        tokens = tokens + self.char_embed(cond_chars)[:, :, None, :]
    return tokens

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
    """Forward pass of the Funnel Vision Transformer classifier.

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
    x = self.adapt_input(x, cond, cond_mask)
    x = self.concat_references(x, cond, cond_mask)

    code = self.encode_cond(
      cond, cond_mask, cond_scalar, cond_pool, cond_index, cond_chars=cond_chars, train=train
    )

    grid_tokens = self.patch_embed(x)
    grid = self.grid
    batch = grid_tokens.shape[0]

    registers = None
    if self.registers is not None:
      registers = jnp.broadcast_to(
        self.registers[...][None],
        (batch, self.registers[...].shape[0], grid_tokens.shape[-1]),
      )

    if self.mechanism == "token_concat":
      if cond is None and cond_pool is not None and cond_index is not None:
        cond = cond_pool[cond_index]
      if cond is None:
        raise ValueError("'token_concat' conditioning requires reference images")
      return self._forward_token_concat(
        grid_tokens, registers, cond, cond_mask, cond_chars, code, train=train
      )

    def joined(g: jax.Array) -> jax.Array:
      return g if registers is None else jnp.concatenate([registers, g], axis=1)

    def split(t: jax.Array) -> tuple[jax.Array | None, jax.Array]:
      if registers is None:
        return None, t
      return t[:, : self.num_registers], t[:, self.num_registers :]

    for index, stage in enumerate(self.stages):
      if index > 0:
        # Pool the grid tokens, keep the registers, and let the pooled queries attend over
        # the *unpooled* sequence.
        pooled_grid, grid = pool_grid(grid_tokens, grid, self.pool_factor)
        queries = joined(pooled_grid)
        keys = joined(grid_tokens)
        tokens = self.transitions[index - 1](queries, keys, cond=code, train=train)
      else:
        tokens = joined(grid_tokens)

      for block in stage:
        tokens = block(tokens, cond=code, train=train)
      registers, grid_tokens = split(tokens)

    features = self.condition_features(self.norm(tokens).mean(axis=1), code)
    logits, mode_logits = self.head(features)

    cn2_pred = self.predict_cn2(code, train=train)

    return ModelOutput(
      logits=logits,
      mode_logits=mode_logits,
      cond_embedding=code,
      cn2_pred=cn2_pred,
    )

  def _forward_token_concat(
    self,
    signal: jax.Array,
    registers: jax.Array | None,
    cond: jax.Array,
    cond_mask: jax.Array | None,
    cond_chars: jax.Array | None,
    code: jax.Array | None,
    *,
    train: bool,
  ) -> ModelOutput:
    """The funnel with each pilot carried as its own grid next to the signal grid.

    Layout of the joint sequence at every stage: ``[registers (R), signal (n), pilot_1 (n), ...,
    pilot_K (n)]``.  Pilot grids are pooled exactly like the signal grid, so token ``i`` of every
    stream always covers the same patch of the beam.  A padded pilot slot is masked as a whole,
    so the per-token key validity of a pooled pilot grid is just the slot's validity repeated
    over the new grid -- pooling never mixes valid and padded tokens.
    """
    batch, _, dim = signal.shape
    pilots = self._pilot_grids(cond, cond_chars)  # (B, K, n, D)
    k = pilots.shape[1]
    num_registers = 0 if registers is None else registers.shape[1]
    grid = self.grid

    def joined(sig: jax.Array, pil: jax.Array, regs: jax.Array | None) -> jax.Array:
      parts = [sig, pil.reshape(batch, -1, dim)]
      if regs is not None:
        parts.insert(0, regs)
      return jnp.concatenate(parts, axis=1)

    def key_valid(n: int) -> jax.Array | None:
      if cond_mask is None:
        return None
      return jnp.concatenate(
        [
          jnp.ones((batch, num_registers + n), bool),
          jnp.repeat(cond_mask.astype(bool), n, axis=1),
        ],
        axis=1,
      )

    def split(t: jax.Array, n: int) -> tuple[jax.Array | None, jax.Array, jax.Array]:
      regs = t[:, :num_registers] if num_registers else None
      sig = t[:, num_registers : num_registers + n]
      pil = t[:, num_registers + n :].reshape(batch, k, n, dim)
      return regs, sig, pil

    tokens = signal
    for index, stage in enumerate(self.stages):
      n = signal.shape[1]
      if index > 0:
        keys = joined(signal, pilots, registers)
        kv_valid = key_valid(n)
        pooled_signal, new_grid = pool_grid(signal, grid, self.pool_factor)
        pooled_pilots, _ = pool_grid(pilots.reshape(batch * k, n, dim), grid, self.pool_factor)
        grid = new_grid
        n = pooled_signal.shape[1]
        pilots = pooled_pilots.reshape(batch, k, n, dim)
        queries = joined(pooled_signal, pilots, registers)
        mask = key_padding_mask(queries.shape[1], kv_valid)
        tokens = self.transitions[index - 1](queries, keys, cond=code, mask=mask, train=train)
      else:
        tokens = joined(signal, pilots, registers)

      self_mask = key_padding_mask(tokens.shape[1], key_valid(n))
      for block in stage:
        tokens = block(tokens, cond=code, self_mask=self_mask, train=train)
      registers, signal, pilots = split(tokens, n)

    # Pool what the plain model pools -- registers and signal grid -- and nothing from the
    # pilots, so the feature vector has the plain model's meaning and dimension.
    features = self.condition_features(
      self.norm(tokens[:, : num_registers + signal.shape[1]]).mean(axis=1), code
    )
    logits, mode_logits = self.head(features)
    return ModelOutput(
      logits=logits,
      mode_logits=mode_logits,
      cond_embedding=code,
      cn2_pred=self.predict_cn2(code, train=train),
    )
