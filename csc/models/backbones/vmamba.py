"""Vision Mamba (VMamba / S6) backbone with 2D Cross-Scan selective state-space modeling.

Physical & Computational Rationale:
Coherent free-space optical (FSO) receivers require ultra-fast symbol classification at multi-gigabit
or terabit rates. Standard vision transformers impose quadratic O(N^2) complexity in sequence length
due to all-to-all attention maps, creating severe decoding latency.

VMamba (Liu et al., 2024; Zhu et al., 2024) models 2D spatial correlations with linear O(N) complexity
using input-dependent selective state-space models (S6) across 4 complementary spatial scan directions:
1. Horizontal forward (raster scan)
2. Horizontal backward (reversed raster scan)
3. Vertical forward (column-first scan)
4. Vertical backward (reversed column scan)

This implementation uses pure JAX functional primitives with `jax.lax.associative_scan` for parallel
prefix scans, providing static shapes, full XLA GPU acceleration, and zero custom CUDA dependencies.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Callable

import jax
import jax.numpy as jnp
from flax import nnx

from csc.configs.model import ConditioningConfig, ModelConfig
from csc.models.backbones.base import ConditionedBackbone
from csc.models.heads import build_head
from csc.models.layers.conv import global_average_pool
from csc.models.layers.mlp import MLP
from csc.models.layers.modulation import AdaLN, FiLM
from csc.models.protocol import ModelOutput
from csc.registry import MODELS

if TYPE_CHECKING:  # pragma: no cover
  from jaxtyping import Array, Bool, Float, Int

__all__ = ["VMamba", "VMambaConfig", "SelectiveScan2d", "VMambaBlock"]

_VMAMBA_MECHANISMS = frozenset(
  {"none", "adaln_zero", "film", "oracle_cn2", "bn_adapt", "hypernet_lora", "channel_concat"}
)


def _parallel_associative_scan(bar_A: jax.Array, u: jax.Array) -> jax.Array:
  """Parallel prefix scan for selective state space models: h_t = bar_A_t * h_{t-1} + u_t.

  Args:
    bar_A: Transition decay factor of shape (B, L, D, d_state) in (0, 1).
    u: Input injection term of shape (B, L, D, d_state).

  Returns:
    Hidden state sequence of shape (B, L, D, d_state).
  """
  def binary_op(elem1, elem2):
    a1, b1 = elem1
    a2, b2 = elem2
    return (a2 * a1, a2 * b1 + b2)

  _, states = jax.lax.associative_scan(binary_op, (bar_A, u), axis=1)
  return states


class S6SelectiveScan(nnx.Module):
  """Single-direction S6 Selective State Space Model."""

  def __init__(
    self,
    dim: int,
    d_state: int = 16,
    *,
    rngs: nnx.Rngs,
  ) -> None:
    self.dim = dim
    self.d_state = d_state

    # Learnable diagonal state transition A: initialized as negative exp
    a_init = jnp.repeat(
      jnp.arange(1, d_state + 1, dtype=jnp.float32)[None, :], dim, axis=0
    )
    self.log_a = nnx.Param(jnp.log(a_init))

    # Skip connection D
    self.d_skip = nnx.Param(jnp.ones((dim,), dtype=jnp.float32))

    # Input-dependent projections for Delta, B, C
    self.x_proj = nnx.Linear(dim, dim + 2 * d_state, rngs=rngs)
    self.delta_bias = nnx.Param(jnp.zeros((dim,), dtype=jnp.float32))

  def __call__(self, x: jax.Array) -> jax.Array:
    """Forward pass over sequence of shape (B, L, D)."""
    batch, seq_len, dim = x.shape
    proj = self.x_proj(x)  # (B, L, dim + 2 * d_state)

    delta_raw = proj[:, :, :dim]
    b_proj = proj[:, :, dim : dim + self.d_state]  # (B, L, d_state)
    c_proj = proj[:, :, dim + self.d_state :]      # (B, L, d_state)

    # Discretization step size Delta via softplus
    delta = jax.nn.softplus(delta_raw + self.delta_bias[...])  # (B, L, dim)

    # Continuous A is -exp(log_a) <= 0
    a = -jnp.exp(self.log_a[...])  # (dim, d_state)

    # Discretized bar_A = exp(Delta * A)
    bar_A = jnp.exp(delta[:, :, :, None] * a[None, None, :, :])  # (B, L, dim, d_state)

    # Discretized bar_B = Delta * B
    bar_B = delta[:, :, :, None] * b_proj[:, :, None, :]         # (B, L, dim, d_state)

    # Input driving term u = bar_B * x
    u = bar_B * x[:, :, :, None]                                 # (B, L, dim, d_state)

    # Associative scan along sequence dimension (axis 1)
    states = _parallel_associative_scan(bar_A, u)                # (B, L, dim, d_state)

    # Output y = states * C + D * x
    y = jnp.sum(states * c_proj[:, :, None, :], axis=-1)         # (B, L, dim)
    y = y + self.d_skip[...][None, None, :] * x
    return y


class SelectiveScan2d(nnx.Module):
  """2D Cross-Scan Module (CSM) scanning across 4 spatial directions."""

  def __init__(self, dim: int, d_state: int = 16, *, rngs: nnx.Rngs) -> None:
    self.dim = dim
    self.s6_fwd_h = S6SelectiveScan(dim, d_state=d_state, rngs=rngs)
    self.s6_bwd_h = S6SelectiveScan(dim, d_state=d_state, rngs=rngs)
    self.s6_fwd_v = S6SelectiveScan(dim, d_state=d_state, rngs=rngs)
    self.s6_bwd_v = S6SelectiveScan(dim, d_state=d_state, rngs=rngs)
    self.out_proj = nnx.Linear(dim, dim, rngs=rngs)

  def __call__(self, x: jax.Array) -> jax.Array:
    """Forward pass over 2D feature map of shape (B, H, W, D)."""
    batch, h, w, d = x.shape
    seq_len = h * w

    # 1. Horizontal forward
    x_h_fwd = x.reshape(batch, seq_len, d)
    y1 = self.s6_fwd_h(x_h_fwd)

    # 2. Horizontal backward
    x_h_bwd = jnp.flip(x_h_fwd, axis=1)
    y2 = jnp.flip(self.s6_bwd_h(x_h_bwd), axis=1)

    # 3. Vertical forward (column scan)
    x_v_fwd = x.transpose(0, 2, 1, 3).reshape(batch, seq_len, d)
    y3 = self.s6_fwd_v(x_v_fwd).reshape(batch, w, h, d).transpose(0, 2, 1, 3).reshape(batch, seq_len, d)

    # 4. Vertical backward
    x_v_bwd = jnp.flip(x_v_fwd, axis=1)
    y4 = (
      jnp.flip(self.s6_bwd_v(x_v_bwd), axis=1)
      .reshape(batch, w, h, d)
      .transpose(0, 2, 1, 3)
      .reshape(batch, seq_len, d)
    )

    # Merge trajectories
    merged = (y1 + y2 + y3 + y4) * 0.25
    out = self.out_proj(merged).reshape(batch, h, w, d)
    return out


class VMambaBlock(nnx.Module):
  """VMamba Block with LayerNorm, 2D Cross-Scan S6, MLP and AdaLN/FiLM modulation."""

  def __init__(
    self,
    dim: int,
    d_state: int = 16,
    mlp_ratio: float = 2.0,
    *,
    rngs: nnx.Rngs,
  ) -> None:
    self.norm1 = nnx.LayerNorm(dim, rngs=rngs)
    self.csm = SelectiveScan2d(dim, d_state=d_state, rngs=rngs)
    self.norm2 = nnx.LayerNorm(dim, rngs=rngs)

    hidden_dim = int(dim * mlp_ratio)
    self.mlp_fc1 = nnx.Linear(dim, hidden_dim, rngs=rngs)
    self.mlp_fc2 = nnx.Linear(hidden_dim, dim, rngs=rngs)

  def __call__(
    self,
    x: jax.Array,
    modulate: Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]] | None = None,
  ) -> jax.Array:
    """Forward pass with optional AdaLN-Zero (scale, shift, gate)."""
    if modulate is not None:
      scale, shift, gate = modulate(x)
      h = (1.0 + scale) * self.norm1(x) + shift
      s6_out = self.csm(h)
      x = x + gate * s6_out

      # MLP branch
      m = nnx.gelu(self.mlp_fc1(self.norm2(x)))
      x = x + self.mlp_fc2(m)
    else:
      h = self.norm1(x)
      s6_out = self.csm(h)
      x = x + s6_out

      m = nnx.gelu(self.mlp_fc1(self.norm2(x)))
      x = x + self.mlp_fc2(m)

    return x


@MODELS.register("vmamba")
@dataclasses.dataclass(frozen=True, kw_only=True)
class VMambaConfig(ModelConfig):
  """Configuration for Vision Mamba backbone."""

  resolution: int = 50
  patch_size: int = 5
  dim: int = 64
  d_state: int = 16
  depth: int = 4
  mlp_ratio: float = 2.0
  mlp_hidden: tuple[int, ...] = (128, 64)
  in_channels: int = 1
  dropout: float = 0.5

  def __post_init__(self) -> None:
    super().__post_init__()
    if self.resolution % self.patch_size != 0:
      raise ValueError(
        f"resolution {self.resolution} must be divisible by patch_size {self.patch_size}"
      )
    if self.dim < 1 or self.depth < 1:
      raise ValueError("dim and depth must be >= 1")

  @property
  def name(self) -> str:
    return "vmamba"

  @property
  def supports(self) -> frozenset[str]:
    return _VMAMBA_MECHANISMS

  @property
  def downsample_factor(self) -> int:
    return self.patch_size

  def validate_for_input(self, height: int, width: int) -> None:
    super().validate_for_input(height, width)
    if height % self.patch_size != 0 or width % self.patch_size != 0:
      raise ValueError(
        f"Input shape ({height}x{width}) must be divisible by patch_size {self.patch_size}"
      )

  def build(self, *, rngs: nnx.Rngs) -> VMamba:
    return VMamba(self, rngs=rngs)


class VMamba(ConditionedBackbone):
  """Vision Mamba backbone using 2D Cross-Scan selective state space model."""

  def __init__(self, config: VMambaConfig, *, rngs: nnx.Rngs) -> None:
    self.config = config
    self.num_classes = config.num_classes
    self.num_modes = config.num_modes

    stem_channels = config.in_channels
    if config.conditioning.mechanism == "channel_concat":
      stem_channels += config.conditioning.k_max * config.in_channels

    # Patch partition and linear embedding
    self.patch_embed = nnx.Conv(
      stem_channels,
      config.dim,
      kernel_size=(config.patch_size, config.patch_size),
      strides=(config.patch_size, config.patch_size),
      rngs=rngs,
    )

    # Cascaded VMamba blocks
    self.blocks = nnx.List(
      [
        VMambaBlock(
          config.dim,
          d_state=config.d_state,
          mlp_ratio=config.mlp_ratio,
          rngs=rngs,
        )
        for _ in range(config.depth)
      ]
    )

    conditioning: ConditioningConfig = config.conditioning
    self.setup_conditioning(
      conditioning, config.in_channels, rngs=rngs, feature_dim=config.dim
    )

    # Modulation generators
    if conditioning.mechanism == "adaln_zero":
      selected = set(conditioning.resolve_stages(config.depth))
      self.modulators = nnx.List(
        [
          nnx.Linear(
            conditioning.embed_dim,
            3 * config.dim,
            kernel_init=nnx.initializers.zeros_init()
            if conditioning.init_scale == 0.0
            else nnx.initializers.normal(stddev=conditioning.init_scale),
            bias_init=nnx.initializers.zeros_init(),
            rngs=rngs,
          )
          if index in selected
          else None
          for index in range(config.depth)
        ]
      )
    elif conditioning.mechanism in ("film", "oracle_cn2"):
      selected = set(conditioning.resolve_stages(config.depth))
      self.modulators = nnx.List(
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
      self.modulators = nnx.List([None] * config.depth)

    trunk_out = config.mlp_hidden[-1] if config.mlp_hidden else config.dim
    self.head_trunk = MLP(
      config.dim,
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
    cond, cond_mask, cond_scalar, cond_pool, cond_index, cond_chars = self.unpack_conditioning(
      cond, cond_mask, cond_scalar, cond_pool, cond_index, cond_chars
    )
    code = self.encode_cond(
      cond, cond_mask, cond_scalar, cond_pool, cond_index, cond_chars=cond_chars, train=train
    )
    x = self.adapt_input(x, cond, cond_mask)
    x = self.concat_references(x, cond, cond_mask)

    # Patch embedding
    h = self.patch_embed(x)  # (B, H/P, W/P, dim)

    for index, block in enumerate(self.blocks):
      mod = self.modulators[index]
      modulate_fn = None
      if mod is not None and code is not None:
        if self.config.conditioning.mechanism == "adaln_zero":
          def make_mod(m_layer=mod):
            def _fn(feat):
              params = m_layer(code)
              scale, shift, gate = jnp.split(params, 3, axis=-1)
              return scale[:, None, None, :], shift[:, None, None, :], gate[:, None, None, :]
            return _fn
          modulate_fn = make_mod()
        else:
          def make_film(m_film=mod):
            def _fn(feat):
              gamma, beta = jnp.split(m_film.generator(code), 2, axis=-1)
              gate = jnp.ones_like(gamma)
              return gamma[:, None, None, :], beta[:, None, None, :], gate[:, None, None, :]
            return _fn
          modulate_fn = make_film()

      h = block(h, modulate=modulate_fn)

    pooled = self.condition_features(global_average_pool(h), code)
    features = self.head_trunk(pooled, train=train)
    logits, mode_logits = self.head(features)

    return ModelOutput(
      logits=logits,
      mode_logits=mode_logits,
      cond_embedding=code,
      cn2_pred=self.predict_cn2(code, train=train),
    )
