"""Fourier Neural Operator (FNO-2D) for continuous wave operator learning.

Physical Rationale:
Free-space optical wave propagation in turbulent media obeys the paraxial Helmholtz equation:
    i * d u / d z = -(1 / 2 k0) * nabla_perp^2 u - k0 * delta_n(x, y, z) * u
In classical optics, this is integrated via the Split-Step Fourier Method (SSFM) by alternating
between diffractive linear propagation in Fourier space and refractive phase-screen modulation
in coordinate space.

Standard convolutional networks have localized receptive fields and require deep cascades to
approximate non-local diffraction. An FNO parameterizes integral kernels directly in Fourier
space with truncated spectral modes (Li et al., 2021), achieving global receptive fields in every
layer and natural resolution invariance.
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
from csc.models.layers.modulation import FiLM
from csc.models.protocol import ModelOutput
from csc.registry import MODELS

if TYPE_CHECKING:  # pragma: no cover
  from jaxtyping import Array, Bool, Float, Int

__all__ = ["FNO2D", "FNO2DConfig", "SpectralConv2d", "FNOBlock2d"]

_FNO_MECHANISMS = frozenset(
  {"none", "film", "oracle_cn2", "bn_adapt", "hypernet_lora", "channel_concat"}
)


class SpectralConv2d(nnx.Module):
  """2D Fourier spectral convolution layer with truncated frequency modes.

  Computes:
      x_out = irfft2(R_theta * rfft2(x))
  where R_theta is a learnable complex tensor on the low-frequency modes.
  """

  def __init__(
    self,
    in_channels: int,
    out_channels: int,
    modes_x: int,
    modes_y: int,
    *,
    rngs: nnx.Rngs,
  ) -> None:
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.modes_x = modes_x
    self.modes_y = modes_y

    scale = 1.0 / (in_channels * out_channels) ** 0.5
    k1, k2, k3, k4 = jax.random.split(rngs.params(), 4)

    # Corner 1: (0 : modes_x, 0 : modes_y)
    self.w1_real = nnx.Param(
      jax.random.normal(k1, (in_channels, out_channels, modes_x, modes_y)) * scale
    )
    self.w1_imag = nnx.Param(
      jax.random.normal(k2, (in_channels, out_channels, modes_x, modes_y)) * scale
    )

    # Corner 2: (-modes_x : end, 0 : modes_y)
    self.w2_real = nnx.Param(
      jax.random.normal(k3, (in_channels, out_channels, modes_x, modes_y)) * scale
    )
    self.w2_imag = nnx.Param(
      jax.random.normal(k4, (in_channels, out_channels, modes_x, modes_y)) * scale
    )

  def __call__(self, x: jax.Array) -> jax.Array:
    """Forward pass over spatial tensor (B, H, W, C_in)."""
    batch, height, width, _ = x.shape
    # rfft2 on spatial axes (1, 2)
    x_ft = jnp.fft.rfft2(x, axes=(1, 2))  # (B, H, W // 2 + 1, C_in)

    m_x = min(self.modes_x, height // 2)
    m_y = min(self.modes_y, width // 2 + 1)

    w1 = self.w1_real[:, :, :m_x, :m_y] + 1j * self.w1_imag[:, :, :m_x, :m_y]
    w2 = self.w2_real[:, :, :m_x, :m_y] + 1j * self.w2_imag[:, :, :m_x, :m_y]

    out_ft = jnp.zeros((batch, height, width // 2 + 1, self.out_channels), dtype=jnp.complex64)

    # Corner 1 (top-left positive x frequencies)
    out_1 = jnp.einsum("b x y c, c d x y -> b x y d", x_ft[:, :m_x, :m_y, :], w1)
    out_ft = out_ft.at[:, :m_x, :m_y, :].set(out_1)

    # Corner 2 (bottom-left negative x frequencies)
    out_2 = jnp.einsum("b x y c, c d x y -> b x y d", x_ft[:, -m_x:, :m_y, :], w2)
    out_ft = out_ft.at[:, -m_x:, :m_y, :].set(out_2)

    # Return real space via inverse 2D real FFT
    return jnp.fft.irfft2(out_ft, s=(height, width), axes=(1, 2))


class FNOBlock2d(nnx.Module):
  """A single Fourier Neural Operator block with spectral conv, bypass, norm and activation."""

  def __init__(
    self,
    in_channels: int,
    out_channels: int,
    modes_x: int,
    modes_y: int,
    *,
    norm_groups: int = 4,
    rngs: nnx.Rngs,
  ) -> None:
    self.spectral_conv = SpectralConv2d(
      in_channels, out_channels, modes_x, modes_y, rngs=rngs
    )
    self.bypass_conv = nnx.Conv(
      in_channels, out_channels, kernel_size=(1, 1), rngs=rngs
    )
    self.norm = nnx.GroupNorm(
      num_groups=norm_groups, num_features=out_channels, rngs=rngs
    )

  def __call__(
    self, x: jax.Array, modulate: Callable[[jax.Array], jax.Array] | None = None
  ) -> jax.Array:
    h = self.spectral_conv(x) + self.bypass_conv(x)
    h = self.norm(h)
    if modulate is not None:
      h = modulate(h)
    return nnx.gelu(h)


@MODELS.register("fno")
@dataclasses.dataclass(frozen=True, kw_only=True)
class FNO2DConfig(ModelConfig):
  """Configuration for 2D Fourier Neural Operator backbone."""

  modes_x: int = 12
  modes_y: int = 12
  width: int = 64
  depth: int = 4
  norm_groups: int = 4
  mlp_hidden: tuple[int, ...] = (128, 64)
  in_channels: int = 1
  dropout: float = 0.5

  def __post_init__(self) -> None:
    super().__post_init__()
    if self.modes_x < 1 or self.modes_y < 1:
      raise ValueError("modes_x and modes_y must be >= 1")
    if self.width < 1 or self.depth < 1:
      raise ValueError("width and depth must be >= 1")

  @property
  def name(self) -> str:
    return "fno"

  @property
  def supports(self) -> frozenset[str]:
    return _FNO_MECHANISMS

  @property
  def downsample_factor(self) -> int:
    # FNO maintains spatial resolution; feature pooling occurs at head trunk
    return 1

  def validate_for_input(self, height: int, width: int) -> None:
    super().validate_for_input(height, width)
    if height < 2 * self.modes_x or width < 2 * self.modes_y:
      raise ValueError(
        f"FNO input resolution ({height}x{width}) must be at least twice the truncated modes "
        f"({2 * self.modes_x}x{2 * self.modes_y}) to satisfy Nyquist sampling."
      )

  def build(self, *, rngs: nnx.Rngs) -> FNO2D:
    return FNO2D(self, rngs=rngs)


class FNO2D(ConditionedBackbone):
  """The 2D Fourier Neural Operator backbone."""

  def __init__(self, config: FNO2DConfig, *, rngs: nnx.Rngs) -> None:
    self.config = config
    self.num_classes = config.num_classes
    self.num_modes = config.num_modes

    stem_channels = config.in_channels
    if config.conditioning.mechanism == "channel_concat":
      stem_channels += config.conditioning.k_max * config.in_channels

    # Stem: 1x1 lifting projection from input channel space to hidden width
    self.stem = nnx.Conv(stem_channels, config.width, kernel_size=(1, 1), rngs=rngs)

    # Cascaded FNO blocks
    self.blocks = nnx.List(
      [
        FNOBlock2d(
          config.width,
          config.width,
          config.modes_x,
          config.modes_y,
          norm_groups=config.norm_groups,
          rngs=rngs,
        )
        for _ in range(config.depth)
      ]
    )

    conditioning: ConditioningConfig = config.conditioning
    self.setup_conditioning(
      conditioning, config.in_channels, rngs=rngs, feature_dim=config.width
    )

    # Per-block FiLM generators
    if conditioning.mechanism in ("film", "oracle_cn2"):
      selected = set(conditioning.resolve_stages(config.depth))
      self.film = nnx.List(
        [
          FiLM(
            conditioning.embed_dim,
            config.width,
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

    trunk_out = config.mlp_hidden[-1] if config.mlp_hidden else config.width
    self.head_trunk = MLP(
      config.width,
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

    # Lifting projection
    h = self.stem(x)

    for index, block in enumerate(self.blocks):
      film = self.film[index]
      modulate = None
      if film is not None and code is not None:
        modulate = lambda feat, f=film: f(feat, code)  # noqa: E731
      h = block(h, modulate=modulate)

    pooled = self.condition_features(global_average_pool(h), code)
    features = self.head_trunk(pooled, train=train)
    logits, mode_logits = self.head(features)

    return ModelOutput(
      logits=logits,
      mode_logits=mode_logits,
      cond_embedding=code,
      cn2_pred=self.predict_cn2(code, train=train),
    )
