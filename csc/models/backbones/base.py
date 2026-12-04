"""Shared conditioning machinery for every spatial backbone.

Handles reference-set encoding into a pooled conditioning code, input-level channel
concatenation, and the optional auxiliary log-Cn2 prediction head. Architecture-specific
feature modulation (FiLM, AdaLN-Zero, or token concatenation) lives inside each backbone.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from csc.configs.model import ConditioningConfig
from csc.models.conditioning.encoders import build_encoder
from csc.models.layers.mlp import MLP

__all__ = ["ConditionedBackbone"]


class ConditionedBackbone(nnx.Module):
  """Mixin for the conditioning parts of a backbone.

  Subclasses call :meth:`setup_conditioning` in ``__init__`` and then use :meth:`encode_cond`,
  :meth:`concat_references` and :meth:`predict_cn2` in their forward pass.
  """

  def setup_conditioning(
    self,
    conditioning: ConditioningConfig,
    in_channels: int,
    *,
    rngs: nnx.Rngs,
    build_pooled_encoder: bool = True,
    feature_dim: int | None = None,
  ) -> None:
    """Build the reference encoder and optional auxiliary Cn2 head.

    ``build_pooled_encoder`` is False for token-level mechanisms, which consume the reference
    images as sequence elements rather than forming a pooled code.
    """
    del feature_dim
    self.conditioning = conditioning
    self.encoder = (
      build_encoder(conditioning, in_channels, rngs=rngs) if build_pooled_encoder else None
    )
    self.cn2_head = (
      MLP(conditioning.embed_dim, (conditioning.embed_dim // 2,), 1, rngs=rngs)
      if conditioning.aux_cn2_weight > 0
      else None
    )

  @staticmethod
  def unpack_conditioning(
    cond: jax.Array | dict | None,
    cond_mask: jax.Array | None = None,
    cond_scalar: jax.Array | None = None,
    cond_pool: jax.Array | None = None,
    cond_index: jax.Array | None = None,
    cond_chars: jax.Array | None = None,
  ) -> tuple[
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
  ]:
    """Unpack conditioning arguments whether passed as separate arrays or packaged in a dict."""
    if isinstance(cond, dict):
      cond_mask = cond.get("cond_mask", cond.get("mask", cond_mask))
      cond_chars = cond.get("cond_chars", cond.get("chars", cond_chars))
      cond_scalar = cond.get("cond_scalar", cond.get("scalar", cond_scalar))
      cond_pool = cond.get("cond_pool", cond.get("pool", cond_pool))
      cond_index = cond.get("cond_index", cond.get("index", cond_index))
      cond = cond.get("cond", cond.get("images", cond.get("x")))
    return cond, cond_mask, cond_scalar, cond_pool, cond_index, cond_chars

  def encode_cond(
    self,
    cond: jax.Array | dict | None,
    cond_mask: jax.Array | None = None,
    cond_scalar: jax.Array | None = None,
    cond_pool: jax.Array | None = None,
    cond_index: jax.Array | None = None,
    cond_chars: jax.Array | None = None,
    *,
    train: bool,
  ) -> jax.Array | None:
    """The pooled conditioning code, or ``None`` when the model is unconditional.

    When the batch offers a deduplicated pool, the encoder runs once per *distinct* reference
    rather than once per slot, then gathers per example.
    """
    cond, cond_mask, cond_scalar, cond_pool, cond_index, cond_chars = self.unpack_conditioning(
      cond, cond_mask, cond_scalar, cond_pool, cond_index, cond_chars
    )
    if self.encoder is None:
      return None
    if cond_pool is not None and cond_index is not None:
      return self.encoder.encode_pool(
        cond_pool, cond_index, cond_mask, cond_chars=cond_chars, train=train
      )
    if cond is None:
      raise ValueError(
        f"conditioning mechanism {self.conditioning.mechanism!r} requires reference "
        "images, but the batch carried none"
      )
    return self.encoder(cond, cond_mask, cond_chars=cond_chars, train=train)

  def concat_references(
    self, x: jax.Array, cond: jax.Array | dict | None, cond_mask=None
  ) -> jax.Array:
    """``channel_concat``: stack the references onto the input as extra channels.

    The references are stacked in a fixed mode slot order with masked slots zeroed so the
    channel count stays fixed at ``(1 + k_max) * C`` across varying K.
    """
    if isinstance(cond, dict):
      cond_mask = cond.get("cond_mask", cond.get("mask", cond_mask))
      cond = cond.get("cond", cond.get("images", cond.get("x")))
    if self.conditioning.mechanism != "channel_concat" or cond is None:
      return x
    if cond_mask is not None:
      cond = cond * cond_mask[:, :, None, None, None].astype(cond.dtype)
    batch, k, height, width, channels = cond.shape
    flat = cond.transpose(0, 2, 3, 1, 4).reshape(batch, height, width, k * channels)
    return jnp.concatenate([x, flat], axis=-1)

  def predict_cn2(self, code: jax.Array | None, *, train: bool) -> jax.Array | None:
    """The auxiliary turbulence-strength regression, when the config asks for one."""
    if self.cn2_head is None or code is None:
      return None
    return self.cn2_head(code, train=train)[:, 0]
