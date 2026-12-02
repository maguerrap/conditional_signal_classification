"""Machinery every backbone shares.

Three things are the same whatever the architecture is: turning the reference beams into a pooled
code, the parameter-free ``bn_adapt`` renormalisation, and the auxiliary Cn2 head.  They live here
so that every backbone shares one implementation by construction -- a change to the epsilon in
``bn_adapt`` reaches all of them, and two backbones cannot quietly disagree about what the
mechanism means.

What is *not* here is anything architecture-specific.  Where the conditioning code enters the
network -- per-channel FiLM in a convnet, AdaLN inside a transformer block, extra tokens in a
sequence -- is exactly what the ablation varies, so it stays in each backbone where it can be read.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from csc.configs.model import ConditioningConfig
from csc.models.conditioning.encoders import build_encoder
from csc.models.conditioning.hypernet import ConditionalLoRA
from csc.models.layers.mlp import MLP

__all__ = ["ConditionedBackbone"]


class ConditionedBackbone(nnx.Module):
  """Mixin for the conditioning parts of a backbone.

  Subclasses call :meth:`setup_conditioning` in ``__init__`` and then use :meth:`encode_cond`,
  :meth:`adapt_input` and :meth:`predict_cn2` in their forward pass.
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
    """Build the reference encoder, the auxiliary head, and any feature-level mechanism.

    ``build_pooled_encoder`` is False for the token-level mechanisms, which consume the
    reference images as sequence elements and never form a pooled code.  ``feature_dim`` is the
    width of the pooled feature vector the backbone will hand to :meth:`condition_features`;
    it is required for ``hypernet_lora`` and unused otherwise.
    """
    self.conditioning = conditioning
    self.encoder = (
      build_encoder(conditioning, in_channels, rngs=rngs) if build_pooled_encoder else None
    )
    self.cn2_head = (
      MLP(conditioning.embed_dim, (conditioning.embed_dim // 2,), 1, rngs=rngs)
      if conditioning.aux_cn2_weight > 0
      else None
    )

    if conditioning.mechanism == "hypernet_lora":
      if feature_dim is None:
        raise ValueError(
          "hypernet_lora conditions the pooled feature map, so the backbone must pass "
          "feature_dim to setup_conditioning()"
        )
      self.lora = ConditionalLoRA(
        feature_dim,
        conditioning.embed_dim,
        rank=min(conditioning.lora_rank, feature_dim),
        init_scale=conditioning.init_scale,
        rngs=rngs,
      )
    else:
      self.lora = None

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
    rather than once per slot -- the P8 saving.  The result is identical either way; the gather
    simply happens after the trunk instead of before it.
    """
    cond, cond_mask, cond_scalar, cond_pool, cond_index, cond_chars = self.unpack_conditioning(
      cond, cond_mask, cond_scalar, cond_pool, cond_index, cond_chars
    )
    if self.encoder is None:
      return None
    if self.conditioning.mechanism == "oracle_cn2":
      if cond_scalar is None:
        raise ValueError(
          "oracle_cn2 conditioning requires cond_scalar (the true log10 Cn2); the data "
          "pipeline must supply it"
        )
      return self.encoder(cond_scalar, train=train)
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

  def concat_references(self, x: jax.Array, cond: jax.Array | dict | None, cond_mask=None) -> jax.Array:
    """``channel_concat``: stack the references onto the input as extra channels.

    The crudest conditioning there is -- no encoder, no pooling, no permutation invariance, and
    the first convolution sees the references and the symbol together.  That is exactly why it
    is a useful control: it asks whether the elaborate set encoders are earning anything over
    simply showing the network the reference pictures.

    The references are laid out in a *fixed* slot order, so unlike every other mechanism here
    this one is not permutation invariant.  That is a property of the control, not an
    oversight: if it matches a permutation-invariant mechanism, the invariance was not what
    mattered.
    """
    if isinstance(cond, dict):
      cond_mask = cond.get("cond_mask", cond.get("mask", cond_mask))
      cond = cond.get("cond", cond.get("images", cond.get("x")))
    if self.conditioning.mechanism != "channel_concat" or cond is None:
      return x
    # Masked slots are zeroed rather than dropped: the channel count is fixed at k_max so the
    # shape never depends on K, which is what keeps a varying K from retriggering compilation.
    if cond_mask is not None:
      cond = cond * cond_mask[:, :, None, None, None].astype(cond.dtype)
    batch, k, height, width, channels = cond.shape
    flat = cond.transpose(0, 2, 3, 1, 4).reshape(batch, height, width, k * channels)
    return jnp.concatenate([x, flat], axis=-1)

  def adapt_input(
    self,
    x: jax.Array,
    cond: jax.Array | dict | None,
    cond_mask: jax.Array | None = None,
  ) -> jax.Array:
    """``bn_adapt``: renormalise the symbol using its own references' statistics.

    Zero learnable parameters, which is the point.  If a learned mechanism only matches this,
    the result is a statement about input normalisation rather than about channel estimation --
    and that is the comparison the control exists to make possible.
    """
    if isinstance(cond, dict):
      cond_mask = cond.get("cond_mask", cond.get("mask", cond_mask))
      cond = cond.get("cond", cond.get("images", cond.get("x")))
    if self.conditioning.mechanism != "bn_adapt" or cond is None:
      return x

    if cond_mask is not None:
      weights = cond_mask.astype(cond.dtype)[:, :, None, None, None]
      sum_w = jnp.maximum(jnp.sum(weights, axis=(1, 2, 3), keepdims=True), 1.0)
      mean = jnp.sum(cond * weights, axis=(1, 2, 3), keepdims=True) / sum_w
      var = jnp.sum(jnp.square(cond - mean) * weights, axis=(1, 2, 3), keepdims=True) / sum_w
      std = jnp.sqrt(jnp.maximum(var, 0.0) + 1e-6)[:, 0]
      mean = mean[:, 0]
    else:
      axes = tuple(range(1, cond.ndim - 1))
      mean = cond.mean(axis=axes, keepdims=True)[:, 0]
      std = cond.std(axis=axes, keepdims=True)[:, 0]
    return (x - mean) / (std + 1e-6)

  def condition_features(self, features: jax.Array, code: jax.Array | None) -> jax.Array:
    """Apply any feature-level conditioning mechanism to the pooled representation.

    Only ``hypernet_lora`` lives here.  The others act earlier -- FiLM inside the stages, AdaLN
    inside the transformer blocks -- because *where* the conditioning enters is the thing the
    ablation varies, and collapsing them all to one site would erase the comparison.
    """
    if self.lora is None or code is None:
      return features
    return self.lora(features, code)

  def predict_cn2(self, code: jax.Array | None, *, train: bool) -> jax.Array | None:
    """The auxiliary turbulence-strength regression, when the config asks for one."""
    if self.cn2_head is None or code is None:
      return None
    return self.cn2_head(code, train=train)[:, 0]
