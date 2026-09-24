"""Turning a set of reference measurements into a conditioning code.

Two properties are non-negotiable and both are tested:

**Permutation invariance, over the reference axis.**  The references are an unordered set -- a
pilot preamble has no canonical ordering -- so the code must not depend on which of an example's
own ``K`` slots a reference landed in.  Every encoder here pools across that axis with a symmetric
function.  This says nothing about the batch axis, over which the encoder is not invariant but
equivariant: each example's code follows its own example.

**Mask correctness.**  Batches are padded to ``K_max`` so that a varying K never retriggers
compilation, which means padded slots must be *excluded*, not zeroed.  A zeroed image is a
perfectly valid input; an encoder would embed it happily and drag the pooled code toward whatever
"black frame" means.  ``masked_mean`` and ``masked_moments`` handle this, and
``test_variable_k_masking`` asserts that K=2 padded into K_max=8 gives identical logits to a
genuine K=2 input.

Pooling choice matters more than it looks.  A plain mean discards how much the references
*disagree* with each other -- which is exactly the signal that separates a strongly scattering
channel from a weak one -- so ``cnn_deepsets`` concatenates the mean, max and standard deviation
for the same encoder cost.
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from flax import nnx

from csc.configs.model import ConditioningConfig
from csc.models.conditioning.fct import FunnelConditioningTransformer
from csc.models.conditioning.lct import LightweightConditioningTransformer
from csc.models.layers.conv import ConvBlock, global_average_pool, max_pool
from csc.models.layers.mlp import MLP, masked_mean, masked_moments

__all__ = [
  "CNNSetEncoder",
  "FunnelConditioningTransformer",
  "LightweightConditioningTransformer",
  "OracleCn2Encoder",
  "build_encoder",
  "fourier_features",
]


class CNNSetEncoder(nnx.Module):
  """A small convolutional trunk applied per reference, then pooled across the set.

  **Per example, not per batch.**  ``(B, K, H, W, C)`` in, ``(B, embed_dim)`` out: the pooling is
  over ``K``, so example ``i``'s code is a function of example ``i``'s references alone.

  The trunk is deliberately smaller than the classifier backbone: its job is to characterise the
  *channel*, not to classify the symbol, and giving it classifier-scale capacity mostly teaches
  it to leak symbol identity into the code.
  """

  def __init__(
    self,
    in_channels: int,
    *,
    channels: Sequence[int] = (16, 32, 64, 128),
    embed_dim: int = 128,
    pooling: str = "mean",
    norm_groups: int = 4,
    pilot_char_type: str = "index",
    num_modes: int = 4,
    char_embed_dim: int = 32,
    rngs: nnx.Rngs,
  ) -> None:
    if pooling not in ("mean", "deepsets"):
      raise ValueError(f"unknown pooling {pooling!r}; expected 'mean' or 'deepsets'")

    widths = [in_channels, *channels]
    self.blocks = nnx.List(
      [
        ConvBlock(widths[i], widths[i + 1], norm_groups=norm_groups, rngs=rngs)
        for i in range(len(widths) - 1)
      ]
    )
    self.pooling = pooling
    self.pilot_char_type = pilot_char_type
    self.num_modes = num_modes
    self.char_embed_dim = char_embed_dim

    if pilot_char_type == "index":
      # Slot `num_modes` is reserved for unknown / masked / negative indices
      self.char_embed = nnx.Embed(num_modes + 1, char_embed_dim, rngs=rngs)
      self.fuse = MLP(
        channels[-1] + char_embed_dim,
        (channels[-1],),
        channels[-1],
        activation=jax.nn.gelu,
        rngs=rngs,
      )
    elif pilot_char_type == "coeffs":
      self.char_embed = MLP(num_modes, (), char_embed_dim, rngs=rngs)
      self.fuse = MLP(
        channels[-1] + char_embed_dim,
        (channels[-1],),
        channels[-1],
        activation=jax.nn.gelu,
        rngs=rngs,
      )
    else:
      self.char_embed = None
      self.fuse = None

    # DeepSets pooling concatenates three statistics, so the projection sees 3x the width.
    pooled_width = channels[-1] * (3 if pooling == "deepsets" else 1)
    self.project = MLP(pooled_width, (), embed_dim, rngs=rngs)
    self.embed_dim = embed_dim
    self.num_downsamples = len(self.blocks)

  def encode_one(self, x: jax.Array) -> jax.Array:
    """Embed a flat batch of images, ``(N, H, W, C) -> (N, D_trunk)``."""
    for block in self.blocks:
      x = max_pool(block(x), window=2)
    return global_average_pool(x)

  def encode_pool(
    self,
    pool: jax.Array,
    index: jax.Array,
    cond_mask: jax.Array | None = None,
    cond_chars: jax.Array | None = None,
    *,
    train: bool = False,
  ) -> jax.Array:
    """Encode a *shared* reference pool once, then gather per example.

    **The fix for P8.**  With ``scope="same_cn2"`` every example in the batch draws its
    references from the same small pool, so the naive path re-encodes the same images once per
    target: ``B x K`` trunk forwards where ``P`` would do.  At the evaluation setting -- a pool
    of 5 realizations x 15 classes, ``B = 256``, ``K = 4`` -- that is 1024 forwards instead of
    75, and the conditioning encoder is a large fraction of step time for the FiLM models.

    Args:
        pool: the distinct reference images, ``(P, H, W, C)``.
        index: which pool entry fills each slot, ``(B, K)``.
        cond_mask: which slots are real, ``(B, K)``.
        cond_chars: known character identities/values of the references, ``(B, K)`` or ``(B, K, M)``.

    The result is identical to calling this encoder on the gathered references -- the gather
    simply happens after the trunk instead of before it, which is valid because the trunk is
    applied per image and shares no state across the set.
    """
    if pool.ndim != 4:
      raise ValueError(f"expected a (P, H, W, C) pool, got shape {pool.shape}")
    if index.ndim != 2:
      raise ValueError(f"expected a (B, K) index, got shape {index.shape}")

    embeddings = self.encode_one(pool)  # (P, D_trunk) -- P forwards, not B*K
    gathered = embeddings[index]  # (B, K, D_trunk)

    if cond_chars is not None and self.char_embed is not None and self.fuse is not None:
      if self.pilot_char_type == "index":
        safe_indices = jnp.where(cond_chars >= 0, cond_chars, self.num_modes)
        char_features = self.char_embed(safe_indices)
      elif self.pilot_char_type == "coeffs":
        char_features = self.char_embed(cond_chars, train=train)
      else:
        char_features = None

      if char_features is not None:
        pair_features = jnp.concatenate([gathered, char_features], axis=-1)
        gathered = self.fuse(pair_features, train=train)

    if self.pooling == "deepsets":
      pooled = masked_moments(gathered, cond_mask, axis=1)
    else:
      pooled = masked_mean(gathered, cond_mask, axis=1)
    return self.project(pooled, train=train)

  def __call__(
    self,
    cond: jax.Array,
    cond_mask: jax.Array | None = None,
    cond_chars: jax.Array | None = None,
    *,
    train: bool = False,
  ) -> jax.Array:
    """Args:
    cond: references, ``(B, K, H, W, C)``.
    cond_mask: which slots are real, ``(B, K)``.
    cond_chars: known character identities/values of the references, ``(B, K)`` or ``(B, K, M)``.

    Returns the pooled conditioning code, ``(B, embed_dim)``.
    """
    if cond.ndim != 5:
      raise ValueError(f"expected (B, K, H, W, C) references, got shape {cond.shape}")
    b, k = cond.shape[:2]

    # Fold the reference axis into the batch so the trunk runs once over B*K images rather than
    # K separate passes, then unfold and pool over `axis=1` -- the reference axis.  Each example
    # is therefore conditioned on its own K references and on nothing else; the fold is a
    # vectorisation, not a pooling.
    flat = cond.reshape(b * k, *cond.shape[2:])
    embeddings = self.encode_one(flat).reshape(b, k, -1)

    # Local pair binding: fuse observation features with character embedding before set pooling
    if cond_chars is not None and self.char_embed is not None and self.fuse is not None:
      if self.pilot_char_type == "index":
        safe_indices = jnp.where(cond_chars >= 0, cond_chars, self.num_modes)
        char_features = self.char_embed(safe_indices)
      elif self.pilot_char_type == "coeffs":
        char_features = self.char_embed(cond_chars, train=train)
      else:
        char_features = None

      if char_features is not None:
        pair_features = jnp.concatenate([embeddings, char_features], axis=-1)
        embeddings = self.fuse(pair_features, train=train)

    if self.pooling == "deepsets":
      pooled = masked_moments(embeddings, cond_mask, axis=1)
    else:
      pooled = masked_mean(embeddings, cond_mask, axis=1)
    return self.project(pooled, train=train)


def fourier_features(x: jax.Array, num_bands: int = 8, max_freq: float = 8.0) -> jax.Array:
  """Sinusoidal features of a scalar, ``(B,) -> (B, 2 * num_bands)``.

  A raw scalar entering a linear layer contributes a single direction and is nearly useless as a
  conditioning signal; a Fourier expansion gives the network something it can actually shape a
  response around.
  """
  frequencies = jnp.linspace(1.0, max_freq, num_bands)
  scaled = x[:, None] * frequencies[None, :] * jnp.pi
  return jnp.concatenate([jnp.sin(scaled), jnp.cos(scaled)], axis=-1)


class OracleCn2Encoder(nnx.Module):
  """Conditions on the *true* turbulence strength.

  Not a deployable receiver -- it is handed a quantity a real one would have to estimate.  Its
  purpose is to be a ceiling: if learned conditioning from reference images matches it, then the
  conditioning network has learned nothing beyond ``log10(Cn2)``, and the interesting claim about
  inverting the instantaneous channel does not hold.
  """

  def __init__(self, *, embed_dim: int = 128, num_bands: int = 8, rngs: nnx.Rngs) -> None:
    self.num_bands = num_bands
    self.project = MLP(2 * num_bands, (embed_dim,), embed_dim, rngs=rngs)
    self.embed_dim = embed_dim

  def __call__(self, cond_scalar: jax.Array, *, train: bool = False) -> jax.Array:
    """Args: ``cond_scalar`` is ``log10(Cn2)``, shape ``(B,)`` or ``(B, 1)``."""
    scalar = cond_scalar.reshape(cond_scalar.shape[0])
    # Cn2 spans 4.4e-10 to 8e-8, i.e. log10 in roughly [-9.4, -7.1].  Centring and scaling to
    # order 1 keeps the Fourier bands in a useful range.
    normalised = (scalar + 8.0) / 2.0
    return self.project(fourier_features(normalised, self.num_bands), train=train)


def build_encoder(
  config: ConditioningConfig, in_channels: int, *, rngs: nnx.Rngs
) -> nnx.Module | None:
  """Instantiate the reference encoder described by ``config``, or ``None`` if unconditional."""
  if not config.enabled:
    return None

  if config.mechanism == "oracle_cn2":
    return OracleCn2Encoder(embed_dim=config.embed_dim, rngs=rngs)

  if config.mechanism == "bn_adapt":
    # Parameter-free: the mechanism normalises the input using reference statistics and needs
    # no learned code at all.
    return None

  if config.mechanism == "channel_concat":
    # The references enter as extra input channels, so the backbone's own first convolution is
    # the encoder.  Building a separate one would add parameters nothing reads.
    return None

  if config.encoder == "lct":
    res = config.reference_resolution if config.reference_resolution is not None else 50
    return LightweightConditioningTransformer(
      in_channels,
      embed_dim=config.embed_dim,
      pooling="deepsets",
      pilot_char_type=getattr(config, "pilot_char_type", "index"),
      num_modes=getattr(config, "num_modes", 15),
      resolution=res,
      rngs=rngs,
    )

  if config.encoder == "fct":
    res = config.reference_resolution if config.reference_resolution is not None else 50
    return FunnelConditioningTransformer(
      in_channels,
      embed_dim=config.embed_dim,
      pooling="deepsets",
      pilot_char_type=getattr(config, "pilot_char_type", "index"),
      num_modes=getattr(config, "num_modes", 15),
      resolution=res,
      rngs=rngs,
    )

  if config.encoder in ("cnn_mean", "shared_backbone"):
    pooling = "mean"
  elif config.encoder == "cnn_deepsets":
    pooling = "deepsets"
  else:
    raise NotImplementedError(
      f"reference encoder {config.encoder!r} is declared but not yet implemented; "
      "available now: cnn_mean, cnn_deepsets, lct"
    )

  return CNNSetEncoder(
    in_channels,
    channels=config.encoder_channels,
    embed_dim=config.embed_dim,
    pooling=pooling,
    pilot_char_type=getattr(config, "pilot_char_type", "index"),
    num_modes=getattr(config, "num_modes", 4),
    char_embed_dim=getattr(config, "char_embed_dim", 32),
    rngs=rngs,
  )
