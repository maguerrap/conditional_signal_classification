"""The physics-informed baseline: project onto the mode basis, then a tiny MLP.

Every other backbone in this study learns its features.  This one is told them.  The transmitted
field is by construction a superposition of four known Laguerre-Gaussian modes, so the matched
filter is not a hypothesis -- it is the exact optimal receiver for the turbulence-free channel:

    c_i = <LG_i, psi>,   and in vacuum  |c_i|^2  is 1 for a transmitted mode and 0 otherwise.

That gives the study a **floor with a known value**.  On clean fields this model must classify at
essentially 100%, and if it does not, the bug is in the data or the basis rather than in anyone's
architecture.  As turbulence rises the projections smear into each other, and how fast that happens
is the physical difficulty of the channel, measured without a single learned feature.

The learned part is deliberately tiny -- a two-layer MLP on the eight real numbers that the four
complex projections amount to.  Its job is to undo the smearing, not to see the image, and keeping
it small is what makes "the CNN beats this by X" a statement about what the CNN sees *beyond* the
modal content.

**The projection is computed against intensity, not field.**  The detector is square-law and the
stored observable has no phase, so the true inner product is unavailable; what is used instead is
the overlap with each mode's *intensity* pattern.  That is a weaker statistic -- it discards the
interference cross-terms that distinguish some superpositions -- and it is the honest one for this
data.

**And the intensity patterns are not orthogonal.**  The *fields* are; their squared magnitudes are
not, so a raw overlap with one mode picks up energy from every other mode that is present, and the
answer is biased by which other modes happen to be on.  The fix is the standard one for correlated
templates: solve the least-squares problem against the Gram matrix of the basis, which turns a set
of correlated overlaps into an unbiased estimate of each mode's power.  Without it the "matched
filter" is not matched to anything, and the physics-informed floor sits below chance for the
classes with several modes on at once.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
from flax import nnx

from csc.configs.model import ConditioningConfig, ModelConfig
from csc.models.backbones.base import ConditionedBackbone
from csc.models.heads import build_head
from csc.models.layers.mlp import MLP
from csc.models.layers.modulation import FiLM
from csc.models.protocol import ModelOutput
from csc.registry import MODELS

if TYPE_CHECKING:  # pragma: no cover
  from jaxtyping import Array, Bool, Float, Int

__all__ = ["ModalProjection", "ModalProjectionConfig", "mode_intensity_basis"]

_MODAL_MECHANISMS = frozenset({"none", "film", "oracle_cn2", "bn_adapt", "hypernet_lora"})


def mode_intensity_basis(
  resolution: int, modes, *, w0_pixels: float, normalise: bool = True
) -> np.ndarray:
  """``(M, H, W)`` intensity patterns of the transmitted modes, on the sensor grid.

  Built analytically here rather than imported from :mod:`csc.generate.lg`, because that module
  needs the solver's ``SimulationConfig`` and this one must work on a machine with no solver
  installed -- a model should not require the data generator to be importable.  The radial profile
  is the same Laguerre-Gaussian expression evaluated in pixel units.
  """
  from math import factorial

  from scipy.special import genlaguerre

  centre = (resolution - 1) / 2.0
  y, x = np.mgrid[0:resolution, 0:resolution].astype(np.float64)
  dx, dy = x - centre, y - centre
  r2 = dx**2 + dy**2
  phi = np.arctan2(dy, dx)

  patterns = []
  for p, l in modes:
    argument = 2 * r2 / w0_pixels**2
    laguerre = np.polyval(genlaguerre(p, abs(l)).coef, argument)
    radial = (np.sqrt(2 * r2) / w0_pixels) ** abs(l)
    norm = np.sqrt(2 * factorial(p) / (np.pi * factorial(p + abs(l))))
    amplitude = norm * radial * laguerre * np.exp(-r2 / w0_pixels**2)
    field = amplitude * np.exp(1j * l * phi)
    intensity = np.abs(field) ** 2
    if normalise:
      total = intensity.sum()
      intensity = intensity / total if total > 0 else intensity
    patterns.append(intensity)
  return np.stack(patterns).astype(np.float32)


@MODELS.register("modal_projection")
@dataclasses.dataclass(frozen=True, kw_only=True)
class ModalProjectionConfig(ModelConfig):
  """Analytic modal projection followed by a small MLP."""

  resolution: int = 100
  #: Beam waist in *pixels*.  3 mm at the study's 1e-4 m spacing, binned 5x, is 6 px.
  w0_pixels: float = 6.0
  hidden: tuple[int, ...] = (64, 32)
  #: Learn a correction to the analytic basis.  Off by default: the point of the baseline is that
  #: the features are given, and a learnable basis quietly turns it into a one-layer convnet.
  learnable_basis: bool = False
  #: Solve against the Gram matrix instead of taking raw overlaps.  On by default -- the
  #: intensity patterns are correlated, so a raw overlap is biased by which other modes are on.
  whiten: bool = True
  in_channels: int = 1
  dropout: float = 0.0

  def __post_init__(self) -> None:
    super().__post_init__()
    if self.w0_pixels <= 0:
      raise ValueError(f"w0_pixels must be positive, got {self.w0_pixels}")
    if self.in_channels != 1:
      raise ValueError(
        f"{self.name} projects a single intensity channel, got in_channels={self.in_channels}"
      )

  @property
  def name(self) -> str:
    return "modal_projection"

  @property
  def supports(self) -> frozenset[str]:
    return _MODAL_MECHANISMS

  def validate_for_input(self, height: int, width: int) -> None:
    super().validate_for_input(height, width)
    if height != width:
      raise ValueError(f"{self.name} expects square input, got {height}x{width}")
    # The highest mode here is l=9, whose ring sits well outside the waist.  On a grid that
    # barely spans a few waists the outer modes are clipped by the aperture, and their
    # projections become a measurement of the crop rather than of the beam -- which would show
    # up as a physics-informed baseline that is quietly worse than chance.
    needed = int(np.ceil(6 * self.w0_pixels))
    if height < needed:
      raise ValueError(
        f"{self.name} with w0_pixels={self.w0_pixels} needs at least {needed}px to contain "
        f"the mode rings; a {height}x{width} grid clips the outer modes, so their "
        "projections measure the aperture rather than the field."
      )

  def build(self, *, rngs: nnx.Rngs) -> ModalProjection:
    return ModalProjection(self, rngs=rngs)


class ModalProjection(ConditionedBackbone):
  """The backbone described by :class:`ModalProjectionConfig`."""

  def __init__(self, config: ModalProjectionConfig, *, rngs: nnx.Rngs) -> None:
    from csc.generate.lg import MODES

    self.config = config
    self.num_classes = config.num_classes
    self.num_modes = config.num_modes

    basis = mode_intensity_basis(
      config.resolution, MODES[: config.num_modes], w0_pixels=config.w0_pixels
    )
    # A Param when the config asks for it, so the "given features" claim is checkable: a run
    # with learnable_basis=False has literally the analytic patterns in it at the end.
    self.basis = (
      nnx.Param(jnp.asarray(basis)) if config.learnable_basis else nnx.Variable(jnp.asarray(basis))
    )

    # ``pinv`` rather than ``inv``: two modes could in principle produce near-identical
    # intensity patterns on a coarse grid, and a singular Gram matrix should degrade to the
    # best available estimate rather than to NaNs halfway through a sweep.
    flat = basis.reshape(basis.shape[0], -1).astype(np.float64)
    gram_inverse = np.linalg.pinv(flat @ flat.T)
    self.gram_inverse = nnx.Variable(jnp.asarray(gram_inverse, dtype=jnp.float32))

    # Two numbers per mode: the raw overlap and its share of the total, which is what makes the
    # decision invariant to the beam's overall power.
    features = 2 * config.num_modes

    conditioning: ConditioningConfig = config.conditioning
    self.setup_conditioning(
      conditioning, config.in_channels, rngs=rngs, feature_dim=features
    )

    # FiLM on the projection vector rather than concatenation.  Concatenating the code would
    # make the conditional model a different function even with a zero-initialised generator,
    # so it could not be compared against its own unconditional twin at step 0 -- and that
    # comparison is the whole design of the ablation.
    self.film = (
      FiLM(conditioning.embed_dim, features, init_scale=conditioning.init_scale, rngs=rngs)
      if conditioning.mechanism in ("film", "oracle_cn2")
      else None
    )

    trunk_out = config.hidden[-1] if config.hidden else features
    self.trunk = MLP(
      features,
      config.hidden[:-1],
      trunk_out,
      dropout=config.dropout,
      activate_output=bool(config.hidden),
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

  def project(self, x: jnp.ndarray) -> jnp.ndarray:
    """Estimated power in each transmitted mode, ``(B, M)``.

    With ``whiten`` this is the least-squares solution to ``basis^T c ~ image``, which is what
    makes the estimate of one mode independent of which others are on.  Without it, the raw
    overlaps -- useful for seeing how much the whitening is doing.
    """
    image = x[..., 0]
    overlaps = jnp.einsum("bhw,mhw->bm", image, self.basis[...])
    if not self.config.whiten:
      return overlaps
    return overlaps @ self.gram_inverse[...].T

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
    """Forward pass of the modal projection classifier.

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

    overlaps = self.project(x)
    share = overlaps / (jnp.sum(jnp.abs(overlaps), axis=-1, keepdims=True) + 1e-8)
    features = jnp.concatenate([overlaps, share], axis=-1)
    if self.film is not None and code is not None:
      features = self.film(features, code)
    features = self.condition_features(features, code)

    logits, mode_logits = self.head(self.trunk(features, train=train))
    return ModelOutput(
      logits=logits,
      mode_logits=mode_logits,
      cond_embedding=code,
      cn2_pred=self.predict_cn2(code, train=train),
    )
