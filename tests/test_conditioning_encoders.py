"""Each example is conditioned on its own references, and on nothing else.

:class:`~csc.models.conditioning.encoders.CNNSetEncoder` folds the reference axis into the batch
before running its trunk -- ``(B, K, H, W, C) -> (B*K, H, W, C)`` -- which reads like it pools the
batch.  It does not: the result is immediately unfolded to ``(B, K, D)`` and pooled over ``axis=1``,
the reference axis, so every example gets its own code from its own set.

The fold is a vectorisation, and it is only sound because the trunk is applied per image and shares
no state across the batch.  That rests on the normalisation: GroupNorm normalises each sample over
channel groups, independent of its neighbours.  A BatchNorm trunk would make the fold mix statistics
across examples *and* across a single example's own references, and the code for one symbol would
depend on which other symbols happened to be batched with it.  These tests are what would fail.

**These are not the permutation-invariance tests, and the two axes must not be confused.**

* *Permutation invariance* is over ``K``: the references are an unordered set, so reordering one
  example's own references must leave its code unchanged.  That is the modelling requirement, and
  it lives in ``test_conditioning_is_permutation_invariant`` and
  ``test_reordering_the_references_changes_nothing``, both of which permute ``axis=1``.
* *Cross-example independence* is over ``B``, and is what this file covers.  Permuting the batch is
  not a symmetry to be invariant to -- the codes must move with their examples, which is
  equivariance, and follows from independence rather than restating it.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from csc.models.conditioning.encoders import CNNSetEncoder

BATCH, REFERENCES, RESOLUTION = 4, 3, 32


def encoder(pooling: str = "deepsets") -> CNNSetEncoder:
  """A small encoder in eval mode.

  Args:
    pooling: ``"mean"`` or ``"deepsets"``.

  Returns:
    The encoder, with dropout and any train-time behaviour disabled.
  """
  model = CNNSetEncoder(
    1, channels=(8, 16), embed_dim=12, pooling=pooling, norm_groups=4, rngs=nnx.Rngs(0)
  )
  model.eval()
  return model


def references(seed: int = 0) -> tuple[jnp.ndarray, jnp.ndarray]:
  """A batch of reference sets and an all-valid mask.

  Args:
    seed: draw seed.

  Returns:
    ``(B, K, H, W, 1)`` references and a ``(B, K)`` mask.
  """
  rng = np.random.default_rng(seed)
  shape = (BATCH, REFERENCES, RESOLUTION, RESOLUTION, 1)
  return (
    jnp.asarray(rng.standard_normal(shape), jnp.float32),
    jnp.ones((BATCH, REFERENCES), bool),
  )


@pytest.mark.parametrize("pooling", ["mean", "deepsets"])
def test_one_examples_references_do_not_reach_another(pooling: str) -> None:
  """Replacing example 0's references must move example 0's code and nothing else.

  This is the property the batch fold could plausibly break, and the reason the trunk normalises
  per sample rather than per batch.
  """
  model = encoder(pooling)
  cond, mask = references()
  before = model(cond, mask)

  rng = np.random.default_rng(1)
  replacement = jnp.asarray(
    rng.standard_normal((REFERENCES, RESOLUTION, RESOLUTION, 1)), jnp.float32
  )
  after = model(cond.at[0].set(replacement), mask)

  assert jnp.abs(after[0] - before[0]).max() > 1e-3, "example 0 must depend on its own references"
  assert jnp.array_equal(after[1:], before[1:]), "no other example may move"


@pytest.mark.parametrize("pooling", ["mean", "deepsets"])
def test_a_batch_is_only_a_vectorisation(pooling: str) -> None:
  """Encoding the batch equals encoding each example alone.

  If it did not, a model's prediction for one symbol would depend on which symbols happened to
  share its batch -- and the training and evaluation batch layouts differ.
  """
  model = encoder(pooling)
  cond, mask = references()

  batched = model(cond, mask)
  alone = jnp.stack([model(cond[i : i + 1], mask[i : i + 1])[0] for i in range(BATCH)])

  np.testing.assert_allclose(np.asarray(batched), np.asarray(alone), rtol=1e-3, atol=1e-3)


def test_the_code_is_one_row_per_example() -> None:
  """``(B, K, H, W, C)`` in, ``(B, embed_dim)`` out -- not a single code shared by the batch."""
  model = encoder()
  cond, mask = references()
  assert model(cond, mask).shape == (BATCH, model.embed_dim)


def test_the_trunk_normalisation_is_batch_independent() -> None:
  """The fold is only sound while nothing in the trunk pools across the batch axis.

  Asserted structurally as well as behaviourally: a BatchNorm added to the trunk would keep the
  shapes and break the invariant above, so name it here rather than rely on a numerical test to
  notice.
  """
  model = encoder()
  for block in model.blocks:
    assert isinstance(block.norm, nnx.GroupNorm), (
      f"the encoder trunk normalises with {type(block.norm).__name__}; anything that pools over "
      "the batch axis makes one example's code depend on its neighbours"
    )


def test_the_encoder_accepts_references_coarser_than_the_symbol() -> None:
  """The code is a global average pool, so the reference grid need not match the symbol's.

  This is what makes ``reference_resolution`` possible, and it is the largest lever on a
  conditional model's memory: the encoder runs over ``B * K`` images, so at 500px its first
  convolution alone allocates 4.1 GB at ``B=64, K=4``.
  """
  model = encoder()
  rng = np.random.default_rng(0)
  for reference in (RESOLUTION, RESOLUTION // 2, RESOLUTION // 4):
    cond = jnp.asarray(
      rng.standard_normal((BATCH, REFERENCES, reference, reference, 1)), jnp.float32
    )
    assert model(cond, jnp.ones((BATCH, REFERENCES), bool)).shape == (BATCH, model.embed_dim)


def test_mechanisms_that_align_references_to_the_symbol_refuse_a_coarser_grid() -> None:
  """``channel_concat`` and the token mechanisms need the references at the symbol's resolution.

  They consume them as spatial input -- stacked as extra channels, or embedded through the
  image's own patch grid -- so a coarser reference set is a shape error at the first batch.
  Refusing it at config load turns that into a message naming the fix.
  """
  from csc.configs.model import REFERENCE_ALIGNED_MECHANISMS, ConditioningConfig

  for mechanism in REFERENCE_ALIGNED_MECHANISMS:
    with pytest.raises(ValueError, match="aligned to the symbol"):
      ConditioningConfig(mechanism=mechanism, reference_resolution=32, k_max=2)

  # A pooled-code mechanism is unaffected.
  assert ConditioningConfig(mechanism="film", reference_resolution=32, k_max=2)


def test_a_reference_resolution_must_divide_what_the_loader_delivers() -> None:
  """The reduction is an area average, so a non-divisor has no meaning."""
  from csc.configs.data import DataConfig
  from csc.configs.experiment import ExperimentConfig
  from csc.configs.model import ConditioningConfig
  from csc.models.backbones.cnn import CNNConfig

  config = ExperimentConfig(
    name="probe",
    model=CNNConfig(
      channels=(8, 16),
      conditioning=ConditioningConfig(mechanism="film", k_max=2, reference_resolution=48),
    ),
    data=DataConfig(dataset="d", val_dataset="v", array_resolution=128),
  )
  with pytest.raises(ValueError, match="does not divide"):
    config.validate_against_dataset(resolution=128, num_classes=15, has_pilots=False)


def test_the_pipeline_reduces_references_after_augmenting_them(v2_dataset) -> None:
  """The reduction runs after the frame transform, not before it.

  The symbol and its references come off one camera, so a single frame transform is applied to
  them together -- which needs them on the same grid.  Reducing the references first makes that
  concatenation a shape error the moment augmentation is on, and augmentation is on by default.
  """
  import dataclasses

  from csc.configs.data import AugmentConfig, DataConfig, NormaliseConfig
  from csc.configs.model import ConditioningConfig
  from csc.data.manifest import build_manifest
  from csc.data.pipeline import build_pipeline

  manifest = build_manifest(v2_dataset[0].parent.parent)
  native = manifest.shards[0].resolution

  data = DataConfig(
    dataset="unused",
    array_resolution=native,
    workers=0,
    normalise=NormaliseConfig(kind="none"),
    # Both groups on: the frame transform is what needs matching grids, and the detector noise
    # is what must not be averaged away before it is applied.
    augment=AugmentConfig(roll_deg=(-5.0, 5.0), shift_px=(-3.0, 3.0), read_sigma=0.02),
  )
  conditioning = ConditioningConfig(
    mechanism="film",
    encoder="cnn_deepsets",
    scope="same_cn2",
    k_max=2,
    reference_resolution=native // 4,
  )

  spec = build_pipeline(
    data,
    manifest=manifest,
    shards=tuple(manifest.shards),
    conditioning=conditioning,
    training=True,
    num_epochs=1,
    seed=0,
    batch_size=2,
    compute_stats_if_missing=False,
    stats=None,
  )
  batch = next(iter(spec.dataset))
  assert batch.x.shape[1:3] == (native, native), "the symbol keeps the sensor's resolution"
  assert batch.cond.shape[2:4] == (native // 4, native // 4), "the references drop to their own"

  # And with augmentation off, so the two paths agree about shapes.
  plain = dataclasses.replace(data, augment=AugmentConfig.none())
  spec = build_pipeline(
    plain,
    manifest=manifest,
    shards=tuple(manifest.shards),
    conditioning=conditioning,
    training=True,
    num_epochs=1,
    seed=0,
    batch_size=2,
    compute_stats_if_missing=False,
    stats=None,
  )
  batch = next(iter(spec.dataset))
  assert batch.x.shape[1:3] == (native, native)
  assert batch.cond.shape[2:4] == (native // 4, native // 4)


@pytest.mark.parametrize("pooling", ["mean", "deepsets"])
def test_pair_permutation_invariance(pooling: str) -> None:
  """Permuting the pairs (pilot_image, pilot_char) together must leave the code unchanged."""
  model = CNNSetEncoder(
    1,
    channels=(8, 16),
    embed_dim=12,
    pooling=pooling,
    norm_groups=4,
    pilot_char_type="index",
    num_modes=4,
    char_embed_dim=16,
    rngs=nnx.Rngs(0),
  )
  model.eval()

  cond, mask = references()
  # Different character indices per reference slot: e.g. [0, 1, 2]
  chars = jnp.broadcast_to(jnp.array([[0, 1, 2]], dtype=jnp.int32), (BATCH, REFERENCES))

  # Original order
  code_orig = model(cond, mask, cond_chars=chars)

  # Permute the pairs together (e.g. reverse order: slot 2, slot 1, slot 0)
  perm = jnp.array([2, 0, 1])
  cond_perm = cond[:, perm]
  chars_perm = chars[:, perm]
  mask_perm = mask[:, perm]

  code_perm = model(cond_perm, mask_perm, cond_chars=chars_perm)
  np.testing.assert_allclose(code_orig, code_perm, rtol=1e-4, atol=1e-5)


def test_character_mismatch_changes_code() -> None:
  """Mismatching the character and observation must change the conditioning code."""
  model = CNNSetEncoder(
    1,
    channels=(8, 16),
    embed_dim=12,
    pooling="deepsets",
    norm_groups=4,
    pilot_char_type="index",
    num_modes=4,
    char_embed_dim=16,
    rngs=nnx.Rngs(0),
  )
  model.eval()

  cond, mask = references()
  chars = jnp.broadcast_to(jnp.array([[0, 1, 2]], dtype=jnp.int32), (BATCH, REFERENCES))

  code_orig = model(cond, mask, cond_chars=chars)

  # Permute characters WITHOUT permuting images:
  mismatched_chars = chars[:, jnp.array([1, 2, 0])]
  code_mismatched = model(cond, mask, cond_chars=mismatched_chars)

  assert not jnp.allclose(code_orig, code_mismatched, atol=1e-3), (
    "the network must be sensitive to which character is associated with which observation"
  )


def test_dict_conditioning_input_equivalence() -> None:
  """Passing conditioning as a dictionary must yield identical output to kwargs."""
  from csc.configs.model import ConditioningConfig
  from csc.models.backbones.cnn import CNNConfig
  from csc.models.build import build_model

  config = CNNConfig(
    channels=(16, 32),
    mlp_hidden=(),
    conditioning=ConditioningConfig(
      mechanism="film",
      encoder="cnn_mean",
      scope="same_realization",
      k_max=REFERENCES,
      pilot_char_type="index",
    ),
  )
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()

  rng = np.random.default_rng(0)
  x = jnp.asarray(rng.standard_normal((BATCH, RESOLUTION, RESOLUTION, 1)), jnp.float32)
  cond, mask = references()
  chars = jnp.broadcast_to(jnp.array([[0, 1, 2]], dtype=jnp.int32), (BATCH, REFERENCES))

  # Keyword argument call
  out_kwargs = model(x, cond=cond, cond_chars=chars, cond_mask=mask)

  # Dictionary call
  cond_dict = {"cond": cond, "cond_chars": chars, "cond_mask": mask}
  out_dict = model(x, cond=cond_dict)

  np.testing.assert_allclose(out_kwargs.logits, out_dict.logits, rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(
    out_kwargs.cond_embedding, out_dict.cond_embedding, rtol=1e-5, atol=1e-6
  )
