"""Tests for encoding a shared reference pool once per batch.

With ``scope="same_cn2"`` every example in a batch draws its references from the same small pool,
so the collated array holds the same handful of images repeated once per target.  Encoding it as it
stands costs ``B x K`` trunk forwards where ``P`` would do -- at the evaluation setting (a pool of 5
realizations x 15 classes, ``B = 256``, ``K = 4``) that is 1024 forwards instead of 75.

Two things have to hold, and only one of them is about speed: the encoder must run ``P`` times, and
the result must be *identical* to the naive path.  An optimisation that changes the numbers is not
an optimisation, it is a second model.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from csc.data.pool import dedupe_references
from csc.models.conditioning.encoders import CNNSetEncoder

RESOLUTION = 16
CHANNELS = (4, 8)
EMBED = 8


def encoder(pooling: str = "mean") -> CNNSetEncoder:
  model = CNNSetEncoder(
    1, channels=CHANNELS, embed_dim=EMBED, pooling=pooling, norm_groups=2, rngs=nnx.Rngs(0)
  )
  model.eval()
  return model


def shared_batch(batch: int = 8, k: int = 4, pool_size: int = 5, seed: int = 0):
  """A batch whose references all come from one small pool, as ``scope='same_cn2'`` produces."""
  rng = np.random.default_rng(seed)
  pool = rng.normal(size=(pool_size, RESOLUTION, RESOLUTION, 1)).astype(np.float32)
  ids = rng.integers(0, pool_size, size=(batch, k))
  cond = pool[ids]
  return cond, ids, pool


# --------------------------------------------------------------------------- deduplication


def test_a_shared_pool_is_recovered() -> None:
  cond, ids, _pool = shared_batch(batch=8, k=4, pool_size=5)
  result = dedupe_references(cond, ids)
  assert result is not None

  recovered, index = result
  assert recovered.shape[0] <= 5
  np.testing.assert_allclose(recovered[index], cond)


def test_the_gather_reconstructs_the_references_exactly() -> None:
  """The equivalence the whole optimisation rests on."""
  cond, ids, _ = shared_batch(batch=16, k=4, pool_size=6, seed=3)
  pool, index = dedupe_references(cond, ids)
  np.testing.assert_array_equal(pool[index], cond)


def test_distinct_references_are_left_alone() -> None:
  """**Not a pessimisation on ``same_realization``.**

  When every example genuinely has its own references the pool is the same size as the input, so
  the gather is pure overhead and deduplication declines.
  """
  rng = np.random.default_rng(1)
  cond = rng.normal(size=(8, 4, RESOLUTION, RESOLUTION, 1)).astype(np.float32)
  ids = np.arange(32).reshape(8, 4)
  assert dedupe_references(cond, ids) is None


def test_padded_slots_do_not_enter_the_pool() -> None:
  cond, ids, _ = shared_batch(batch=8, k=4, pool_size=3)
  mask = np.ones((8, 4), bool)
  mask[:, 2:] = False
  ids = ids.copy()
  ids[~mask] = -1

  pool, index = dedupe_references(cond, ids, mask)
  assert (index >= 0).all() and (index < len(pool)).all()
  np.testing.assert_allclose(pool[index][mask], cond[mask])


def test_mismatched_shapes_are_refused() -> None:
  cond, ids, _ = shared_batch()
  with pytest.raises(ValueError, match="disagree about"):
    dedupe_references(cond, ids[:, :2])


# --------------------------------------------------------------------------- the encoder


@pytest.mark.parametrize("pooling", ["mean", "deepsets"])
def test_the_pool_path_gives_identical_codes(pooling: str) -> None:
  """**The property that makes the optimisation safe.**

  The trunk is applied per image and shares no state across the set, so gathering after it is the
  same computation as gathering before it.  Asserted rather than assumed.
  """
  cond, ids, _ = shared_batch(batch=8, k=4, pool_size=5, seed=2)
  pool, index = dedupe_references(cond, ids)
  model = encoder(pooling)

  with jax.default_matmul_precision("float32"):
    naive = model(jnp.asarray(cond))
    shared = model.encode_pool(jnp.asarray(pool), jnp.asarray(index))
  np.testing.assert_allclose(np.asarray(naive), np.asarray(shared), rtol=1e-4, atol=1e-4)


def test_the_pool_path_respects_the_mask() -> None:
  cond, ids, _ = shared_batch(batch=8, k=4, pool_size=4, seed=5)
  mask = np.ones((8, 4), bool)
  mask[:, 3] = False
  ids = ids.copy()
  ids[~mask] = -1

  pool, index = dedupe_references(cond, ids, mask)
  model = encoder()

  naive = model(jnp.asarray(cond), jnp.asarray(mask))
  shared = model.encode_pool(jnp.asarray(pool), jnp.asarray(index), jnp.asarray(mask))
  np.testing.assert_allclose(np.asarray(naive), np.asarray(shared), rtol=1e-5, atol=1e-5)


def test_the_trunk_runs_once_per_pool_entry_not_once_per_slot() -> None:
  """**The saving, measured.**

  Counted at the trunk rather than timed, because a wall-clock comparison on a 16px fixture would
  be dominated by dispatch overhead and would not show the asymptotic difference that matters at
  a real batch size.
  """
  cond, ids, _ = shared_batch(batch=32, k=4, pool_size=5, seed=7)
  pool, index = dedupe_references(cond, ids)
  model = encoder()

  seen: list[int] = []
  original = model.encode_one

  def counting(x):
    seen.append(int(x.shape[0]))
    return original(x)

  model.encode_one = counting
  model(jnp.asarray(cond))
  naive_images = seen.pop()

  model.encode_pool(jnp.asarray(pool), jnp.asarray(index))
  pooled_images = seen.pop()

  assert naive_images == 32 * 4, "the naive path should encode every slot"
  assert pooled_images == len(pool) <= 5
  assert pooled_images < naive_images / 20


def test_the_pool_path_validates_its_shapes() -> None:
  model = encoder()
  with pytest.raises(ValueError, match=r"\(P, H, W, C\) pool"):
    model.encode_pool(jnp.zeros((2, 4, RESOLUTION, RESOLUTION, 1)), jnp.zeros((2, 4), int))
  with pytest.raises(ValueError, match=r"\(B, K\) index"):
    model.encode_pool(jnp.zeros((5, RESOLUTION, RESOLUTION, 1)), jnp.zeros((2,), int))


# --------------------------------------------------------------------------- through the pipeline


def collated(share_pool: bool, k: int = 3, batch: int = 6):
  """Run the real collate function over examples that share a reference pool."""
  from csc.data.transforms import StackIntoBatch

  rng = np.random.default_rng(11)
  pool = rng.normal(size=(4, RESOLUTION, RESOLUTION, 1)).astype(np.float32)
  ids = rng.integers(0, 4, size=(batch, k))

  examples = [
    {
      "x": rng.normal(size=(RESOLUTION, RESOLUTION, 1)).astype(np.float32),
      "y": np.int32(i % 15),
      "y_modes": np.zeros(4, np.int8),
      "log_cn2": np.float32(-9.0),
      "cond": pool[ids[i]],
      "cond_mask": np.ones(k, bool),
      "cond_realization_ids": ids[i],
      "shard_id": np.int32(0),
      "realization_id": np.int32(i),
    }
    for i in range(batch)
  ]
  return StackIntoBatch(share_pool=share_pool)(examples)


def test_the_collate_step_emits_a_pool_when_asked() -> None:
  batch = collated(share_pool=True)
  assert batch.cond_pool is not None
  assert batch.cond_index is not None
  assert batch.cond_pool.shape[0] <= 4
  np.testing.assert_allclose(batch.cond_pool[batch.cond_index], batch.cond)


def test_the_collate_step_leaves_it_alone_by_default() -> None:
  """Off unless the config asks: on ``same_realization`` there is nothing to share."""
  batch = collated(share_pool=False)
  assert batch.cond_pool is None and batch.cond_index is None
  assert batch.cond is not None


def test_a_model_gives_the_same_logits_either_way() -> None:
  """**The end-to-end equivalence.**

  A batch carrying a pool and the same batch carrying only the expanded references must produce
  identical logits, or the optimisation has quietly become a second model.
  """
  import dataclasses

  from csc.configs.model import ConditioningConfig
  from csc.models.build import build_model, config_class

  with_pool = collated(share_pool=True)
  without = dataclasses.replace(with_pool, cond_pool=None, cond_index=None)

  config = config_class("cnn")(
    channels=(4, 8),
    mlp_hidden=(8,),
    conditioning=ConditioningConfig(
      mechanism="film",
      k_max=3,
      scope="same_cn2",
      embed_dim=8,
      encoder_channels=(4, 8),
      init_scale=0.05,
      share_pool_within_batch=True,
    ),
  )
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()

  pooled = model(
    jnp.asarray(with_pool.x),
    cond=jnp.asarray(with_pool.cond),
    cond_mask=jnp.asarray(with_pool.cond_mask),
    cond_pool=jnp.asarray(with_pool.cond_pool),
    cond_index=jnp.asarray(with_pool.cond_index),
  ).logits
  naive = model(
    jnp.asarray(without.x),
    cond=jnp.asarray(without.cond),
    cond_mask=jnp.asarray(without.cond_mask),
  ).logits
  np.testing.assert_allclose(np.asarray(pooled), np.asarray(naive), rtol=1e-5, atol=1e-5)
