"""Correctness tests for Swin ``token_concat`` (window-joint attention).

See ``docs/TOKEN_CONCAT.md`` section 3.  Each pilot is carried as its own grid, windowed and
shifted exactly like the signal, and every window attends over ``(1 + K) * M^2`` tokens.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from csc.configs.model import ConditioningConfig
from csc.models.backbones.swin import SwinBlock, SwinConfig
from csc.models.build import parameter_count

RES, BATCH, K, NUM_MODES, DIM = 32, 2, 4, 4, 24


def swin(**overrides) -> SwinConfig:
  # 32px / patch 4 = 8x8 grid, window 2 -> 4x4 windows; one merge -> 4x4 grid, still tiled.
  # Two blocks per stage, so the second (shifted) block of each stage is exercised.
  base = dict(
    resolution=RES,
    patch_size=4,
    dim=DIM,
    blocks_per_stage=(2, 2),
    num_heads=(2, 4),
    window=2,
  )
  return SwinConfig(**{**base, **overrides})


def token_concat(**overrides) -> ConditioningConfig:
  base = dict(
    mechanism="token_concat",
    k_max=K,
    scope="same_realization",
    pilot_char_type="index",
    num_modes=NUM_MODES,
  )
  return ConditioningConfig(**{**base, **overrides})


def build(**cond_overrides):
  model = swin(conditioning=token_concat(**cond_overrides)).build(rngs=nnx.Rngs(0))
  model.eval()
  return model


def batch(valid: int = K) -> dict:
  keys = jax.random.split(jax.random.key(0), 3)
  return {
    "x": jax.random.normal(keys[0], (BATCH, RES, RES, 1)),
    "cond": jax.random.normal(keys[1], (BATCH, K, RES, RES, 1)),
    "cond_chars": jnp.tile(jnp.arange(K)[None] % NUM_MODES, (BATCH, 1)),
    "cond_mask": jnp.broadcast_to(jnp.arange(K)[None] < valid, (BATCH, K)),
  }


def _with_chars_masked(data: dict) -> dict:
  """Padding slots carry the -1 label, as the data pipeline produces."""
  chars = jnp.where(data["cond_mask"], data["cond_chars"], -1)
  return {**data, "cond_chars": chars}


def test_runs_and_returns_logits() -> None:
  model = build()
  out = model(**batch())
  assert out.logits.shape == (BATCH, 15)
  assert jnp.isfinite(out.logits).all()
  assert out.cond_embedding is None, "token_concat forms no pooled code"


def test_dict_packed_conditioning_runs() -> None:
  model = build()
  data = batch(valid=2)
  packed = {k: data[k] for k in ("cond", "cond_chars", "cond_mask")}
  a = model(data["x"], cond=packed).logits
  b = model(**data).logits
  np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


def test_valid_pilot_content_matters() -> None:
  model = build()
  data = batch(valid=2)
  a = model(**data).logits
  b = model(**{**data, "cond": data["cond"].at[:, 0].multiply(-3.0)}).logits
  assert not jnp.allclose(a, b, atol=1e-5)


def test_masked_pilot_content_does_not_matter() -> None:
  model = build()
  data = _with_chars_masked(batch(valid=2))
  real = data["cond"][:, :2]
  junk_a = jnp.concatenate([real, jnp.zeros_like(data["cond"][:, 2:])], axis=1)
  junk_b = jnp.concatenate([real, 100.0 * jnp.ones_like(data["cond"][:, 2:])], axis=1)
  a = model(**{**data, "cond": junk_a}).logits
  b = model(**{**data, "cond": junk_b}).logits
  np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
  # Labels of padded slots are equally irrelevant.
  c = model(**{**data, "cond": junk_b, "cond_chars": data["cond_chars"].at[:, 2:].set(1)}).logits
  np.testing.assert_allclose(a, c, rtol=1e-5, atol=1e-5)


def test_all_masked_matches_no_pilot_content() -> None:
  """With every slot padded, the output must not depend on pilot content at all."""
  model = build()
  data = _with_chars_masked(batch(valid=0))
  a = model(**data).logits
  b = model(**{**data, "cond": 50.0 + data["cond"] ** 2}).logits
  np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)


def test_valid_pilot_labels_matter() -> None:
  model = build()
  data = batch(valid=2)
  a = model(**data).logits
  b = model(**{**data, "cond_chars": data["cond_chars"].at[:, 0].set(3)}).logits
  assert not jnp.allclose(a, b, atol=1e-5)


def test_pooled_features_match_the_plain_model() -> None:
  """Only signal tokens are pooled: the head sees the plain model's feature width."""
  plain = swin().build(rngs=nnx.Rngs(0))
  model = build()
  assert model.norm.scale[...].shape == plain.norm.scale[...].shape
  assert model.head is not None


def test_only_modality_and_label_embedding_are_new() -> None:
  plain = swin().build(rngs=nnx.Rngs(0))
  model = build()
  extra = parameter_count(model) - parameter_count(plain)
  assert extra == DIM + (NUM_MODES + 1) * DIM
  assert model.patch.kernel[...].shape == plain.patch.kernel[...].shape
  # Modality starts at zero.
  np.testing.assert_array_equal(model.modality[...], 0.0)

  no_labels = build(pilot_char_type="none")
  assert parameter_count(no_labels) - parameter_count(plain) == DIM


def test_no_pooled_set_encoder_is_built() -> None:
  model = build()
  assert model.encoder is None
  state = nnx.state(model, nnx.Param)
  paths = ["/".join(str(p) for p in path) for path, _ in nnx.to_flat_state(state)]
  assert not any(path.startswith("encoder") for path in paths)


def test_shifted_window_path_is_used() -> None:
  model = build()
  shifts = [block.shift for stage in model.stages for block in stage]
  assert any(shifts) and not all(shifts)


def test_joint_block_preserves_alignment_and_masks_keys() -> None:
  """Directly test SwinBlock.joint with a shift: shapes round-trip and padded pilots are inert."""
  block = SwinBlock(
    DIM,
    num_heads=2,
    window=2,
    shift=1,
    mlp_ratio=2.0,
    dropout=0.0,
    mode="none",
    cond_dim=None,
    init_scale=0.0,
    rngs=nnx.Rngs(0),
  )
  keys = jax.random.split(jax.random.key(1), 2)
  x = jax.random.normal(keys[0], (BATCH, 8, 8, DIM))
  pilots = jax.random.normal(keys[1], (BATCH, K, 8, 8, DIM))
  valid = jnp.array([[True, True, False, False]] * BATCH)

  y, p = block.joint(x, pilots, valid, train=False)
  assert y.shape == x.shape and p.shape == pilots.shape

  y2, p2 = block.joint(x, pilots.at[:, 2:].set(7.0), valid, train=False)
  np.testing.assert_allclose(y, y2, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(p[:, :2], p2[:, :2], rtol=1e-5, atol=1e-5)

  # Locality: perturbing a pilot only at one pixel changes the signal only in the windows that
  # contain it (shifted grid), never the far side of the map.
  y3, _ = block.joint(x, pilots.at[:, 0, 4, 4].add(10.0), valid, train=False)
  changed = jnp.abs(y3 - y).max(axis=(0, 3)) > 1e-6
  # Shift 1 with window 2: pixel (4,4) is in shifted window rows/cols {3,4} -> pixels 3..4.
  expected = jnp.zeros((8, 8), bool).at[3:5, 3:5].set(True)
  np.testing.assert_array_equal(changed, expected)


def test_other_mechanisms_unchanged() -> None:
  """No token_concat attributes leak into other mechanisms' parameter trees."""
  plain = swin().build(rngs=nnx.Rngs(0))
  assert plain.modality is None and plain.char_embed is None
  adaln = swin(
    conditioning=ConditioningConfig(mechanism="adaln_zero", k_max=K, scope="same_cn2")
  ).build(rngs=nnx.Rngs(0))
  assert adaln.encoder is not None and adaln.modality is None


def _capture_first_block_inputs(monkeypatch, method: str) -> list:
  """Record the arguments of the first call to ``SwinBlock.<method>``."""
  seen: list = []
  original = getattr(SwinBlock, method)

  def spy(self, *args, **kwargs):
    if not seen:
      seen.append(args)
    return original(self, *args, **kwargs)

  monkeypatch.setattr(SwinBlock, method, spy)
  return seen


def test_fixed_position_code_is_shared_by_signal_and_pilots(monkeypatch) -> None:
  """With all-zero images and zeroed modality/label tables, the stage-0 signal token and every
  pilot token at the same location are equal (same position code), and differ across locations.
  The code is fixed: it adds no parameters (covered by the parameter-count test)."""
  model = build()
  model.char_embed.embedding[...] = jnp.zeros_like(model.char_embed.embedding[...])
  model.modality[...] = jnp.zeros_like(model.modality[...])
  seen = _capture_first_block_inputs(monkeypatch, "joint")

  data = batch(valid=K)
  model(
    jnp.zeros_like(data["x"]),
    cond=jnp.zeros_like(data["cond"]),
    cond_chars=data["cond_chars"],
    cond_mask=data["cond_mask"],
  )
  x, pilots = seen[0][0], seen[0][1]
  assert pilots.shape[:2] == (BATCH, K) and pilots.shape[2:] == x.shape[1:]
  for k in range(K):
    np.testing.assert_allclose(pilots[:, k], x, rtol=1e-6, atol=1e-6)
  flat = x[0].reshape(-1, x.shape[-1])
  distances = jnp.linalg.norm(flat[:, None] - flat[None], axis=-1)
  off_diagonal = distances + jnp.eye(flat.shape[0]) * 1e9
  assert off_diagonal.min() > 1e-3, "every location must get a distinct position code"


def test_plain_swin_tokenization_has_no_position_code(monkeypatch) -> None:
  """The fixed code is token_concat-only: the other Swin arms keep position-free tokens."""
  plain = swin().build(rngs=nnx.Rngs(0))
  plain.eval()
  seen = _capture_first_block_inputs(monkeypatch, "__call__")
  plain(jnp.zeros((BATCH, RES, RES, 1)))
  x = seen[0][0]
  np.testing.assert_allclose(x, jnp.broadcast_to(x[:, :1, :1], x.shape), atol=1e-6)
