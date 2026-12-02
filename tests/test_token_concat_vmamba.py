"""Correctness tests for VMamba ``token_concat`` (width tiling); see ``docs/TOKEN_CONCAT.md``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from csc.configs.model import ConditioningConfig
from csc.models.backbones.vmamba import VMamba, VMambaConfig

B, K, RES, DIM, NUM_MODES = 2, 4, 20, 16, 4


def _config(mechanism: str = "token_concat") -> VMambaConfig:
  conditioning = (
    ConditioningConfig(
      mechanism=mechanism,
      scope="same_realization",
      k_max=K,
      pilot_char_type="index",
      num_modes=NUM_MODES,
    )
    if mechanism != "none"
    else ConditioningConfig()
  )
  return VMambaConfig(
    resolution=RES,
    patch_size=5,
    dim=DIM,
    d_state=4,
    depth=2,
    mlp_hidden=(32, 16),
    dropout=0.0,
    conditioning=conditioning,
  )


def _model(mechanism: str = "token_concat", seed: int = 0) -> VMamba:
  model = _config(mechanism).build(rngs=nnx.Rngs(seed))
  model.eval()
  # The modality vector is zero-initialised; perturb it so tests exercise its path too.
  if model.modality is not None:
    model.modality[...] = 0.1 * jax.random.normal(jax.random.key(99), (DIM,))
  return model


def _inputs():
  x = jax.random.normal(jax.random.key(1), (B, RES, RES, 1))
  cond = jax.random.normal(jax.random.key(2), (B, K, RES, RES, 1))
  chars = jnp.array([[0, 1, 2, -1], [3, 2, -1, -1]], dtype=jnp.int32)
  mask = jnp.array([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=bool)
  return x, cond, chars, mask


def _logits(model, x, cond, chars, mask):
  return np.asarray(model(x, cond=cond, cond_chars=chars, cond_mask=mask).logits)


def _param_paths(model) -> dict[str, tuple[int, ...]]:
  flat = nnx.to_flat_state(nnx.state(model, nnx.Param))
  return {"/".join(str(p) for p in path): tuple(np.shape(v.get_value())) for path, v in flat}


def test_runs_and_returns_logits() -> None:
  model = _model()
  x, cond, chars, mask = _inputs()
  logits = _logits(model, x, cond, chars, mask)
  assert logits.shape == (B, 15)
  assert np.isfinite(logits).all()
  # dict packaging works too
  out = model(x, cond={"cond": cond, "cond_chars": chars, "cond_mask": mask})
  np.testing.assert_allclose(np.asarray(out.logits), logits, rtol=1e-6, atol=1e-6)


def test_valid_pilot_content_matters() -> None:
  model = _model()
  x, cond, chars, mask = _inputs()
  base = _logits(model, x, cond, chars, mask)
  changed = cond.at[:, 0].set(jax.random.normal(jax.random.key(7), cond[:, 0].shape))
  assert np.abs(_logits(model, x, changed, chars, mask) - base).max() > 1e-4


def test_masked_pilot_content_does_not_matter() -> None:
  model = _model()
  x, cond, chars, mask = _inputs()
  base = _logits(model, x, cond, chars, mask)
  junk = jax.random.normal(jax.random.key(8), cond.shape) * 10.0 + 3.0
  keep = mask[:, :, None, None, None]
  changed = jnp.where(keep, cond, junk)
  np.testing.assert_allclose(_logits(model, x, changed, chars, mask), base, rtol=1e-5, atol=1e-5)
  # The label of a masked slot is irrelevant as well.
  chars2 = jnp.where(mask, chars, 1)
  np.testing.assert_allclose(_logits(model, x, cond, chars2, mask), base, rtol=1e-5, atol=1e-5)


def test_labels_matter() -> None:
  model = _model()
  x, cond, chars, mask = _inputs()
  base = _logits(model, x, cond, chars, mask)
  chars2 = chars.at[:, 0].set(jnp.array([2, 1]))
  assert np.abs(_logits(model, x, cond, chars2, mask) - base).max() > 1e-4


def test_only_modality_and_label_params_are_added() -> None:
  plain = _param_paths(_model("none"))
  tok = _param_paths(_model("token_concat"))
  extra = {k: v for k, v in tok.items() if k not in plain}
  assert set(plain) <= set(tok)
  assert all(plain[k] == tok[k] for k in plain)  # same stem, same blocks, same head
  assert extra == {"modality": (DIM,), "char_embed/embedding": (NUM_MODES + 1, DIM)}
  assert not any(k.startswith("encoder") for k in tok)


def test_other_mechanisms_have_no_token_params() -> None:
  for mech in ("none", "adaln_zero", "channel_concat"):
    paths = _param_paths(_model(mech))
    assert not any(k.startswith(("modality", "char_embed")) for k in paths)


def test_width_tiling_layout_and_rezero() -> None:
  signal = jnp.ones((1, 2, 3, 1))
  pilots = jnp.arange(1, 1 + 2).reshape(1, 2, 1, 1, 1) * 10.0 * jnp.ones((1, 2, 2, 3, 1))
  tiled = VMamba._tile_width(signal, pilots)
  assert tiled.shape == (1, 2, 9, 1)
  np.testing.assert_array_equal(np.asarray(tiled[0, 0, :, 0]), [1, 1, 1, 10, 10, 10, 20, 20, 20])
  zeroed = VMamba._rezero_masked(tiled, jnp.array([[1.0, 0.0]]), 3)
  np.testing.assert_array_equal(np.asarray(zeroed[0, 1, :, 0]), [1, 1, 1, 10, 10, 10, 0, 0, 0])


def test_pooling_uses_signal_block_only(monkeypatch) -> None:
  import csc.models.backbones.vmamba as vm

  seen = {}

  def spy(h):
    seen["shape"] = h.shape
    return jnp.mean(h, axis=(1, 2))

  monkeypatch.setattr(vm, "global_average_pool", spy)
  model = _model()
  _logits(model, *_inputs())
  assert seen["shape"] == (B, RES // 5, RES // 5, DIM)


def test_requires_reference_images() -> None:
  model = _model()
  with pytest.raises(ValueError, match="requires reference images"):
    model(jnp.zeros((B, RES, RES, 1)))


def test_pilot_and_signal_tokens_share_positional_code() -> None:
  """With zero inputs and zeroed modality/label tables, the tiled map is pure position code."""
  model = _model()
  model.modality[...] = jnp.zeros((DIM,))
  model.char_embed.embedding[...] = jnp.zeros_like(model.char_embed.embedding[...])
  x = jnp.zeros((B, RES, RES, 1))
  cond = jnp.zeros((B, K, RES, RES, 1))
  chars = jnp.zeros((B, K), jnp.int32)
  signal = model._add_positional(model.patch_embed(x))
  pilots, _ = model._pilot_blocks(cond, None, chars)
  tiled = np.asarray(model._tile_width(signal, pilots))
  g = RES // 5
  for k in range(1, K + 1):
    np.testing.assert_allclose(tiled[:, :, k * g : (k + 1) * g], tiled[:, :, :g], atol=1e-6)
  block = tiled[0, :, :g].reshape(g * g, DIM)
  # Distinct locations get distinct codes (beyond the constant conv bias).
  dists = np.linalg.norm(block[:, None] - block[None], axis=-1)
  assert (dists + np.eye(g * g) > 1e-3).all()


def test_positional_code_adds_no_state() -> None:
  plain = nnx.to_flat_state(nnx.state(_model("none")))
  tok = nnx.to_flat_state(nnx.state(_model("token_concat")))
  assert len(tok) - len(plain) == 2  # modality + char_embed only
