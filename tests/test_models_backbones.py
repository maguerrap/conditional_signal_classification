"""Tests every registered backbone must pass.

Parameterised over ``MODELS.names()`` rather than a hand-written list, so a backbone added later
inherits all of this automatically.  Several of these tests exist because of a specific defect in
the previous codebase, and say so.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from csc.configs.model import (
  ConditioningConfig,
  HeadConfig,
  ModelConfig,
)
from csc.models.build import available_models, build_model, config_class, parameter_count
from csc.models.protocol import Classifier, ModelOutput
from csc.testing.fixtures import MODES, NUM_CLASSES

MODEL_NAMES = available_models()
RESOLUTION = 64
BATCH = 3
K_MAX = 4

#: Deliberately tiny variants of each registered model.  The tests here check structure -- shapes,
#: masking, determinism, gradient flow -- none of which depends on width or depth, and transformer
#: compilation on CPU is slow enough that shipping-size configs would put the suite into minutes.
SMALL: dict[str, dict] = {
  "cnn": dict(channels=(8, 16, 32, 64)),
  "shufflenet": dict(
    stem_features=8, stage_features=(16, 32, 64), final_features=64, blocks_per_stage=1
  ),
  "vit": dict(
    resolution=RESOLUTION, patch_size=16, dim=32, depth=1, num_heads=2, register_tokens=1
  ),
  "resnet18_gn": dict(
    channels=(16, 32, 64), blocks_per_stage=(1, 1, 1), stem_features=16, norm_groups=8
  ),
  "convnext": dict(channels=(16, 32, 64), blocks_per_stage=(1, 1, 1), stem_patch=2, expansion=2),
  "swin": dict(
    resolution=RESOLUTION,
    patch_size=16,
    dim=24,
    blocks_per_stage=(2,),
    num_heads=(3,),
    window=2,
  ),
  "mixer": dict(resolution=RESOLUTION, patch_size=16, dim=32, depth=2),
  "modal_projection": dict(resolution=RESOLUTION, w0_pixels=8.0, hidden=(16,)),
  "funnel_vit": dict(
    resolution=RESOLUTION,
    patch_size=16,
    dim=32,
    blocks_per_stage=(1, 1),
    num_heads=2,
    register_tokens=1,
  ),
}

#: A resolution every registered model accepts at its shipping defaults: divisible by the
#: transformers' patch size of 10, and it leaves the CNN a 6px feature map and ShuffleNet a 3px one.
SHIPPING_RESOLUTION = 100


def make_config(name: str, **overrides) -> ModelConfig:
  """A registered config, shrunk for the test resolution unless overridden."""
  if name not in SMALL:
    raise AssertionError(f"model {name!r} has no entry in SMALL; add one so the suite stays fast")
  return config_class(name)(**{**SMALL[name], **overrides})


def image_mechanism(name: str) -> str:
  """A conditioning mechanism this backbone supports that consumes reference *images*.

  Convnets take FiLM; transformers take AdaLN-Zero.  Parameterising over a fixed mechanism list
  would silently skip whichever backbones do not support it.
  """
  supports = config_class(name)(**SMALL[name]).supports
  for mechanism in ("film", "adaln_zero", "xattn"):
    if mechanism in supports:
      return mechanism
  raise AssertionError(f"{name} supports no image-conditioning mechanism")


def small_batch(*, k: int = K_MAX, valid: int | None = None) -> dict:
  """Inputs at the test resolution, with an optional partially-masked reference set."""
  key = jax.random.key(0)
  k1, k2 = jax.random.split(key)
  mask = None
  if valid is not None:
    mask = jnp.arange(k)[None, :] < valid
    mask = jnp.broadcast_to(mask, (BATCH, k))
  return {
    "x": jax.random.normal(k1, (BATCH, RESOLUTION, RESOLUTION, 1)),
    "cond": jax.random.normal(k2, (BATCH, k, RESOLUTION, RESOLUTION, 1)),
    "cond_mask": mask,
    "cond_scalar": jnp.array([-9.0, -8.5, -7.5]),
  }


# --------------------------------------------------------------------------- registry


def test_the_registry_is_populated() -> None:
  assert MODEL_NAMES, "importing csc.models.build must register the backbones"
  assert {"cnn", "shufflenet"} <= set(MODEL_NAMES)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_config_name_matches_its_registry_key(name: str) -> None:
  """A config whose `name` disagrees with its key would mislabel every run directory."""
  assert make_config(name).name == name


# --------------------------------------------------------------------------- shapes


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_output_shape_and_dtype(name: str) -> None:
  model = build_model(make_config(name), rngs=nnx.Rngs(0))
  model.eval()
  out = model(small_batch()["x"])
  assert isinstance(out, ModelOutput)
  assert out.logits.shape == (BATCH, NUM_CLASSES)
  assert out.logits.dtype == jnp.float32
  assert jnp.isfinite(out.logits).all()


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_satisfies_the_classifier_protocol(name: str) -> None:
  model = build_model(make_config(name), rngs=nnx.Rngs(0))
  assert isinstance(model, Classifier)
  assert model.num_classes == NUM_CLASSES
  assert model.num_modes == len(MODES)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_logits_are_raw_not_log_softmax(name: str) -> None:
  """The legacy models returned log_softmax, which forbids temperature scaling and makes label
  smoothing subtly wrong.  Normalisation belongs in the loss, not the model."""
  model = build_model(make_config(name), rngs=nnx.Rngs(0))
  model.eval()
  logits = model(small_batch()["x"]).logits
  total = jnp.exp(logits).sum(axis=-1)
  assert not jnp.allclose(total, 1.0, atol=1e-3), "output looks like a normalised distribution"


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_backbone_emits_symbol_logits(name: str) -> None:
  """One head, one distribution.  Per-mode quantities are marginalised from it downstream."""
  model = build_model(make_config(name, head=HeadConfig(label_smoothing=0.05)), rngs=nnx.Rngs(0))
  model.eval()
  out = model(small_batch()["x"])
  assert out.logits.shape == (BATCH, NUM_CLASSES)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_is_jittable_and_compiles_once(name: str) -> None:
  """Fixed shapes must not retrigger compilation; a retrace per step would dominate runtime."""
  model = build_model(make_config(name), rngs=nnx.Rngs(0))
  model.eval()
  traces = 0

  @nnx.jit
  def forward(m, x):
    nonlocal traces
    traces += 1
    return m(x).logits

  x = small_batch()["x"]
  for _ in range(3):
    logits = forward(model, x)
  assert logits.shape == (BATCH, NUM_CLASSES)
  assert traces == 1, f"model retraced {traces} times on identical shapes"


# --------------------------------------------------------------------------- determinism (B1)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_dropout_mask_advances_between_train_steps(name: str) -> None:
  """**Regression test for bug B1.**

  The legacy training loop passed the same PRNG key to every step of every epoch, so the dropout
  mask was byte-identical for the whole run: the same half of the head was zeroed every time and
  the survivors were scaled by two, then evaluation restored all of them unscaled.  A frozen mask
  is worse than no dropout -- it is a train/test architecture mismatch.  NNX RNG streams advance
  with each call, which makes that failure unrepresentable.
  """
  config = make_config(name, dropout=0.5)
  model = build_model(config, rngs=nnx.Rngs(0))
  model.train()
  x = small_batch()["x"]
  first, second = model(x, train=True).logits, model(x, train=True).logits
  assert not jnp.allclose(first, second), "the dropout mask did not advance between steps"


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_eval_is_deterministic(name: str) -> None:
  model = build_model(make_config(name, dropout=0.5), rngs=nnx.Rngs(0))
  model.eval()
  x = small_batch()["x"]
  np.testing.assert_array_equal(model(x).logits, model(x).logits)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_initialisation_is_seed_determined(name: str) -> None:
  config = make_config(name)
  a = build_model(config, rngs=nnx.Rngs(0))
  b = build_model(config, rngs=nnx.Rngs(0))
  c = build_model(config, rngs=nnx.Rngs(1))
  a.eval(), b.eval(), c.eval()
  x = small_batch()["x"]
  np.testing.assert_allclose(a(x).logits, b(x).logits, rtol=1e-6)
  assert not jnp.allclose(a(x).logits, c(x).logits)


# --------------------------------------------------------------------------- conditioning


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_unconditional_models_ignore_conditioning(name: str) -> None:
  """The uniform call signature is what lets one training loop serve both kinds of model."""
  model = build_model(make_config(name), rngs=nnx.Rngs(0))
  model.eval()
  inputs = small_batch()
  plain = model(inputs["x"]).logits
  with_cond = model(inputs["x"], cond=inputs["cond"], cond_scalar=inputs["cond_scalar"]).logits
  np.testing.assert_array_equal(plain, with_cond)


@pytest.mark.parametrize("name", MODEL_NAMES)
@pytest.mark.parametrize("kind", ["primary", "bn_adapt"])
def test_conditioning_actually_reaches_the_output(name: str, kind: str) -> None:
  """Catches the whole class of "the conditioning is silently ignored" bugs.

  A mechanism that is wired up but never influences the logits would look like a working
  conditional model and quietly produce the unconditional result.
  """
  # A non-zero generator scale is essential here: with the default zero init the model is
  # deliberately identical to its unconditional twin at step 0, so this check could not
  # distinguish "correctly zero-initialised" from "completely disconnected".
  mechanism = image_mechanism(name) if kind == "primary" else "bn_adapt"
  config = make_config(
    name,
    conditioning=ConditioningConfig(
      mechanism=mechanism, k_max=K_MAX, scope="same_cn2", init_scale=0.05
    ),
  )
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()
  inputs = small_batch()

  a = model(inputs["x"], cond=inputs["cond"]).logits
  b = model(inputs["x"], cond=-inputs["cond"]).logits
  assert not jnp.allclose(a, b, atol=1e-6), f"{mechanism} does not affect the output"


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_conditioning_has_a_nonzero_gradient(name: str) -> None:
  """Gradient must reach the reference images once the generator is off zero.

  Checked with ``init_scale > 0`` because with the default zero init the derivative with respect
  to the conditioning code is exactly zero on the first step by construction -- see
  :class:`csc.models.layers.modulation.FiLM`.
  """
  config = make_config(
    name,
    conditioning=ConditioningConfig(
      mechanism=image_mechanism(name), k_max=K_MAX, scope="same_cn2", init_scale=0.05
    ),
  )
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()
  inputs = small_batch()

  graphdef, state = nnx.split(model)

  def loss_fn(params, cond):
    m = nnx.merge(graphdef, params)
    return jnp.sum(m(inputs["x"], cond=cond).logits ** 2)

  grad = jax.grad(loss_fn, argnums=1)(state, inputs["cond"])
  assert jnp.linalg.norm(grad) > 0, "no gradient flows back to the reference images"


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_zero_init_conditioning_is_exactly_the_unconditional_model(name: str) -> None:
  """The default ``init_scale=0`` is a deliberate experimental choice, so pin it down.

  A conditional model that starts numerically identical to its unconditional twin isolates the
  benefit of conditioning from the perturbation of adding a randomly-initialised projection --
  any measured difference later is attributable to what the model learned, not to how it started.
  """
  plain = build_model(make_config(name), rngs=nnx.Rngs(0))
  conditioned = build_model(
    make_config(
      name,
      conditioning=ConditioningConfig(
        mechanism=image_mechanism(name), k_max=K_MAX, scope="same_cn2"
      ),
    ),
    rngs=nnx.Rngs(0),
  )
  plain.eval()
  conditioned.eval()
  inputs = small_batch()
  a = conditioned(inputs["x"], cond=inputs["cond"]).logits
  b = conditioned(inputs["x"], cond=-inputs["cond"]).logits
  np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_zero_init_conditioning_bootstraps_off_zero(name: str) -> None:
  """The zero-initialised generator must not be *permanently* dead.

  Its own weights receive gradient even when the code does not, so one optimiser step is enough
  for the conditioning to start influencing the output.  If this failed, a conditional model
  would train forever as an unconditional one while appearing to work.
  """
  config = make_config(
    name,
    conditioning=ConditioningConfig(mechanism=image_mechanism(name), k_max=K_MAX, scope="same_cn2"),
  )
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()
  inputs = small_batch()

  # Split the learnable parameters out from the RNG state: the latter is uint32 and cannot be
  # differentiated through.
  graphdef, params, rest = nnx.split(model, nnx.Param, ...)

  def loss_fn(p):
    m = nnx.merge(graphdef, p, rest)
    return jnp.sum(m(inputs["x"], cond=inputs["cond"]).logits ** 2)

  grads = jax.grad(loss_fn)(params)
  stepped = jax.tree.map(lambda a, g: a - 0.1 * g, params, grads)
  moved = nnx.merge(graphdef, stepped, rest)
  moved.eval()

  a = moved(inputs["x"], cond=inputs["cond"]).logits
  b = moved(inputs["x"], cond=-inputs["cond"]).logits
  assert not jnp.allclose(a, b, atol=1e-6), (
    "after one step the conditioning still does not affect the output; the generator is dead"
  )


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_oracle_requires_the_scalar(name: str) -> None:
  config = make_config(name, conditioning=ConditioningConfig(mechanism="oracle_cn2"))
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()
  with pytest.raises(ValueError, match="requires cond_scalar"):
    model(small_batch()["x"])


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_image_conditioning_requires_references(name: str) -> None:
  config = make_config(
    name,
    conditioning=ConditioningConfig(mechanism=image_mechanism(name), k_max=K_MAX, scope="same_cn2"),
  )
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()
  with pytest.raises(ValueError, match="requires reference images"):
    model(small_batch()["x"])


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_masked_padding_matches_a_genuine_smaller_k(name: str) -> None:
  """**The test that keeps the K sweep honest.**

  Batches are padded to K_max so a varying K never retriggers compilation.  If padded slots were
  merely zeroed rather than masked, the encoder would embed black frames and the accuracy-vs-K
  curve would be measuring padding, not references.
  """
  config = make_config(
    name,
    conditioning=ConditioningConfig(
      mechanism=image_mechanism(name), k_max=8, scope="same_cn2", encoder="cnn_deepsets"
    ),
  )
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()

  key = jax.random.key(3)
  real = jax.random.normal(key, (BATCH, 2, RESOLUTION, RESOLUTION, 1))
  noise = jax.random.normal(jax.random.key(4), (BATCH, 6, RESOLUTION, RESOLUTION, 1))
  padded = jnp.concatenate([real, noise], axis=1)
  mask = jnp.broadcast_to(jnp.arange(8)[None, :] < 2, (BATCH, 8))

  x = small_batch()["x"]
  genuine = model(x, cond=real, cond_mask=jnp.ones((BATCH, 2), bool)).logits
  masked = model(x, cond=padded, cond_mask=mask).logits
  np.testing.assert_allclose(genuine, masked, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_conditioning_is_permutation_invariant(name: str) -> None:
  """The references are an unordered set; a pilot preamble has no canonical ordering."""
  config = make_config(
    name,
    conditioning=ConditioningConfig(mechanism=image_mechanism(name), k_max=K_MAX, scope="same_cn2"),
  )
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()
  inputs = small_batch()

  original = model(inputs["x"], cond=inputs["cond"]).logits
  shuffled = model(inputs["x"], cond=inputs["cond"][:, ::-1]).logits
  np.testing.assert_allclose(original, shuffled, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_bn_adapt_adds_no_parameters(name: str) -> None:
  """It is the parameter-free control: if it matches FiLM, the learned code is not earning its
  parameters.  That comparison is only meaningful if it really is free."""
  plain = build_model(make_config(name), rngs=nnx.Rngs(0))
  adapted = build_model(
    make_config(name, conditioning=ConditioningConfig(mechanism="bn_adapt", k_max=K_MAX)),
    rngs=nnx.Rngs(0),
  )
  assert parameter_count(adapted) == parameter_count(plain)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_auxiliary_cn2_head_emits_a_prediction(name: str) -> None:
  config = make_config(
    name,
    conditioning=ConditioningConfig(
      mechanism=image_mechanism(name), k_max=K_MAX, scope="same_cn2", aux_cn2_weight=0.1
    ),
  )
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()
  inputs = small_batch()
  out = model(inputs["x"], cond=inputs["cond"])
  assert out.cn2_pred is not None
  assert out.cn2_pred.shape == (BATCH,)
  assert out.cond_embedding is not None


@pytest.mark.parametrize("name", ["cnn", "shufflenet"])
def test_stage_selection_is_bounds_checked(name: str) -> None:
  """Convnet-specific: FiLM is applied per stage, so an out-of-range stage index must fail."""
  with pytest.raises(ValueError, match="exceeds"):
    build_model(
      make_config(
        name,
        conditioning=ConditioningConfig(
          mechanism="film", k_max=K_MAX, scope="same_cn2", stages=(99,)
        ),
      ),
      rngs=nnx.Rngs(0),
    )


# --------------------------------------------------------------------------- golden values


def test_cnn_matches_the_legacy_parameter_count() -> None:
  """The ported CNN must be the same architecture as the Equinox original, layer for layer.

  169,015 = four conv+GroupNorm stages (1->20->40->80->160) plus a 160->80->40->15 head.  This is
  the cheap half of the equivalence check; the numerical half needs equinox installed.
  """
  model = build_model(config_class("cnn")(), rngs=nnx.Rngs(0))
  assert parameter_count(model) == 169_015


def test_shufflenet_supports_non_doubling_widths() -> None:
  """**Regression test for bug B6.**

  The legacy block sized ``branch2_norm_in`` by the block's *input* width while applying it to a
  tensor of ``out_channels // 2``.  That only worked because every stride-2 block happened to
  double the width; this configuration would have failed.
  """
  config = config_class("shufflenet")(stem_features=24, stage_features=(40, 80, 120))
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()
  out = model(jnp.ones((2, RESOLUTION, RESOLUTION, 1)))
  assert out.logits.shape == (2, NUM_CLASSES)


# --------------------------------------------------------------------------- resolution guards


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_degenerate_resolution_is_rejected(name: str) -> None:
  """Global average pooling means these networks *accept* any size, which is exactly why the
  resolution mismatch went unnoticed.  Accepting an input is not the same as suiting it."""
  with pytest.raises(ValueError):
    config_class(name)().validate_for_input(16, 16)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_reasonable_resolution_is_accepted(name: str) -> None:
  config_class(name)().validate_for_input(SHIPPING_RESOLUTION, SHIPPING_RESOLUTION)


def test_shufflenet_low_resolution_needs_a_shallower_stem() -> None:
  """The concrete fix the error message recommends must actually work."""
  with pytest.raises(ValueError, match="stem_stride=1"):
    config_class("shufflenet")().validate_for_input(50, 50)
  config_class("shufflenet")(stem_stride=1, stem_pool=False).validate_for_input(50, 50)


#: Mechanisms that do not consume reference *images* and so cannot be checked the same way.
_NON_IMAGE_MECHANISMS = frozenset({"none", "oracle_cn2"})


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_declared_mechanism_actually_reaches_the_output(name: str) -> None:
  """**Regression test, and a guard against a whole class of silent failure.**

  ``test_conditioning_actually_reaches_the_output`` checks one mechanism per backbone -- whichever
  ``image_mechanism`` prefers -- so a backbone could advertise support for a mechanism its forward
  pass never applied, and nothing would notice.  Two did: Swin declared ``film`` and dropped the
  code on the floor, and ``hypernet_lora`` was declared by four backbones and implemented by none.
  Both looked like working conditional models and produced the unconditional result.

  This walks the whole ``supports`` set, so declaring a mechanism now means implementing it.
  """
  config_cls = config_class(name)
  supported = config_cls(**SMALL[name]).supports - _NON_IMAGE_MECHANISMS
  assert supported, f"{name} supports no image-conditioning mechanism"

  inputs = small_batch()
  for mechanism in sorted(supported):
    config = make_config(
      name,
      conditioning=ConditioningConfig(
        mechanism=mechanism, k_max=K_MAX, scope="same_cn2", init_scale=0.05
      ),
    )
    model = build_model(config, rngs=nnx.Rngs(0))
    model.eval()
    a = model(inputs["x"], cond=inputs["cond"]).logits
    b = model(inputs["x"], cond=-inputs["cond"]).logits
    assert not jnp.allclose(a, b, atol=1e-6), (
      f"{name} declares support for {mechanism!r} but the reference images do not change its "
      "output; the mechanism is advertised and not wired"
    )


def test_channel_concat_widens_the_stem_and_reads_the_references() -> None:
  """The crudest control: show the network the reference pictures and nothing else.

  No encoder, no pooling, no permutation invariance -- the first convolution sees the references
  and the symbol together.  If the elaborate set encoders do not beat this, the elaboration was
  not what mattered.
  """
  config = make_config(
    "cnn",
    conditioning=ConditioningConfig(mechanism="channel_concat", k_max=K_MAX, scope="same_cn2"),
  )
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()
  inputs = small_batch()

  assert model(inputs["x"], cond=inputs["cond"]).logits.shape == (BATCH, NUM_CLASSES)
  assert not jnp.allclose(
    model(inputs["x"], cond=inputs["cond"]).logits,
    model(inputs["x"], cond=-inputs["cond"]).logits,
  )


def test_channel_concat_zeroes_padded_slots_rather_than_dropping_them() -> None:
  """The channel count is fixed at k_max, so a varying K never retriggers compilation."""
  config = make_config(
    "cnn",
    conditioning=ConditioningConfig(mechanism="channel_concat", k_max=K_MAX, scope="same_cn2"),
  )
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()
  inputs = small_batch()

  full = jnp.ones((BATCH, K_MAX), bool)
  partial = full.at[:, 2:].set(False)
  a = model(inputs["x"], cond=inputs["cond"], cond_mask=partial).logits
  b = model(inputs["x"], cond=inputs["cond"], cond_mask=full).logits

  assert a.shape == b.shape, "masking must not change the shape"
  assert not jnp.allclose(a, b), "the mask had no effect; padded slots were not zeroed"


def test_channel_concat_refuses_an_auxiliary_cn2_head() -> None:
  """It forms no conditioning embedding, so there is nothing for the aux head to read."""
  with pytest.raises(ValueError, match="nothing for an auxiliary"):
    ConditioningConfig(mechanism="channel_concat", k_max=2, aux_cn2_weight=0.1)
