# Adding a backbone

A new backbone is one file plus one line. The parameterised suite then applies about thirty tests
to it automatically — shapes, masking, determinism, gradient flow, resolution guards, and every
conditioning mechanism it claims to support.

## The four pieces

```python
@MODELS.register("my_net")
@dataclasses.dataclass(frozen=True, kw_only=True)
class MyNetConfig(ModelConfig):
  """What it is, and why it is worth comparing against the others."""

  channels: tuple[int, ...] = (32, 64, 128)
  in_channels: int = 1
  dropout: float = 0.0

  @property
  def name(self) -> str:
    return "my_net"

  @property
  def supports(self) -> frozenset[str]:
    return frozenset({"none", "film", "channel_concat"})

  def validate_for_input(self, height: int, width: int) -> None:
    super().validate_for_input(height, width)
    # Refuse a resolution that degenerates, at config load rather than an hour in.

  def build(self, *, rngs: nnx.Rngs) -> MyNet:
    return MyNet(self, rngs=rngs)


class MyNet(ConditionedBackbone):
  def __init__(self, config: MyNetConfig, *, rngs: nnx.Rngs) -> None:
    ...
    self.setup_conditioning(
      config.conditioning, config.in_channels, rngs=rngs, feature_dim=config.channels[-1]
    )
    self.head = build_head(config.head, config.channels[-1], config.num_classes, rngs=rngs)

  def __call__(
    self,
    x,
    *,
    cond=None,
    cond_mask=None,
    cond_scalar=None,
    cond_pool=None,
    cond_index=None,
    cond_chars=None,
    train=False,
  ) -> ModelOutput:
    code = self.encode_cond(
      cond, cond_mask, cond_scalar, cond_pool, cond_index, cond_chars=cond_chars, train=train
    )
    x = self.concat_references(x, cond, cond_mask)
    ...
    logits, mode_logits = self.head(pooled)
    return ModelOutput(
      logits=logits,
      mode_logits=mode_logits,
      cond_embedding=code,
      cn2_pred=self.predict_cn2(code, train=train),
    )
```

Then register the module for import in `csc/models/build.py`, and add a **`SMALL` entry** in
`tests/test_models_backbones.py` — the suite asserts every registered model has one, so the tests
stay fast.

## Five rules the tests enforce

**Raw logits, never log-softmax.** Normalisation belongs in the loss and the metrics. The legacy
models returned `log_softmax`, which silently rules out temperature scaling and makes label
smoothing subtly wrong.

**NHWC, batch-first.** No `vmap` at the call site, and the layout cuDNN wants.

**Declaring a mechanism means implementing it.** `test_every_declared_mechanism_actually_reaches_the_output`
walks the whole `supports` set and checks the references change the logits. Two backbones have
advertised a mechanism their forward pass ignored; both looked like working conditional models and
produced the unconditional result.

**Zero-initialised conditioning must be the exact unconditional model.** At `init_scale=0` the
conditional model is numerically identical to its twin at step 0, so any measured benefit is
attributable to conditioning rather than to the perturbation of adding it. Whatever mechanism you
add, its generator has to respect that — and a small positive `init_scale` has to make the
references reach the output immediately, or the encoder gets no gradient.

**Refuse a resolution you cannot serve.** Global average pooling means these networks *accept* any
size, which is exactly how a resolution mismatch goes unnoticed. `validate_for_input` runs at config
load, so a four-stage convnet at 50px fails before the run starts rather than after an hour.

## Adding a conditioning mechanism instead

Add the name to `CONDITIONING_MECHANISMS`, implement it, and add it to the `supports` of every
backbone that hosts it. *Where* the conditioning enters is the thing the ablation varies — FiLM per
channel, AdaLN-Zero inside a transformer block, extra tokens in a sequence, or channel concatenation — so
the injection stays in each backbone where it can be read, while the shared parts (encoding the
references, `channel_concat`, the auxiliary Cn² head) live in `ConditionedBackbone`.

A mechanism with no backbone is caught: nothing may be declared in `CONDITIONING_MECHANISMS` and
supported by nobody.

## Running the tests

```bash
pytest tests/test_models_backbones.py -k my_net
pytest                                            # the whole suite, ~3 minutes on a laptop
```
