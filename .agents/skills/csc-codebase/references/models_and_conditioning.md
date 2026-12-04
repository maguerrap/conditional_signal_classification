# Models & Conditioning Reference Manual

This guide covers how models, conditioning mechanisms, and reference encoders are structured in `csc`, and provides step-by-step instructions and templates for adding new ones.

---

## 1. Architecture of the Model Layer

Three core design rules govern `csc/models/`:

1. **The config is the builder (`csc/configs/model.py`):**
   Every backbone has a frozen dataclass `MyNetConfig(ModelConfig)` decorated with `@MODELS.register("my_net")`. Calling `config.build(rngs=rngs)` (or `build_model(config, rngs=rngs)` in `csc/models/build.py`) instantiates the Flax NNX `nnx.Module`.
2. **Conditioning is composed via `ConditionedBackbone` (`csc/models/backbones/base.py`):**
   Backbones inherit from `ConditionedBackbone` (which subclasses `nnx.Module`). The shared machinery — unpacking conditioning inputs (`unpack_conditioning`), encoding pilot sets into a pooled vector (`encode_cond`), concatenating spatial pilots along channels (`concat_references`), and optional auxiliary $\log_{10} C_n^2$ prediction (`predict_cn2`) — lives in `ConditionedBackbone`. Stage-level modulation (`FiLM`, `AdaLN`, `AdaLNZeroGates`) and token-sequence fusion (`token_concat`, `token_concat_mid`) live inside each backbone.
3. **Strict contracts enforced by parameterized tests (`tests/test_models_backbones.py`):**
   - **Raw logits, never `log_softmax`:** `ModelOutput.logits` must be unnormalised `(B, num_classes)` float32 arrays.
   - **NHWC, batch-first:** Inputs `x` have shape `(B, H, W, C)` and pilot sets `cond` have shape `(B, K, H, W, C)`.
   - **Every declared mechanism must reach the output:** `test_every_declared_mechanism_actually_reaches_the_output` iterates over `config.supports` with `init_scale > 0` and verifies that changing `cond` changes `logits`.
   - **Zero-initialised identity (`init_scale=0.0`):** When `conditioning.init_scale == 0.0`, the conditional model at step 0 must be numerically identical to its unconditional (`mechanism="none"`) twin when seeded identically.
   - **Resolution validation (`validate_for_input`):** Must raise `ValueError` at config load if `height` or `width` is too small for the downsampling stages or not divisible by the patch/window size.

---

## 2. How to Implement a New Backbone

### Step 1: Create `csc/models/backbones/<my_net>.py`

Use the template below (modeled on `csc/models/backbones/cnn.py`):

```python
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from flax import nnx

from csc.configs.model import ConditioningConfig, ModelConfig
from csc.models.backbones.base import ConditionedBackbone
from csc.models.heads import build_head
from csc.models.layers.conv import ConvBlock, global_average_pool, max_pool
from csc.models.layers.mlp import MLP
from csc.models.layers.modulation import FiLM
from csc.models.protocol import ModelOutput
from csc.registry import MODELS

if TYPE_CHECKING:
  from jaxtyping import Array, Bool, Float, Int

_MY_NET_MECHANISMS = frozenset({"none", "film", "channel_concat"})


@MODELS.register("my_net")
@dataclasses.dataclass(frozen=True, kw_only=True)
class MyNetConfig(ModelConfig):
  """Configuration for MyNet."""

  channels: tuple[int, ...] = (32, 64, 128)
  norm_groups: int = 4
  mlp_hidden: tuple[int, ...] = (128, 64)
  in_channels: int = 1
  dropout: float = 0.1

  def __post_init__(self) -> None:
    super().__post_init__()
    if not self.channels or any(c < 1 for c in self.channels):
      raise ValueError(f"channels must be non-empty positive ints, got {self.channels}")

  @property
  def name(self) -> str:
    return "my_net"

  @property
  def supports(self) -> frozenset[str]:
    return _MY_NET_MECHANISMS

  @property
  def downsample_factor(self) -> int:
    return 2 ** len(self.channels)

  def validate_for_input(self, height: int, width: int) -> None:
    super().validate_for_input(height, width)
    if min(height, width) // self.downsample_factor < 2:
      raise ValueError(
        f"{self.name} downsamples by {self.downsample_factor}x; "
        f"{height}x{width} is too small."
      )

  def build(self, *, rngs: nnx.Rngs) -> MyNet:
    return MyNet(self, rngs=rngs)


class MyNet(ConditionedBackbone):
  """Backbone implementation for MyNetConfig."""

  def __init__(self, config: MyNetConfig, *, rngs: nnx.Rngs) -> None:
    self.config = config
    self.num_classes = config.num_classes
    self.num_modes = config.num_modes

    # 1. Widen input channels when using channel_concat
    stem_channels = config.in_channels
    if config.conditioning.mechanism == "channel_concat":
      stem_channels += config.conditioning.k_max * config.in_channels

    # 2. Build backbone stages
    widths = [stem_channels, *config.channels]
    self.blocks = nnx.List(
      [
        ConvBlock(widths[i], widths[i + 1], norm_groups=config.norm_groups, rngs=rngs)
        for i in range(len(widths) - 1)
      ]
    )

    # 3. Setup shared conditioning (reference encoder, aux Cn2 head)
    conditioning: ConditioningConfig = config.conditioning
    self.setup_conditioning(conditioning, config.in_channels, rngs=rngs)

    # 4. Build per-stage FiLM modulation generators
    if conditioning.mechanism == "film":
      selected = set(conditioning.resolve_stages(len(config.channels)))
      self.film = nnx.List(
        [
          FiLM(conditioning.embed_dim, width, init_scale=conditioning.init_scale, rngs=rngs)
          if idx in selected
          else None
          for idx, width in enumerate(config.channels)
        ]
      )
    else:
      self.film = nnx.List([None] * len(config.channels))

    # 5. Build head trunk and classification/multilabel head
    trunk_out = config.mlp_hidden[-1] if config.mlp_hidden else config.channels[-1]
    self.head_trunk = MLP(
      config.channels[-1],
      config.mlp_hidden[:-1],
      trunk_out,
      dropout=config.dropout,
      activate_output=bool(config.mlp_hidden),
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
    cond, cond_mask, cond_scalar, cond_pool, cond_index, cond_chars = self.unpack_conditioning(
      cond, cond_mask, cond_scalar, cond_pool, cond_index, cond_chars
    )
    code = self.encode_cond(
      cond, cond_mask, cond_scalar, cond_pool, cond_index, cond_chars=cond_chars, train=train
    )
    x = self.concat_references(x, cond, cond_mask)

    for idx, block in enumerate(self.blocks):
      film = self.film[idx]
      modulate = (lambda h, f=film: f(h, code)) if (film is not None and code is not None) else None
      x = max_pool(block(x, modulate=modulate), window=2)

    features = self.head_trunk(global_average_pool(x), train=train)
    logits, mode_logits = self.head(features)

    return ModelOutput(
      logits=logits,
      mode_logits=mode_logits,
      cond_embedding=code,
      cn2_pred=self.predict_cn2(code, train=train),
    )
```

### Step 2: Register the Import in `csc/models/build.py`
Add the import at the top of `csc/models/build.py`:
```python
from csc.models.backbones import my_net as _my_net  # noqa: F401
```
*(If the backbone uses a custom stem attribute name for `channel_concat`, check `make_modulation_filter` in `csc/models/build.py` and `CheckpointManager.restore_named` in `csc/train/checkpoint.py`.)*

### Step 3: Add `SMALL` Test Entries
Add `"my_net": dict(...)` to `SMALL` in `tests/test_models_backbones.py` and `tests/test_tasks.py`, then run:
```bash
JAX_PLATFORMS=cpu pytest tests/test_models_backbones.py tests/test_tasks.py -k my_net
```

### Step 4 (Optional): Wire into `configs/sweeps/pilot_hypothesis.py`
To include `my_net` in pilot-study sweeps, import `MyNetConfig` in `configs/sweeps/pilot_hypothesis.py` and add entries to `GLOBAL_MECHANISMS`, `_build_backbone()`, and `_LARGE_OVERRIDES`.

---

## 3. How to Implement a New Conditioning Mechanism

The 7 shipped mechanisms belong to two families:
1. **Pooled-code global modulation (`film`, `adaln`, `adaln_zero`):**
   - `self.encode_cond(...)` runs `CNNSetEncoder` (`cnn_deepsets` or `cnn_mean`) to produce `code` of shape `(B, embed_dim)`.
   - Each stage applies `FiLM`, `AdaLN`, or `AdaLNZeroGates` (`csc/models/layers/modulation.py`) initialized via `_generator_init(init_scale)` so `init_scale=0.0` is an exact identity.
2. **Reference-aligned spatial / token fusion (`channel_concat`, `token_concat`, `token_concat_mid`):**
   - Listed in `REFERENCE_ALIGNED_MECHANISMS` in `csc/configs/model.py` (cannot use `reference_resolution` because pilots must share the spatial or patch grid with the signal).
   - `channel_concat`: `self.concat_references(x, cond, cond_mask)` zeroes masked slots (`cond * cond_mask[:, :, None, None, None]`), reshapes `(B, K, H, W, C) -> (B, H, W, K * C)`, and concatenates along `axis=-1`.
   - `token_concat` / `token_concat_mid`: Implemented inside patch/sequence backbones (`vit.py`, `swin.py`, `funnel_vit.py`, `vmamba.py`) with `build_pooled_encoder=False`.

### Checklist for Adding a New Mechanism `my_mech`
1. Add `"my_mech"` to `CONDITIONING_MECHANISMS` (and `REFERENCE_ALIGNED_MECHANISMS` if spatially/token-aligned) in `csc/configs/model.py`.
2. Update `build_encoder()` in `csc/models/conditioning/encoders.py` (return `None` if no pooled set encoder is needed).
3. Implement the layer in `csc/models/layers/modulation.py` or `csc/models/conditioning/`, preserving `init_scale=0.0` identity and exact `cond_mask` exclusion.
4. Add `"my_mech"` to `supports` on each supporting `ModelConfig` subclass and wire into `__init__` / `__call__`.
5. Update `is_modulation_param()` in `csc/models/build.py` (for `freeze_backbone=True`) and `CheckpointManager.restore_named()` in `csc/train/checkpoint.py` (for warm-starting from a `plain` checkpoint).
6. Run `JAX_PLATFORMS=cpu pytest tests/test_models_backbones.py tests/test_conditioning_encoders.py tests/test_peft_modulation.py`.

---

## 4. How to Implement a New Reference Encoder

Reference encoders live in `csc/models/conditioning/encoders.py` and map a set of $K$ pilot images to a single `(B, embed_dim)` code:
```python
def __call__(
  self,
  cond: jax.Array,               # (B, K, H, W, C)
  cond_mask: jax.Array | None = None,  # (B, K) bool/float
  cond_chars: jax.Array | None = None, # (B, K) int mode indices or (B, K, M) coeffs
  *,
  train: bool = False,
) -> jax.Array:                  # returns (B, embed_dim)
```
**Required invariants (tested in `tests/test_conditioning_encoders.py`):**
1. **Permutation invariance over `K`:** Reordering axis `1` of `(cond, cond_mask, cond_chars)` produces identical outputs.
2. **Batch independence over `B`:** Use `GroupNorm` (never `BatchNorm`) so folding `(B, K) -> (B*K)` never leaks statistics across batch elements.
3. **Exact mask exclusion (`cond_mask`):** Exclude padded slots (`cond_mask == False`) via `masked_mean` / `masked_moments` (`csc/models/layers/mlp.py`).
4. **Pilot label binding (`cond_chars`):** Map negative/masked indices (`cond_chars < 0`) to padding embedding index `self.num_modes`.
5. Register the encoder name in `REFERENCE_ENCODERS` (`csc/configs/model.py`) and instantiate it in `build_encoder()` (`csc/models/conditioning/encoders.py`).
