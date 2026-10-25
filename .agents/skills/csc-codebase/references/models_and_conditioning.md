# Models & Conditioning Reference Manual

This guide covers how models, conditioning mechanisms, and reference encoders are structured in `csc`, and provides step-by-step instructions and templates for adding new ones.

---

## 1. Architecture of the Model Layer

Three core design rules govern `csc/models/`:

1. **The config is the builder (`csc/configs/model.py`):**
   Every backbone has a frozen dataclass `MyNetConfig(ModelConfig)` decorated with `@MODELS.register("my_net")`. Calling `config.build(rngs=rngs)` (or `build_model(config, rngs=rngs)` in `csc/models/build.py`) instantiates the Flax NNX `nnx.Module`.
2. **Conditioning is composed via `ConditionedBackbone` (`csc/models/backbones/base.py`):**
   Backbones inherit from `ConditionedBackbone` (which subclasses `nnx.Module`). The shared machinery — encoding reference sets into a pooled vector (`encode_cond`), concatenating spatial pilots (`concat_references`), parameter-free reference-set renormalization (`adapt_input` for `bn_adapt`), low-rank feature modulation (`condition_features` for `hypernet_lora`), and predicting $\log_{10} C_n^2$ (`predict_cn2`) — lives in `ConditionedBackbone`. Where stage-level modulation enters (`FiLM`, `AdaLN`, `AdaLNZeroGates`, `xattn`, `token_concat`) lives inside each backbone.
3. **Strict contracts enforced by parameterized tests (`tests/test_models_backbones.py`):**
   - **Raw logits, never `log_softmax`:** `ModelOutput.logits` must be unnormalised `(B, num_classes)` float32 arrays.
   - **NHWC, batch-first:** Inputs `x` have shape `(B, H, W, C)` and reference sets `cond` have shape `(B, K, H, W, C)`.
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

_MY_NET_MECHANISMS = frozenset(
  {"none", "film", "oracle_cn2", "bn_adapt", "hypernet_lora", "channel_concat"}
)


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

    # 1. Widen input channels if using channel_concat
    stem_channels = config.in_channels
    if config.conditioning.mechanism == "channel_concat":
      stem_channels += config.conditioning.k_max * config.in_channels

    # 2. Build backbone stages BEFORE or AFTER setup_conditioning consistently
    widths = [stem_channels, *config.channels]
    self.blocks = nnx.List(
      [
        ConvBlock(widths[i], widths[i + 1], norm_groups=config.norm_groups, rngs=rngs)
        for i in range(len(widths) - 1)
      ]
    )

    # 3. Setup shared conditioning (reference encoder, aux Cn2 head, hypernet_lora)
    conditioning: ConditioningConfig = config.conditioning
    self.setup_conditioning(
      conditioning, config.in_channels, rngs=rngs, feature_dim=config.channels[-1]
    )

    # 4. Build per-stage modulation generators (for film / oracle_cn2)
    if conditioning.mechanism in ("film", "oracle_cn2"):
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
    x = self.adapt_input(x, cond, cond_mask)
    x = self.concat_references(x, cond, cond_mask)

    for idx, block in enumerate(self.blocks):
      film = self.film[idx]
      modulate = (lambda h, f=film: f(h, code)) if (film is not None and code is not None) else None
      x = max_pool(block(x, modulate=modulate), window=2)

    pooled = self.condition_features(global_average_pool(x), code)
    features = self.head_trunk(pooled, train=train)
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
*(If the backbone has a custom stem name for `channel_concat` warm-start freezing, also check `make_modulation_filter` in `csc/models/build.py`.)*

### Step 3: Add a `SMALL` Test Configuration in `tests/test_models_backbones.py`
Add `"my_net": MyNetConfig(channels=(8, 16), mlp_hidden=(16,))` to the `SMALL` dictionary in `tests/test_models_backbones.py`, then run:
```bash
pytest tests/test_models_backbones.py -k my_net
```

### Step 4 (Optional): Wire into `configs/sweeps/pilot_hypothesis.py`
To include `my_net` in pilot-study sweeps:
1. Import `MyNetConfig` in `configs/sweeps/pilot_hypothesis.py`.
2. Add `"my_net"` to `GLOBAL_MECHANISMS` (`"film"` or `"adaln_zero"`), `BACKBONE_NUM_STAGES`, `_build_backbone()`, and `_LARGE_OVERRIDES`.

---

## 3. How to Implement a New Conditioning Mechanism

Conditioning mechanisms fall into three categories:
1. **Pooled-code stage modulation (`film`, `adaln`, `adaln_zero`, `oracle_cn2`):**
   - `self.encode_cond(...)` runs `self.encoder` (`CNNSetEncoder`, `LightweightConditioningTransformer`, `FunnelConditioningTransformer`, or `OracleCn2Encoder`) to produce `code` of shape `(B, embed_dim)`.
   - Each stage applies a modulation module (`FiLM`, `AdaLN`, `AdaLNZeroGates` in `csc/models/layers/modulation.py`) initialized with `_generator_init(init_scale)` so `init_scale=0.0` is an exact identity.
2. **Pooled-code feature modulation (`hypernet_lora`):**
   - `ConditionedBackbone.setup_conditioning` builds `self.lora = ConditionalLoRA(...)` (`csc/models/conditioning/hypernet.py`).
   - `ConditionedBackbone.condition_features(pooled, code)` applies the low-rank weight update $\Delta W(c) = A(c) B^\top$ to the pooled feature vector before the classifier head.
3. **Reference-aligned spatial / token mechanisms (`channel_concat`, `xattn`, `xattn_rope`, `token_concat`, `token_concat_mid`, `token_concat_resampled`):**
   - Listed in `REFERENCE_ALIGNED_MECHANISMS` in `csc/configs/model.py` (cannot use `reference_resolution` because references must align spatially or share the patch grid with the symbol).
   - `channel_concat`: `self.concat_references(x, cond, cond_mask)` zeroes masked slots (`cond * cond_mask[:, :, None, None, None]`), flattens `(B, K, H, W, C) -> (B, H, W, K * C)`, and concatenates along the channel axis `axis=-1`.
   - `xattn` / `xattn_rope` / `token_concat` / `token_concat_mid` / `token_concat_resampled`: Implemented inside sequence/patch backbones (`csc/models/backbones/vit.py`, `csc/models/backbones/funnel_vit.py`, `csc/models/backbones/swin.py`, `csc/models/backbones/vmamba.py`), with `build_pooled_encoder=False` passed to `self.setup_conditioning(...)`.

### Checklist for Adding a New Mechanism `my_mech`
1. **`csc/configs/model.py`:**
   - Add `"my_mech"` to `CONDITIONING_MECHANISMS`.
   - If it consumes spatial/token-aligned references instead of a pooled vector, also add `"my_mech"` to `REFERENCE_ALIGNED_MECHANISMS`.
   - Add any new hyperparameters to `ConditioningConfig` with validation in `ConditioningConfig.__post_init__`.
2. **`csc/models/conditioning/encoders.py`:**
   - In `build_encoder()`, return `None` if `my_mech` does not use a pooled reference encoder (like `channel_concat` or `bn_adapt`), or return the appropriate encoder module.
3. **Module implementation (`csc/models/layers/modulation.py` or `csc/models/conditioning/`):**
   - Ensure `init_scale=0.0` produces an exact identity transform at step 0, and `init_scale > 0` produces non-zero gradients to the conditioning pathway on step 1.
   - Always respect `cond_mask` (`(B, K)`): masked reference slots must have zero influence on the output.
4. **Backbone integration (`csc/models/backbones/`):**
   - Add `"my_mech"` to `supports` on every backbone that implements it.
   - Wire into `ConditionedBackbone` (`csc/models/backbones/base.py`) or the backbone's `__init__` and `__call__`.
5. **PEFT / Frozen-backbone filter (`csc/models/build.py`):**
   - Ensure the attribute names of any new trainable conditioning modules match `is_modulation_param()` / `make_modulation_filter()` in `csc/models/build.py` so `train.freeze_backbone=True` trains them while keeping the backbone frozen.
6. **Warm-start checkpoint loader (`csc/train/checkpoint.py`):**
   - If `my_mech` modifies backbone parameter shapes (like `channel_concat` widening the stem kernel) or replaces `LayerNorm` with modulated norms (like `adaln`/`adaln_zero`), check `CheckpointManager.restore_named()` in `csc/train/checkpoint.py` so warm-starting from a `plain` checkpoint transfers weights cleanly.
7. **Run tests:**
   ```bash
   pytest tests/test_models_backbones.py tests/test_conditioning_encoders.py
   ```

---

## 4. How to Implement a New Reference Encoder

Reference encoders live in `csc/models/conditioning/` (`encoders.py`, `lct.py`, `fct.py`) and map a set of $K$ reference images to a single conditioning vector per batch element:
- **Signature:**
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
- **Required invariants (tested in `tests/test_conditioning_encoders.py`):**
  1. **Permutation invariance over $K$:** Permuting axis `1` of `cond`, `cond_mask`, and `cond_chars` with the same permutation must produce numerically identical `(B, embed_dim)` outputs.
  2. **Batch equivariance (no cross-example leakage):** Example `i`'s output must depend only on `cond[i]`, `cond_mask[i]`, and `cond_chars[i]`.
  3. **Exact mask exclusion (`cond_mask`):** Padded slots (`cond_mask == False`) must be excluded from pooling (use `masked_mean` or `masked_moments` from `csc/models/layers/mlp.py`, or attention masks in set transformers), never merely zeroed before an unmasked average.
  4. **Pilot character binding (`cond_chars`):** When `pilot_char_type == "index"`, negative indices (`cond_chars < 0`) indicate masked/unknown slots and should map to the padding embedding index `self.num_modes`:
     ```python
     safe_indices = jnp.where(cond_chars >= 0, cond_chars, self.num_modes)
     ```
- **Registration:**
  1. Add the encoder name to `REFERENCE_ENCODERS` in `csc/configs/model.py`.
  2. Instantiate and return it inside `build_encoder()` in `csc/models/conditioning/encoders.py`.
