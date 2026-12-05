# Experiment & Data Configurations

All configs are plain Python modules exposing a `get_config()` function returning a typed dataclass (`DataConfig` or `ExperimentConfig`), overridable via CLI `--cfg.<field>=<value>` flags.

## Directory Layout

- `data/` — Dataset views (`smoke64`, `small256`, `res50_all_cn2`, `res100_all_cn2`, `res500_all_cn2`, `study50_pilots`, `study500`).
- `experiments/` — Single-model training & evaluation configs.
- `sweeps/` — Multi-run parameter and architecture grids for `csc-sweep`.

## Experiment Config Map

### 1. Unconditional Baselines
| Config | Architecture | Default Resolution | Notes |
| :--- | :--- | :--- | :--- |
| `modal_projection_baseline.py` | Physics modal projection + MLP | 100px | ~3k-parameter analytical mode-basis floor |
| `cnn_baseline.py` | 4-stage CNN | 100px | 169k-parameter reference ConvNet |
| `shufflenet_baseline.py` | ShuffleNetV2 | 100px | Lightweight channel-shuffled ConvNet |
| `resnet18_gn_baseline.py` | ResNet-18 (GroupNorm) | 100px | Uses GroupNorm to prevent cross-batch channel leakage |
| `convnext_baseline.py` | ConvNeXt | 100px | Modern depthwise-separable ConvNet |
| `mixer_baseline.py` | MLP-Mixer | 100px | Fixed spatial/channel token mixing (no attention) |
| `vit_small.py` | ViT-Tiny | 100px | 6-layer ViT with radial-angular positional encoding |
| `swin_baseline.py` | Swin Transformer | 100px | Shifted local-window attention |
| `fno_baseline.py` | Fourier Neural Operator (FNO-2D) | 50px | Spectral convolution baseline (`res50_all_cn2`) |
| `vmamba_baseline.py` | Vision Mamba (VMamba / S6) | 50px | 2D selective state-space model (`res50_all_cn2`) |

### 2. Conditional Models & Controls
*Note: Conditional configs default to `scope="same_cn2"` and `k_max=4` (`k_train="uniform"`). To condition on instantaneous pilot beams, pass `--cfg.model.conditioning.scope=same_realization` with a pilot-enabled dataset.*

| Config | Mechanism | Backbone | Default Resolution | Role |
| :--- | :--- | :--- | :--- | :--- |
| `bn_adapt_cnn.py` | `bn_adapt` | CNN | 100px | Parameter-free reference-set normalization floor |
| `oracle_cn2_cnn.py` | `oracle_cn2` | CNN | 100px | Upper-bound control using ground-truth $\log_{10} C_n^2$ |
| `film_cnn.py` | `film` (`cnn_deepsets`) | CNN | 100px | Feature-wise linear modulation baseline |
| `fno_film.py` | `film` (`cnn_deepsets`) | FNO-2D | 50px | FiLM-conditioned spectral operator |
| `vit_adaln.py` | `adaln_zero` (`cnn_deepsets`) | ViT-Tiny | 100px | Zero-initialized adaptive LayerNorm |
| `funnel_vit.py` | `adaln_zero` (`cnn_deepsets`) | Funnel-ViT | 100px | Hierarchical 3-stage token-pooling ViT |
| `vit_token_concat.py` | `token_concat` | ViT-Tiny | 100px | Joint self-attention over image + reference tokens |
| `vmamba_adaln.py` | `adaln_zero` (`cnn_deepsets`) | VMamba | 50px | AdaLN-Zero conditioned state-space model |

### 3. Fast CPU / Smoke & Full-Resolution Study Configs
| Config | Dataset | Purpose |
| :--- | :--- | :--- |
| `smoke_cnn.py` | `smoke64` (64px) | <1 min CPU pipeline verification (not physically accurate) |
| `small_cnn.py` | `small256` (256px) | Fast CPU physics check (symbol classification) |
| `small_cnn_multilabel.py` | `small256` (256px) | Fast CPU per-bit multilabel objective check |
| `small_modal.py` | `small256` (256px) | Fast CPU modal-projection baseline |
| `study_cnn.py` | `study500` (500px) | 5-stage unconditional CNN at native solver grid |
| `study_film_cnn.py` | `study500` (500px) | 5-stage FiLM CNN at native solver grid (`reference_resolution=100`) |