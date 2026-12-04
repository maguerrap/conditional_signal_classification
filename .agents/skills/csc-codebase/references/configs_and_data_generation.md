# Configurations, Data Generation & Sweeps Reference Manual

This guide documents the configuration schema in `csc/configs/`, how dataset shards are generated and registered, and how single experiments and multi-GPU sweeps are launched.

---

## 1. Configuration Schema (`csc/configs/`)

All configurations in `csc` are **frozen Python dataclasses** (`@dataclasses.dataclass(frozen=True, kw_only=True)`). They validate cross-field invariants in `__post_init__` without importing JAX or touching GPUs, and hash deterministically via `csc.configs.serialize.config_hash(cfg)`.

### Hierarchy of `ExperimentConfig` (`csc/configs/experiment.py`)

```text
ExperimentConfig
├── name: str                              # Filesystem-safe experiment identifier
├── workdir_root: str = "runs"
├── tags: tuple[str, ...] = ()
├── notes: str = ""
├── model: ModelConfig                     # Subclass registered in MODELS (CNNConfig, ResNetConfig, FNO2DConfig, ViTConfig, ...)
│   ├── alphabet: AlphabetSpec             # Default: 4 LG modes -> 15 non-empty binary subsets
│   ├── head: HeadConfig                   # task="classification" (15-way softmax) or "multilabel" (4-bit BCE), label_smoothing
│   ├── conditioning: ConditioningConfig
│   │   ├── mechanism: str = "none"        # "none", "film", "adaln", "adaln_zero", "token_concat", "token_concat_mid", "channel_concat"
│   │   ├── encoder: str = "cnn_mean"      # "cnn_deepsets", "cnn_mean" (alias "shared_backbone")
│   │   ├── scope: str = "same_realization"# "same_realization" (needs pilots), "same_cn2", "global", "shuffled" (eval only)
│   │   ├── embed_dim: int = 128
│   │   ├── encoder_channels: tuple[int, ...] = (16, 32, 64, 128)
│   │   ├── k_max: int = 1                 # Max reference slots (batches padded to k_max with cond_mask)
│   │   ├── k_train: Literal["uniform", "fixed"] = "uniform"
│   │   ├── k_eval: int | None = None      # Override K at eval time
│   │   ├── stages: tuple[int, ...] | None = None  # Backbone stages to modulate (None = all)
│   │   ├── init_scale: float = 0.0        # 0.0 = exact unconditional identity at step 0; >0 = near-identity with step-1 encoder grad
│   │   ├── pilot_char_type: Literal["index", "coeffs", "none"] = "index"
│   │   ├── num_modes: int = 15
│   │   ├── char_embed_dim: int = 32
│   │   ├── pilot_subset: tuple[int, ...] | None = None  # Restrict pilots to specific basis mode indices, e.g. (0,)
│   │   ├── fixed_pilot_char: int | None = None
│   │   └── target_fed_oracle: bool = False
│   └── dropout: float = 0.0
├── data: DataConfig                       # (csc/configs/data.py)
│   ├── dataset: str                       # Registry name in DATASETS, e.g. "lg15/res50_bin20/train/all_cn2"
│   ├── val_dataset: str | None = None     # e.g. "lg15/res50_bin20/val/all_cn2"
│   ├── array_resolution: int | None = None# Optional box-averaged downsample resolution
│   ├── observable: str = "intensity"      # "intensity", "amplitude", "log_intensity", "complex_2ch"
│   ├── normalise: NormaliseConfig         # kind in {"dataset_zscore", "per_image_zscore", "per_image_max", "log1p", "none"}
│   ├── mixture: MixtureConfig             # kind in {"concat", "weighted"}, weights
│   ├── augment: AugmentConfig             # Group A (roll_deg, shift_px, ...), Group C (shot_noise_photons, read_sigma, ...), Group D
│   ├── eval_detector_noise: bool = False  # Keep Group C detector noise active during validation and test evaluation
│   ├── sampling: Literal["uniform_class", "all_classes"] = "uniform_class"
│   ├── memmap_dir: str | None = None      # Optional packed float16 memmap for train split
│   └── val_memmap_dir: str | None = None  # Optional packed float16 memmap for val split
├── train: TrainConfig                     # (csc/configs/base.py)
│   ├── num_epochs: int | None = 100       # Exactly one of num_epochs or num_steps must be set
│   ├── num_steps: int | None = None
│   ├── batch_size: int = 256
│   ├── log_every_steps: int = 50
│   ├── eval_every_steps: int = 500
│   ├── checkpoint_every_steps: int = 1000
│   ├── best_metric: str = "val/accuracy"
│   ├── seed: int = 0
│   ├── compute_dtype: Literal["float32", "bfloat16"] = "float32"
│   ├── pretrained_checkpoint: str | None = None  # Path to checkpoints/best to warm-start backbone weights from
│   └── freeze_backbone: bool = False      # Freeze backbone weights and train only conditioning/modulation parameters
├── optim: OptimConfig                     # (csc/configs/base.py)
│   ├── name: Literal["adamw", "adam", "sgd", "lion"] = "adamw"
│   ├── weight_decay: float = 1e-4
│   ├── grad_clip_norm: float | None = 1.0
│   ├── decay_excludes_1d: bool = True
│   └── schedule: ScheduleConfig           # CosineSchedule(peak=1e-3, warmup_steps=500, warmup_init_frac=1e-2, end_frac=0.01)
└── eval: EvalConfig                       # (csc/configs/experiment.py)
    ├── datasets: tuple[str, ...] = ()     # Per-Cn2 test views + aggregate test view
    ├── checkpoint: str = "best"
    ├── save_predictions: bool = True
    ├── bootstrap: int = 1000
    └── run_after_training: bool = True
```

### Shipped Config Files (`configs/`)
- **`configs/_base.py`**: Shared `base_config(...)` builder defaulting to `study50_pilots` (`lg15/res50_bin20`), 10,000 steps, batch size 64, AdamW + cosine schedule.
- **`configs/data/study50_pilots.py`**: Registers the publication dataset family `lg15/res50_bin20` (13 $C_n^2$ levels, `50×50` detector pixels binned `20×20` from `1000×1000×200`, $K=4$ basis pilots, `per_image_zscore`).
- **`configs/data/smoke64.py`**: 64×64 6-level plumbing/CI config.
- **`configs/experiments/`**:
  - `resnet_plain.py`: Unconditioned ResNet-18 (GN) baseline.
  - `resnet_film.py`: ResNet-18 (GN) with `cnn_deepsets` + `film` global conditioning.
  - `resnet_channel_concat.py`: ResNet-18 (GN) with $K=4$ `channel_concat` conditioning.
  - `vit_token_concat.py`: ViT-Tiny with $K=4$ `token_concat` conditioning.
  - `smoke_cnn.py`: Fast 2-epoch CPU smoke test.
- **`configs/sweeps/pilot_hypothesis.py` + `configs/sweeps/best_lrs.json`**: Full paper sweep generator covering all 10 backbones, 7 paper arms, and 4 named multi-queues (`hrmix_lrsweep_full`, `hrmix_core_all`, `hrmix_appendix_all`, `e8_clean`).

---

## 2. Generating Data (`csc/generate/` & `scripts/paper/`)

### Physical Model & Seed Disjointness
- **4 Basis Modes (`csc/generate/lg.py`):** $\mathrm{LG}_{0,1}$, $\mathrm{LG}_{1,4}$, $\mathrm{LG}_{0,-6}$, $\mathrm{LG}_{1,9}$.
- **15 Symbols (`csc/alphabet.py`):** Every non-empty binary superposition $\psi_0(x,y) = \sum_{i=1}^4 a_i \mathrm{LG}_{p_i,\ell_i}(x,y)$ with $a_i \in \{0, 1\}$ (plus per-mode amplitude jitter $\sigma_a = 0.15$ and phase jitter $\sigma_\phi = 0.30\,\mathrm{rad}$).
- **13 Canonical $C_n^2$ Levels (`csc/cn2.py`):**
  `CN2_GRID = (4.4e-10, 8.0e-10, 1.4e-9, 2.5e-9, 4.4e-9, 8.0e-9, 1.4e-8, 2.5e-8, 4.4e-8, 6.0e-8, 7.0e-8, 7.5e-8, 8.0e-8)`.
  - `HELDOUT_EXTRAP`: `(7.0e-8, 7.5e-8, 8.0e-8)` (held out during training in extrapolation splits).
  - `HELDOUT_INTERP`: `(1.4e-9, 8.0e-9, 2.5e-8)`.
- **Independent realization per `(split, cn2, realization_id, class_id)` (`csc/generate/seeds.py`):**
  Each sample propagates through its own independent 3D Von Kármán phase screen stack (`csc/generate/medium.py`). With `n_pilots == 4`, the 4 basis modes propagate through the **exact same medium** (`pilot_rho = 1.0`) or a partially correlated medium $\Delta n_{\text{pilot}} = \rho\,\Delta n_{\text{symbol}} + \sqrt{1-\rho^2}\,\Delta n_\perp$ (`pilot_rho` $\in [0, 1]$) in a single vmapped call (`csc/generate/simulate.py`).

### Paper Generation Commands (Uniform `1000 × 1000 × 200` Grid)

```bash
# Main 39 shards (train=200, val=50, test=50 realizations per Cn2, K=4 pilots, 20x20 intensity binning):
python scripts/paper/gen_exact_dataset.py --gpus 0,1,2,3,4,5,6,7

# Partial-coherence test shards (rho in {0, 0.5, 0.9, 0.99}) and train/val/test shards (rho in {0, 0.5, 0.9}):
python scripts/paper/gen_e7_rho_data.py --gpus 0,1,2,3,4,5,6,7 --test-only
CSC_E7_TRAIN_RHOS="0,0.5,0.9" python scripts/paper/gen_e7_rho_data.py --gpus 0,1,2,3,4,5,6,7

# Small smoke-test dataset via csc-generate:
csc-generate --all --out-dir data/v2/smoke --preset smoke --train 4 --val 2 --test 2 --pilots 4
```

---

## 3. Running Experiments & Sweeps

### Single Run (`csc-train` or `scripts/train_model.sh`)
```bash
csc-train \
    --config configs/experiments/resnet_channel_concat.py \
    --manifest data/v2/study50_pilots_hrmix/manifest.json \
    --workdir runs/resnet_channel_concat \
    --cfg.train.num_steps=10000 \
    --cfg.optim.schedule.peak=3e-3

# Or rebuild manifest + train + evaluate in one step:
scripts/train_model.sh configs/experiments/resnet_channel_concat.py data/v2/study50_pilots_hrmix
```

### Multi-GPU Sweeps (`csc-sweep`)
```bash
# Local multi-GPU pool:
CSC_PILOT_MULTI_QUEUE=hrmix_core_all csc-sweep \
    --sweep configs/sweeps/pilot_hypothesis.py \
    --manifest data/v2/study50_pilots_hrmix/manifest.json \
    --gpus 0-7 \
    --jobs-per-gpu 2 \
    --resume

# SLURM cluster backend:
CSC_PILOT_MULTI_QUEUE=hrmix_core_all csc-sweep \
    --sweep configs/sweeps/pilot_hypothesis.py \
    --manifest data/v2/study50_pilots_hrmix/manifest.json \
    --backend slurm \
    --partition a100 \
    --resume
```

### Environment Variables for `configs/sweeps/pilot_hypothesis.py`

| Environment Variable | Default | Description |
|---|---|---|
| `CSC_PILOT_SCENARIO` | `"all"` | `"all"` (all 13 $C_n^2$), `"extrap"` (trains on $\le 4.4\times 10^{-8}$), or `"interp"` |
| `CSC_PILOT_NORM` | `"per_image_zscore"` | `"per_image_zscore"`, `"dataset_zscore"`, `"per_image_max"`, `"none"` |
| `CSC_PILOT_STEPS` | `"10000"` | Training steps per run |
| `CSC_PILOT_WARMUP` | `max(100, steps//20)` | Linear warmup steps |
| `CSC_PILOT_LR` | `"1e-3"` | Peak learning rate float (`1e-4`..`1e-2`) or `"best"` (reads `configs/sweeps/best_lrs.json`) |
| `CSC_PILOT_SEEDS` | `"0,1,2"` | Comma-separated seeds (paper uses `"0,1,2,3,4"`) |
| `CSC_PILOT_BACKBONES` | all 10 | Comma-separated subset of `cnn,resnet,fno,convnext,shufflenet,mixer,vit,swin,funnel_vit,vmamba` |
| `CSC_PILOT_ARMS` | 3 core arms | `plain`, `same_real_global`, `same_real_spatial`, `same_cn2_global`, `same_cn2_spatial`, `same_real_token_concat`, `same_real_token_concat_mid` |
| `CSC_PILOT_K_MAX` | `"4"` | Maximum number of pilots $K_{\max} \in \{1, 2, 3, 4\}$ |
| `CSC_PILOT_K_TRAIN` | `"fixed"` | `"fixed"` (always $K_{\max}$) or `"uniform"` ($K \sim \mathcal{U}\{1..K_{\max}\}$) |
| `CSC_PILOT_SUBSET` / `CSC_PILOT_SUBSETS` | `""` | Restrict pilots to specific basis indices (e.g. `"0"` or `"0,1,2,3"`) |
| `CSC_PILOT_SIZE` | `"base"` | `"base"` or `"large"` ($2\times$ width / $4\times$ parameter capacity control) |
| `CSC_PILOT_WARMSTART_ROOT` | `""` | Path to plain runs directory to warm-start backbone weights from |
| `CSC_PILOT_FREEZE_BACKBONE` | `"0"` | `"1"` to freeze backbone and train only conditioning/modulation params |
| `CSC_PILOT_PHOTONS` | `""` | Shot-noise photons per frame (e.g. `"1e2"`, `"3e2"`, `"1e3"`, `"3e3"`, `"1e4"`) |
| `CSC_PILOT_EQUAL_PHOTONS` | `"0"` | `"1"` to divide per-frame photons by $1 + K_{\max}$ for conditioned arms |
| `CSC_PILOT_TAG_SUFFIX` | `""` | Suffix appended to study directory under `runs/pilot_study/<scenario>_<norm><suffix>/` |
| `CSC_PILOT_INIT_SCALE` | `"0.02"` | Init scale of modulation generators (`0.0` = exact identity at step 0) |
| `CSC_PILOT_AUGMENT` | `"detector"` | Training augmentation (`detector` = shot noise at `1e6` photons + read noise `0.02`) |
| `CSC_PILOT_READ_SIGMA` | `"0.02"` | Gaussian read-noise sigma |
| `CSC_PILOT_WORKERS` | `"0"` | Grain data-loader worker processes |
| `CSC_PILOT_EVAL_EVERY` | `"500"` | Validation interval (steps) |
| `CSC_PILOT_MULTI_QUEUE` | `""` | Named multi-block queues: `hrmix_lrsweep_full`, `hrmix_core_all`, `hrmix_appendix_all`, `e8_clean` |

### `sweep.db` and `config_hash`
- `csc-sweep` records completed jobs in `<workdir>/sweep.db` keyed by `<job.name>-<config.config_hash>`.
- Always pass `--resume` to skip completed jobs (checks both `sweep.db` and existing `eval/best/results.h5` + `summary.json`).
- `config_hash` hashes `ExperimentConfig` fields, **not** `--manifest`, so always use a distinct `--workdir` or `CSC_PILOT_TAG_SUFFIX` when training on a new dataset directory (e.g. `_10k_hrmix_rho0.5`).
