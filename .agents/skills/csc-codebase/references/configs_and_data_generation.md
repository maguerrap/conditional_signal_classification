# Configurations, Data Generation & Sweeps Reference Manual

This guide documents the configuration schema in `csc/configs/`, how dataset shards and memmap packs are generated and registered, and how single experiments and multi-GPU sweeps are launched.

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
│   │   ├── mechanism: str = "none"        # "none", "film", "adaln", "adaln_zero", "channel_concat", "hypernet_lora",
│   │   │                                  # "xattn", "xattn_rope", "token_concat", "token_concat_mid", "token_concat_resampled", "oracle_cn2", "bn_adapt"
│   │   ├── encoder: str = "cnn_mean"      # implemented: "cnn_mean" (alias "shared_backbone"), "cnn_deepsets", "lct", "fct"; "set_transformer"/"perceiver_resampler" are declared but raise NotImplementedError
│   │   ├── scope: str = "same_realization"# "same_realization" (needs pilots), "same_cn2", "global", "shuffled" (eval only)
│   │   ├── embed_dim: int = 128
│   │   ├── encoder_channels: tuple[int, ...] = (16, 32, 64, 128)
│   │   ├── k_max: int = 1                 # Max reference slots (batches padded to k_max with cond_mask)
│   │   ├── k_train: Literal["uniform", "fixed"] = "uniform"
│   │   ├── k_eval: int | None = None      # Override K at eval time
│   │   ├── stages: tuple[int, ...] | None = None  # Which backbone stages to modulate (None = all; negative indices count from end)
│   │   ├── init_scale: float = 0.0        # 0.0 = exact unconditional identity at step 0; >0 = near-identity with step-1 encoder grad
│   │   ├── lora_rank: int = 8             # For hypernet_lora
│   │   ├── pilot_char_type: Literal["index", "coeffs", "none"] = "index"
│   │   ├── num_modes: int = 15
│   │   ├── char_embed_dim: int = 32
│   │   ├── pilot_subset: tuple[int, ...] | None = None  # Restrict pilots to specific basis mode indices, e.g. (0,)
│   │   ├── fixed_pilot_char: int | None = None
│   │   └── target_fed_oracle: bool = False
│   └── dropout: float = 0.0
├── data: DataConfig                       # (csc/configs/data.py)
│   ├── dataset: str                       # Registry name in DATASETS, e.g. "lg15/res500_bin1/train/all_cn2"
│   ├── val_dataset: str | None = None     # e.g. "lg15/res500_bin1/val/all_cn2"
│   ├── array_resolution: int | None = None# Downsample resolution fed to model (must divide shard resolution)
│   ├── observable: str = "intensity"      # "intensity", "amplitude", "log_intensity", "complex_2ch"
│   ├── normalise: NormaliseConfig         # kind in {"dataset_zscore", "per_image_zscore", "per_image_max", "log1p", "none"}
│   ├── mixture: MixtureConfig             # kind in {"concat", "weighted"}, weights
│   ├── augment: AugmentConfig             # Group A (roll_deg, shift_px, ...), Group C (shot_noise_photons, read_sigma, ...), Group D
│   ├── eval_detector_noise: bool = False  # When True, keeps Group C detector noise active during validation and test evaluation
│   ├── sampling: Literal["uniform_class", "all_classes"] = "uniform_class"
│   ├── memmap_dir: str | None = None      # Optional packed float16 memmap for train split
│   └── val_memmap_dir: str | None = None  # Optional packed float16 memmap for val split
├── train: TrainConfig                     # (csc/configs/base.py)
│   ├── num_epochs: int | None = 100       # Exactly one of num_epochs or num_steps must be set (the other None)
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

### Where Config Files Live (`configs/`)
- **`configs/data/*.py`**: Register dataset views in `DATASETS` (`csc/data/registry.py`) and expose `get_config() -> DataConfig`:
  - `configs/data/study500.py`: 500×500 native shards without pilots (`FAMILY = "lg15/res500_bin1"`).
  - `configs/data/study50_pilots.py`: 50×50 shards with 4 basis pilots (`FAMILY = "lg15/res50_bin10"`; the corrected data is `data/v2/study50_pilots_hrmix`).
  - `configs/data/small256.py`: 256×256 6-level dataset (no `FAMILY` constant).
  - `configs/data/smoke64.py`: 64×64 3-level plumbing dataset (no `FAMILY` constant).
- **`configs/experiments/*.py`**: Single-experiment Python modules exposing `get_config() -> ExperimentConfig` (e.g. `cnn_baseline.py`, `film_cnn.py`, `fno_baseline.py`, `fno_film.py`, `vit_adaln.py`, `vmamba_adaln.py`, `study_cnn.py`).
- **`configs/sweeps/*.py`**: Multi-experiment sweep modules exposing `get_sweep() -> list[ExperimentConfig]` (e.g. `conditioning_ablation.py`, `pairs.py`, `pilot_hypothesis.py`, `k_sweep.py`, `resolution_sweep.py`, `scope_study.py`, `task_comparison.py`).

---

## 2. Generating Data (`csc/generate/` & `scripts/`)

### Physical Model & Seed Disjointness
- **4 Basis Modes (`csc/generate/lg.py`):**
  $\mathrm{LG}_{0,1}$, $\mathrm{LG}_{1,4}$, $\mathrm{LG}_{0,-6}$, $\mathrm{LG}_{1,9}$.
- **15 Symbols (`csc/alphabet.py`):**
  Every non-empty binary superposition $\psi_0(x,y) = \sum_{i=1}^4 a_i \mathrm{LG}_{p_i,\ell_i}(x,y)$ with $a_i \in \{0, 1\}$.
- **13 Canonical $C_n^2$ Levels (`csc/cn2.py`):**
  `CN2_GRID = (4.4e-10, 8.0e-10, 1.4e-9, 2.5e-9, 4.4e-9, 8.0e-9, 1.4e-8, 2.5e-8, 4.4e-8, 6.0e-8, 7.0e-8, 7.5e-8, 8.0e-8)`.
  - `HELDOUT_EXTRAP`: `(7.0e-8, 7.5e-8, 8.0e-8)` (held out during training in extrapolation splits).
  - `HELDOUT_INTERP`: `(1.4e-9, 8.0e-9, 2.5e-8)` (held out during training in interpolation splits).
- **Independent realization per `(split, cn2, realization_id, class_id)` (`csc/generate/seeds.py`):**
  Each sample propagates through its own independent 3D Von Kármán phase screen stack (`csc/generate/medium.py`). When `n_pilots == 4`, the 4 basis modes propagate through the **exact same medium** (`pilot_rho = 1.0`) or a partially correlated medium $\Delta n_{\text{pilot}} = \rho\,\Delta n_{\text{symbol}} + \sqrt{1-\rho^2}\,\Delta n_\perp$ (`pilot_rho` $\in [0, 1]$) in a single vmapped call (`csc/generate/simulate.py`).

### Generation Presets (`csc/generate/config.py`)

| Preset | Grid (`resolution` × `nz`) | `dx` | Path Length | Pilots | Purpose |
|---|---|---|---|---|---|
| `study` | $500^2 \times 100$ | $10^{-4}\,\mathrm{m}$ | $2.50\,\mathrm{m}$ | 0 (or `--pilots 4`) | Full-resolution benchmark grid |
| `medium` | $250^2 \times 100$ | $10^{-4}\,\mathrm{m}$ | $2.50\,\mathrm{m}$ | 0 | Half-aperture fast benchmark grid |
| `small` | $256^2 \times 40$ | $10^{-4}\,\mathrm{m}$ | $1.00\,\mathrm{m}$ | 0 | Smallest scintillating grid that holds $\mathrm{LG}_{1,9}$ |
| `smoke` | $64^2 \times 8$ | $8\times 10^{-4}\,\mathrm{m}$ | $0.20\,\mathrm{m}$ | 4 | Plumbing/CI checks only (non-scintillating) |

### Generation & Packing Commands

```bash
# 1. Estimate shard count, solve count, and disk usage before running:
csc-generate --estimate --preset study --train 200 --val 50 --test 50

# 2. Multi-GPU generation (resumable; skips finished .h5 shards):
GPUS=0-7 scripts/generate_dataset.sh small 20 6 6 data/v2/small

# 3. Generate with 4 basis pilots per sample (for scope="same_realization").
#    generate_dataset.sh ignores extra flags, so call csc-generate directly:
XLA_PYTHON_CLIENT_PREALLOCATE=false python -m csc.launch.generate --all --out-dir data/v2/small_pilots \
    --preset small --train 20 --val 6 --test 6 --pilots 4 --gpus 0-7

# 4. Pack HDF5 shards into float16 memmaps for fast training (when not using pilot beams):
for split in train val; do
    python scripts/pack_memmap.py \
        --manifest data/v2/study/manifest.json \
        --dataset "lg15/res500_bin1/${split}/all_cn2" \
        --resolution 100 \
        --out "data/packs/study_100/${split}"
done

# 5. Verify a packed memmap against the source shards:
python scripts/pack_memmap.py \
    --manifest data/v2/study/manifest.json \
    --dataset lg15/res500_bin1/train/all_cn2 \
    --out data/packs/study_100/train \
    --verify
```

---

## 3. Running Experiments & Sweeps

### Single Run (`csc-train` or `scripts/train_model.sh`)
```bash
# Train and automatically evaluate the best checkpoint:
csc-train \
    --config configs/experiments/fno_film.py \
    --manifest data/v2/study50_pilots_hrmix/manifest.json \
    --workdir runs/single_test \
    --cfg.train.num_steps=10000 \
    --cfg.optim.schedule.peak=1e-3

# Or use scripts/train_model.sh to rebuild manifest + train + evaluate:
scripts/train_model.sh configs/experiments/small_cnn.py data/v2/small
```

### Multi-GPU Sweeps (`csc-sweep`)
`csc-sweep` schedules a `list[ExperimentConfig]` across a fixed `GpuPool` (`devices * jobs_per_gpu` slots) or submits them to SLURM (`--backend slurm`):
```bash
# Local multi-GPU pool:
csc-sweep \
    --sweep configs/sweeps/conditioning_ablation.py \
    --manifest data/v2/study/manifest.json \
    --workdir runs/conditioning_ablation \
    --gpus 0-7 \
    --jobs-per-gpu 2 \
    --resume

# SLURM cluster backend:
csc-sweep \
    --sweep configs/sweeps/conditioning_ablation.py \
    --manifest data/v2/study/manifest.json \
    --workdir runs/conditioning_ablation \
    --backend slurm \
    --partition a100 \
    --resume
```

### Environment Variables for `configs/sweeps/pilot_hypothesis.py`
`configs/sweeps/pilot_hypothesis.py` is parameterized via environment variables so any slice of the pilot-conditioning matrix can be launched or resumed without modifying code:

| Environment Variable | Default | Description |
|---|---|---|
| `CSC_PILOT_SCENARIO` | `"all"` | `"all"` (all 13 $C_n^2$), `"extrap"` (trains on $\le 4\times 10^{-8}$), or `"interp"` |
| `CSC_PILOT_NORM` | `"per_image_zscore"` | `"per_image_zscore"`, `"dataset_zscore"`, `"per_image_max"`, `"none"` |
| `CSC_PILOT_STEPS` | `"2000"` | Training steps per run |
| `CSC_PILOT_WARMUP` | `max(100, steps//20)` | Linear warmup steps |
| `CSC_PILOT_LR` | `"1e-3"` | Peak learning rate float (`"1e-4"`, `"3e-4"`, `"1e-3"`, `"3e-3"`, `"5e-3"`, `"1e-2"`) or `"best"` (per-backbone/arm validation-selected LR) |
| `CSC_PILOT_SEEDS` | `"0,1,2"` | Comma-separated seeds |
| `CSC_PILOT_BACKBONES` | all 10 | Comma-separated subset of `cnn,resnet,fno,convnext,shufflenet,mixer,vit,swin,funnel_vit,vmamba` |
| `CSC_PILOT_ARMS` | 5 core arms | Comma-separated arms: `plain`, `same_cn2_global`, `same_real_global`, `same_cn2_spatial`, `same_real_spatial`, `same_real_lora`, `same_real_xattn`, `same_real_xattn_rope`, `same_real_token_concat`, `same_real_token_concat_mid`, `same_real_resampled`, `same_real_bn_adapt`, `oracle_cn2`, `same_real_global_lct`, `same_real_global_fct`, `same_real_global_mean`, `same_real_global_first`, `same_real_global_mid`, `same_real_global_last` |
| `CSC_PILOT_K_MAX` | `"4"` | Maximum number of pilots $K_{\max} \in \{1, 2, 3, 4\}$ |
| `CSC_PILOT_K_TRAIN` | `"fixed"` | `"fixed"` (always $K_{\max}$) or `"uniform"` ($K \sim \mathcal{U}\{1..K_{\max}\}$) |
| `CSC_PILOT_SUBSET` | `""` | Restrict pilots to specific basis indices, e.g. `"0"` for $\mathrm{LG}_{0,1}$ only |
| `CSC_PILOT_SUBSETS` | `""` | Expand sweep across multiple single-pilot subsets, e.g. `"0,1,2,3"` |
| `CSC_PILOT_SIZE` | `"base"` | `"base"` or `"large"` ($2\times$ width / $4\times$ parameter capacity control) |
| `CSC_PILOT_WARMSTART_ROOT` | `""` | Path to plain runs directory to warm-start backbone weights from |
| `CSC_PILOT_FREEZE_BACKBONE` | `"0"` | `"1"` to freeze backbone and train only modulation/conditioning params |
| `CSC_PILOT_PHOTONS` | `""` | Shot-noise photons per frame (e.g. `"1e2"`, `"3e2"`, `"1e3"`, `"3e3"`, `"1e4"`) |
| `CSC_PILOT_EQUAL_PHOTONS` | `"0"` | `"1"` to divide per-frame photons by $1 + K_{\max}$ for conditioned arms |
| `CSC_PILOT_TAG_SUFFIX` | `""` | Appended to the study directory name under `runs/pilot_study/<scenario>_<norm><suffix>/` |
| `CSC_PILOT_INIT_SCALE` | `"0.02"` | Init scale of the modulation generators (0 = exact identity at step 0) |
| `CSC_PILOT_AUGMENT` | `"detector"` | Training augmentation (`detector` = shot noise at 1e6 photons + read noise) |
| `CSC_PILOT_READ_SIGMA` | `"0.02"` | Gaussian read-noise sigma for detector augmentation / photon runs |
| `CSC_PILOT_WORKERS` | `"0"` | Grain data-loader worker processes |
| `CSC_PILOT_EVAL_EVERY` | `"500"` | Validation interval (steps) |
| `CSC_PILOT_MULTI_QUEUE` | `""` | Named multi-block queues (e.g. `hrmix_all`) that expand several env-override blocks in one sweep; `CSC_PILOT_SIZE` cannot be set per block |

### Important Note on `sweep.db` and `config_hash`
`csc-sweep` records completed jobs in `<workdir>/sweep.db` keyed by `<job.name>-<config.config_hash>`.
- Calling `csc-sweep ... --resume` skips a job if its `<name>-<config_hash>` is marked done in `sweep.db` **or** its run directory already holds `eval/best/results.h5` and `summary.json` (`csc/launch/sweep.py`). Without `--resume`/`--retry-failed`, every job is queued again. With `--resume`, failed jobs are retried by default (`CSC_SWEEP_RETRY_FAILED=1`). Adding a config field changes `config_hash` (and reruns finished work) unless the field is registered in `HASH_TRANSPARENT_DEFAULTS` (`csc/configs/serialize.py`).
- `config_hash` hashes the `ExperimentConfig` fields (`model`, `data`, `train`, `optim`, `eval`), **not** the `--manifest` CLI path. Therefore, when training on a new dataset directory, always pass a distinct `--workdir` or `CSC_PILOT_TAG_SUFFIX` so `job.name` and its output directory are unique.
