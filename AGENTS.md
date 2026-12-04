# Agent Instructions — Conditional Signal Classification (`csc`)

This repository contains the official JAX/Flax NNX codebase, configurations, analysis notebooks, and manuscript source for *"Conditional Classification of Structured Light Propagating in Turbulent Media"* (`optics_letters/arxiv/arxiv_main.tex`).

## Repository Map

- `csc/` — Core Python package (`alphabet.py`, `cn2.py`, `registry.py`):
  - `csc/configs/` — Frozen dataclass configs (`ExperimentConfig`, `ModelConfig`, `ConditioningConfig`, `DataConfig`, `TrainConfig`, `OptimConfig`, `EvalConfig`), CLI loader (`--cfg.*`), and deterministic JSON serialization (`config_hash`).
  - `csc/models/` — Exact 10 paper backbones (`csc/models/backbones/`: `cnn`, `resnet18_gn`, `convnext`, `shufflenet`, `fno`, `mixer`, `vit`, `swin`, `funnel_vit`, `vmamba`), `ConditionedBackbone` mixin (`base.py`), `CNNSetEncoder` (`conditioning/encoders.py`), modulation & transformer layers (`layers/`), classification/multilabel heads (`heads.py`), and `build_model()` / `make_modulation_filter()` (`build.py`).
  - `csc/generate/` — 3D Von Kármán split-step Fourier wave propagator (`paraxial_wave_solver`), Laguerre–Gaussian modes, deterministic disjoint seed hashing, and `.h5.partial -> .h5` shard writer.
  - `csc/data/` — HDF5 shard reader, manifest builder, Grain input pipeline, per-image normalization, detector shot/read noise augmentation, and pilot sampling.
  - `csc/train/` — NNX training loop, Optax optimizer/schedules, Orbax `CheckpointManager` (including cross-conditioning warm-start weight transfer and frozen-backbone PEFT filtering), and SWMR HDF5/JSONL logging.
  - `csc/eval/` — `Evaluator`, metrics (accuracy, BER, SER, mutual information, calibration, selective prediction, McNemar bootstrap), HDF5 `results.h5`/`predictions.h5` writers, and JAX-free offline reader (`csc.eval.io`).
  - `csc/parallel/` & `csc/launch/` — Multi-GPU slot scheduler (`GpuPool`, SQLite `sweep.db`, Slurm backend) and CLI entrypoints (`csc-generate`, `csc-train`, `csc-eval`, `csc-sweep`, `csc-sweep-eval`).
- `configs/` — Shipped data views (`configs/data/study50_pilots.py`, `smoke64.py`), single-run examples (`configs/experiments/`), and the paper sweep generator (`configs/sweeps/pilot_hypothesis.py` + `best_lrs.json`).
- `scripts/` — Single-run helper (`scripts/train_model.sh`), results indexer (`scripts/build_results_index.py`), and paper generation/evaluation/table/diagnostics/audit scripts (`scripts/paper/`, orchestrated by `scripts/paper/reproduce_all.sh`; documented in `scripts/README.md`).
- `notebooks/` — Offline analysis (`01_offline_analysis.ipynb`), dataset explorer (`02_dataset_explorer.ipynb`), ShuffleNet-V2 checkpoint inference (`03_shufflenet_inference_colab.ipynb`), and self-contained simple classification demo (`04_simple_classification.ipynb`).
- `optics_letters/` — Clean arXiv manuscript (`optics_letters/arxiv/arxiv_main.{tex,bbl,pdf}`, `reference.bib`, `figures/`), `arxiv_submission.tar.gz`, numbered figure-plotting scripts (`optics_letters/scripts/fig*.py`, documented in `optics_letters/scripts/README.md`), and generated JSON/PDF/PNG/TeX artifacts (`optics_letters/figures/`).
- `.agents/skills/` — Agent skills for working with this codebase (`csc-codebase`) and reproducing every paper result (`reproduce-paper`).

## Non-Negotiable Physics & Code Invariants

1. **Uniform numerical grid:** All publication datasets use the single uniform `1000 × 1000 × 200` split-step Fourier grid (`dx = 50 µm`, `dz = 1.25 cm`, `Z = 2.5 m`, `pml_width = 40`, `sensor_pool = 20` -> `50 × 50` detector pixels) across all 13 $C_n^2$ levels (`4.4e-10` to `8.0e-8` $\mathrm{m}^{-2/3}$). The canonical dataset family is `lg15/res50_bin20` (`data/v2/study50_pilots_hrmix/`).
2. **Exact paper model & conditioning scope:**
   - **10 backbones:** `cnn`, `resnet18_gn`, `convnext`, `shufflenet`, `fno`, `mixer`, `vit`, `swin`, `funnel_vit`, `vmamba`.
   - **7 conditioning mechanisms:** `none`, `film`, `adaln`, `adaln_zero`, `token_concat`, `token_concat_mid`, `channel_concat`.
   - **2 reference encoders:** `cnn_deepsets`, `cnn_mean` (alias `shared_backbone`).
3. **Model contracts (`tests/test_models_backbones.py`):**
   - Inputs are NHWC `(B, H, W, C)`; references are `(B, K, H, W, C)` with boolean `cond_mask` `(B, K)` and integer `cond_chars` `(B, K)`.
   - `ModelOutput.logits` are always raw unnormalised logits (never `log_softmax`).
   - `init_scale == 0.0` must produce exact numerical identity with `mechanism="none"` at step 0.
   - Masked pilot slots (`cond_mask == False`) must have zero effect on outputs; set encoders must be permutation-invariant over `K` and batch-independent over `B` (use `GroupNorm`, never `BatchNorm`).
4. **Checkpoint & hash compatibility (`csc/configs/serialize.py`):**
   - Adding a config field changes `config_hash` unless registered in `HASH_TRANSPARENT_DEFAULTS`.
   - `_LEGACY_IGNORED_FIELDS` preserves deserialization of saved checkpoints on disk; do not remove entries without checking existing `runs/`.
5. **Test-enforced repository rules:**
   - `tests/test_docs.py` verifies every relative link, backticked path (`csc/`, `configs/`, `scripts/`, `tests/`), `csc-*` CLI command, `test_*` name, and `lg15/...` dataset name in `README.md`, `AGENTS.md`, and `.agents/skills/**/*.md` exists.
   - `tests/test_shipped_configs.py` imports and validates every config under `configs/`.
   - `tests/test_notebooks.py` enforces that all committed `notebooks/*.ipynb` have empty `outputs` and `execution_count: null`.

## Common Commands

```bash
# Run unit tests (fast CPU suite) and linter
JAX_PLATFORMS=cpu pytest -q -m "not slow"
ruff check --select F,E9,W,I --ignore F722 csc/ configs/ scripts/ optics_letters/scripts/ tests/

# Train & evaluate a single example model (ResNet-18 with K=4 channel concat)
scripts/train_model.sh configs/experiments/resnet_channel_concat.py data/v2/study50_pilots_hrmix

# Inspect or run any stage of full paper reproduction
STAGES=figures scripts/paper/reproduce_all.sh
GPUS=0-7 JOBS_PER_GPU=2 scripts/paper/reproduce_all.sh
```

## Available Skills

Before performing substantial codebase modifications or reproducing paper experiments, read the relevant skill:
- **Codebase usage, model/config authoring, checkpoints, evaluation & plotting:** `.agents/skills/csc-codebase/SKILL.md`
- **End-to-end paper replication (data generation -> 2,275 training runs -> evals -> figures/tables -> arXiv PDF):** `.agents/skills/reproduce-paper/SKILL.md`
