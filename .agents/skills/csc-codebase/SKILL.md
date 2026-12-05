---
name: csc-codebase
description: >-
  Comprehensive guide and runbook for interacting with the Conditional Signal Classification (csc)
  codebase. Use this skill whenever the user asks where models, datasets, or configs live; how to
  generate turbulence/pilot datasets; how to implement a new backbone, conditioning mechanism, or
  reference encoder; how to configure, launch, or resume training runs and multi-GPU sweeps; how to
  load Orbax checkpoints for inference or warm-starting; or how to run evaluations, read
  results.h5/predictions.h5, and create analysis plots.
---

# Conditional Signal Classification (`csc`) Codebase Guide

`csc` is a config-driven **JAX + Flax NNX + Optax + Orbax + Grain** codebase for classifying optical Laguerre–Gaussian ($\mathrm{LG}_{p,\ell}$) modal superpositions propagated through simulated 3D Von Kármán turbulence ($C_n^2 \in [4.4\times 10^{-10}, 8.0\times 10^{-8}]\,\mathrm{m}^{-2/3}$), with optional conditioning on $K$ matched pilot channel measurements.

For full paper replication instructions, see `.agents/skills/reproduce-paper/SKILL.md`.
For deep-dive templates and full schemas, consult the companion reference manuals:
- [references/models_and_conditioning.md](./references/models_and_conditioning.md) — Templates for adding backbones, conditioning mechanisms, and reference encoders.
- [references/configs_and_data_generation.md](./references/configs_and_data_generation.md) — Configuration dataclasses, CLI overrides, dataset generation, and sweep variables.
- [references/evaluation_checkpoints_and_plotting.md](./references/evaluation_checkpoints_and_plotting.md) — Restoring Orbax checkpoints, running `csc-eval` / `csc-sweep-eval`, reading `results.h5` & `predictions.h5` with `csc.eval.io`, and plotting results.

---

## 1. Repository Map

```text
csc/
├── alphabet.py              # Symbol alphabet (2^M - 1 = 15 binary subset code over 4 LG modes, or dictionary)
├── cn2.py                   # Canonical 13-level Cn2 turbulence grid & holdout splits
├── registry.py              # Name -> class registries: MODELS and DATASETS
├── configs/
│   ├── base.py              # ScheduleConfig (Cosine, Constant, Exp, WarmupConstant), OptimConfig, TrainConfig
│   ├── data.py              # DataConfig, NormaliseConfig, MixtureConfig, AugmentConfig
│   ├── model.py             # ModelConfig, ConditioningConfig, HeadConfig, mechanism/encoder/scope enums
│   ├── experiment.py        # ExperimentConfig, EvalConfig, cross-field & dataset validation
│   ├── loader.py            # Python config/sweep module loading & --cfg.* CLI dot-path overrides
│   └── serialize.py         # JSON serialization, HASH_TRANSPARENT_DEFAULTS & content-addressed config_hash
├── models/
│   ├── protocol.py          # Classifier protocol & ModelOutput(logits, mode_logits, cond_embedding, cn2_pred)
│   ├── build.py             # build_model(), available_models(), parameter_count(), make_modulation_filter()
│   ├── heads.py             # ClassificationHead (15-way softmax logits) & MultilabelHead (4-bit BCE)
│   ├── backbones/
│   │   ├── base.py          # ConditionedBackbone mixin (setup_conditioning, encode_cond, concat_references, predict_cn2)
│   │   ├── cnn.py           # cnn (CNNConfig)
│   │   ├── resnet.py        # resnet18_gn (ResNetConfig)
│   │   ├── convnext.py      # convnext (ConvNeXtConfig)
│   │   ├── shufflenet.py    # shufflenet (ShuffleNetV2Config)
│   │   ├── fno.py           # fno (FNO2DConfig)
│   │   ├── mixer.py         # mixer (MixerConfig)
│   │   ├── vit.py           # vit (ViTConfig)
│   │   ├── swin.py          # swin (SwinConfig)
│   │   ├── funnel_vit.py    # funnel_vit (FunnelViTConfig)
│   │   └── vmamba.py        # vmamba (VMambaConfig — 2D selective scan SS2D)
│   ├── conditioning/
│   │   └── encoders.py      # CNNSetEncoder (cnn_deepsets, cnn_mean) & build_encoder()
│   └── layers/              # conv.py, mlp.py, patch.py, attention.py, modulation.py (FiLM, AdaLN, AdaLNZeroGates)
├── generate/                # Paraxial wave solver integration: config.py, lg.py, medium.py, simulate.py, seeds.py, writer.py, run.py, coarsen.py
├── data/                    # format.py, sources.py, manifest.py, registry.py, memmap.py, pool.py, stats.py, transforms.py, augment.py, conditioning.py, pipeline.py
├── train/                   # trainer.py, steps.py, losses.py, checkpoint.py (Orbax), logging.py, workdir.py
├── eval/                    # evaluator.py, predict.py, writer.py, io.py (JAX-free HDF5 reader), metrics/
├── parallel/                # GpuPool, Scheduler, LocalBackend, SlurmBackend, SweepState (SQLite sweep.db)
└── launch/                  # CLI entrypoints: generate.py, train.py, eval.py, sweep.py, sweep_eval.py

configs/
├── _base.py                 # Shared ExperimentConfig defaults (lg15/res50_bin20, 10k steps, AdamW + cosine)
├── data/                    # Dataset view registrations: study50_pilots.py (lg15/res50_bin20), smoke64.py
├── experiments/             # Single-run examples: resnet_plain.py, resnet_channel_concat.py, resnet_film.py, vit_token_concat.py, smoke_cnn.py
└── sweeps/                  # Paper sweep generator (pilot_hypothesis.py) + validation-selected LRs (best_lrs.json)

scripts/
├── README.md                # Guide to every training, generation, evaluation, table, and audit script
├── train_model.sh           # Single-command manifest rebuild + csc-train + csc-eval
├── build_results_index.py   # Summarize all results.h5 under a directory into markdown & JSON
└── paper/                   # Paper pipeline (reproduce_all.sh, generators, evals, tables, diagnostics, audit)

optics_letters/
├── arxiv/                   # Clean arXiv manuscript source (arxiv_main.{tex,bbl,pdf}, reference.bib, figures/)
├── scripts/                 # Numbered figure-plotting scripts (fig01..fig19, _common.py, README.md)
└── figures/                 # Generated PDF/PNG/JSON/TeX figure and table artifacts

notebooks/
├── 01_offline_analysis.ipynb            # Offline analysis and plotting of results.h5 / predictions.h5 (no JAX)
├── 02_dataset_explorer.ipynb            # Visualizing LG modes, superpositions, turbulence shards, and pilots
├── 03_shufflenet_inference_colab.ipynb  # Checkpoint loading, live ShuffleNet-V2 inference, and confusion matrices
└── 04_simple_classification.ipynb       # Self-contained simple optical-beam classification tutorial
```

---

## 2. Models & Conditioning Architecture

All models live under `csc/models/` and satisfy the `Classifier` protocol (`csc/models/protocol.py`):
- **Input layout:** Batch-first `NHWC` (`(B, H, W, C)` where `C=1` for `intensity`/`amplitude`/`log_intensity`, or `C=2` for `complex_2ch`).
- **Conditioning inputs:** Passed as keyword arguments (`cond`, `cond_mask`, `cond_scalar`, `cond_pool`, `cond_index`, `cond_chars`) or packed into a `cond` dict.
  - `cond`: `(B, K, H, W, C)` pilot/reference images padded to `k_max`.
  - `cond_mask`: `(B, K)` boolean mask (`True` for valid slots, `False` for padded slots).
  - `cond_chars`: `(B, K)` integer pilot basis indices (`0..3` for the 4 basis modes, or `-1` if unknown/masked).
- **Output:** `ModelOutput(logits=..., mode_logits=..., cond_embedding=..., cn2_pred=...)` where `logits` has shape `(B, num_classes)` (**raw unnormalised logits**, never `log_softmax`).

### Registered Paper Backbones (`csc/models/backbones/`)

| Registry Name | Config Class | File | Supported Conditioning Mechanisms |
|---|---|---|---|
| `cnn` | `CNNConfig` | `csc/models/backbones/cnn.py` | `none`, `film`, `channel_concat` |
| `resnet18_gn` | `ResNetConfig` | `csc/models/backbones/resnet.py` | `none`, `film`, `channel_concat` |
| `convnext` | `ConvNeXtConfig` | `csc/models/backbones/convnext.py` | `none`, `film`, `channel_concat` |
| `shufflenet` | `ShuffleNetV2Config` | `csc/models/backbones/shufflenet.py` | `none`, `film`, `channel_concat` |
| `fno` | `FNO2DConfig` | `csc/models/backbones/fno.py` | `none`, `film`, `channel_concat` |
| `mixer` | `MixerConfig` | `csc/models/backbones/mixer.py` | `none`, `film`, `channel_concat` |
| `vit` | `ViTConfig` | `csc/models/backbones/vit.py` | `none`, `adaln`, `adaln_zero`, `token_concat`, `token_concat_mid`, `channel_concat` |
| `swin` | `SwinConfig` | `csc/models/backbones/swin.py` | `none`, `adaln`, `adaln_zero`, `token_concat`, `channel_concat` |
| `funnel_vit` | `FunnelViTConfig` | `csc/models/backbones/funnel_vit.py` | `none`, `adaln`, `adaln_zero`, `token_concat`, `channel_concat` |
| `vmamba` | `VMambaConfig` | `csc/models/backbones/vmamba.py` | `none`, `film`, `adaln_zero`, `token_concat`, `channel_concat` |

---

## 3. Data Generation

- **Physics & writer modules:** `csc/generate/config.py`, `lg.py`, `medium.py`, `simulate.py`, `seeds.py`, `writer.py`, `run.py`, `coarsen.py`.
- **Publication dataset (`lg15/res50_bin20`):** Generated on a uniform `1000 × 1000 × 200` grid (`dx = 50 µm`, `dz = 1.25 cm`, `Z = 2.5 m`, `pml_width = 40`, `20 × 20` intensity binning -> `50 × 50` pixels, `n_pilots = 4`) via:
  ```bash
  # Main 39 shards (13 Cn2 levels x train/val/test):
  python scripts/paper/gen_exact_dataset.py --gpus 0,1,2,3,4,5,6,7

  # Partial-coherence shards (rho in {0, 0.5, 0.9, 0.99}):
  python scripts/paper/gen_e7_rho_data.py --gpus 0,1,2,3,4,5,6,7 --test-only
  ```
- **General CLI (`csc-generate`):** For custom grids, alphabets (`subsets` or `single_mode`), or tiny `smoke` plumbing datasets:
  ```bash
  csc-generate --estimate --preset study --train 200 --val 50 --test 50
  csc-generate --all --out-dir data/v2/smoke --preset smoke --train 4 --val 2 --test 2 --pilots 4
  ```
- **Rebuild `manifest.json`:**
  ```bash
  python -c "from csc.data.manifest import build_manifest; build_manifest('data/v2/study50_pilots_hrmix', require_seed_ranges=True).save('data/v2/study50_pilots_hrmix/manifest.json')"
  ```

---

## 4. Implementing a New Backbone or Conditioning Method

See [references/models_and_conditioning.md](./references/models_and_conditioning.md) for complete copy-paste templates.

### Adding a New Backbone (4 Steps)
1. **Create `csc/models/backbones/<my_net>.py`:**
   - Decorate a frozen `MyNetConfig(ModelConfig)` with `@MODELS.register("my_net")`, implementing `name`, `supports`, `validate_for_input(height, width)`, and `build(*, rngs)`.
   - Implement `MyNet(ConditionedBackbone)`: call `self.setup_conditioning(...)` and `build_head(...)` in `__init__`; in `__call__`, call `self.unpack_conditioning(...)`, `self.encode_cond(...)`, `self.concat_references(...)`, apply stage modulation (`FiLM`/`AdaLN`/`AdaLNZeroGates`), and return `ModelOutput(...)`.
2. **Import the module in `csc/models/build.py`** so `@MODELS.register` runs at import time.
3. **Add a `SMALL` config entry in `tests/test_models_backbones.py`** (and `tests/test_tasks.py`).
4. **Run the automated backbone contract suite:**
   ```bash
   JAX_PLATFORMS=cpu pytest tests/test_models_backbones.py -k my_net
   ```

---

## 5. Configurations, Training & Sweeps

- **Single run (`csc-train` or `scripts/train_model.sh`):** Any nested field can be overridden via `--cfg.<dot.path>=<value>`:
  ```bash
  csc-train \
      --config configs/experiments/resnet_channel_concat.py \
      --manifest data/v2/study50_pilots_hrmix/manifest.json \
      --workdir runs/resnet_channel_concat \
      --cfg.optim.schedule.peak=3e-3 \
      --cfg.train.num_steps=10000

  # Or rebuild manifest + train + eval in one command:
  scripts/train_model.sh configs/experiments/resnet_channel_concat.py data/v2/study50_pilots_hrmix
  ```
- **Multi-GPU sweep (`csc-sweep`):** Tracks jobs in `<workdir>/sweep.db` keyed by `<name>-<config_hash>`:
  ```bash
  # Dry-run to inspect resolved jobs:
  CSC_PILOT_MULTI_QUEUE=hrmix_core_all csc-sweep \
      --sweep configs/sweeps/pilot_hypothesis.py \
      --manifest data/v2/study50_pilots_hrmix/manifest.json --dry-run

  # Launch / resume on 8 GPUs (ALWAYS pass --resume to skip finished runs):
  CSC_PILOT_MULTI_QUEUE=hrmix_core_all csc-sweep \
      --sweep configs/sweeps/pilot_hypothesis.py \
      --manifest data/v2/study50_pilots_hrmix/manifest.json \
      --gpus 0-7 --jobs-per-gpu 2 --resume
  ```

---

## 6. Loading Checkpoints, Evaluation & Offline Analysis

### Restoring an Orbax Checkpoint in Python
```python
from pathlib import Path
from flax import nnx
from csc.configs.serialize import read_json
from csc.models.build import build_model
from csc.train.checkpoint import CheckpointManager

run_dir = Path(
  "runs/pilot_study/all_per_image_zscore_10k_hrmix/shufflenet/same_real_spatial/seed0/<run_id>"
)
config = read_json(run_dir / "config.json")
model = build_model(config.model, rngs=nnx.Rngs(config.train.seed))
record = CheckpointManager(run_dir / "checkpoints").restore_named(model, "best")
model.eval()
print(f"Loaded step {record.get('step')} with val metric {record.get('value'):.4f}")
```

### Running Evaluation (`csc-eval` & `csc-sweep-eval`)
```bash
# Standard evaluation on the best checkpoint:
csc-eval --run <run_dir> --manifest data/v2/study50_pilots_hrmix/manifest.json --checkpoint best

# Diagnostic variants (ALWAYS pass --name so eval/best/results.h5 is not overwritten):
csc-eval --run <run_dir> --manifest data/v2/study50_pilots_hrmix/manifest.json \
    --checkpoint best --k 2 --name best_k2 --register configs/sweeps/pilot_hypothesis.py
csc-eval --run <run_dir> --manifest data/v2/study50_pilots_hrmix/manifest.json \
    --checkpoint best --shuffle-pilots --shuffle-seed 0 --name best_shuffled --register configs/sweeps/pilot_hypothesis.py
csc-eval --run <run_dir> --manifest data/v2/study50_pilots_hrmix/manifest.json \
    --checkpoint best --photons 100 --read-sigma 0.02 --name best_phot1e2 --register configs/sweeps/pilot_hypothesis.py
```

### Reading Results Offline (`csc.eval.io` — No JAX Required)
```python
from csc.eval.io import scan, load_results, select, pivot, load_confusion, paired_correctness

runs = scan("runs/pilot_study/all_per_image_zscore_10k_hrmix")
table = load_results(list(runs["path"]))
acc = select(table, metric="accuracy", model="resnet18_gn")
cn2, run_ids, matrix = pivot(acc, index="cn2", column="run_id", value="value")
```
See [references/evaluation_checkpoints_and_plotting.md](./references/evaluation_checkpoints_and_plotting.md) and `notebooks/01_offline_analysis.ipynb` for full examples.
