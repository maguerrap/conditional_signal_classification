---
name: csc-codebase
description: >-
  Comprehensive guide and runbook for interacting with the Conditional Signal Classification (csc)
  codebase. Use this skill whenever the user asks where models, datasets, or configs live; how to
  generate turbulence/pilot datasets or pack memmaps; how to implement a new backbone, conditioning
  mechanism, or reference encoder; how to configure, launch, or resume training runs and multi-GPU
  sweeps; how to load Orbax checkpoints for inference or warm-starting; or how to run evaluations,
  read results.h5/predictions.h5, and create analysis plots.
---

# Conditional Signal Classification (`csc`) Codebase Guide

`csc` is a config-driven **JAX + Flax NNX + Optax + Orbax + Grain** codebase for classifying optical Laguerre–Gaussian ($\mathrm{LG}_{p,\ell}$) modal superpositions propagated through simulated atmospheric/underwater optical turbulence ($C_n^2 \in [4.4\times 10^{-10}, 8.0\times 10^{-8}]\,\mathrm{m}^{-2/3}$), with optional conditioning on $K$ reference/pilot channel measurements.

For deep-dive templates and full schemas, consult the companion reference manuals:
- [references/models_and_conditioning.md](./references/models_and_conditioning.md) — Full templates for adding backbones, conditioning mechanisms, and reference encoders.
- [references/configs_and_data_generation.md](./references/configs_and_data_generation.md) — Complete configuration dataclasses, CLI overrides, dataset generation, and memmap packing.
- [references/evaluation_checkpoints_and_plotting.md](./references/evaluation_checkpoints_and_plotting.md) — Restoring Orbax checkpoints, running `csc-eval` (and `python -m csc.launch.sweep_eval`), reading `results.h5` & `predictions.h5` with `csc.eval.io`, and plotting results.

---

## 1. Repository Map

```text
csc/
├── alphabet.py              # Symbol alphabet (2^M - 1 = 15 binary subset code over 4 LG modes, or dictionary)
├── cn2.py                   # Canonical 13-level Cn2 turbulence grid & interpolation/extrapolation holdout splits
├── registry.py              # Name -> class registries: MODELS and DATASETS
├── configs/
│   ├── base.py              # ScheduleConfig (Cosine, Constant, Exp, WarmupConstant), OptimConfig, TrainConfig
│   ├── data.py              # DataConfig, NormaliseConfig, MixtureConfig, AugmentConfig
│   ├── model.py             # ModelConfig, ConditioningConfig, HeadConfig, mechanism/encoder/scope enums
│   ├── experiment.py        # ExperimentConfig, EvalConfig, cross-field & dataset validation
│   ├── loader.py            # Python config/sweep module loading & --cfg.* CLI dot-path overrides
│   └── serialize.py         # JSON serialization & content-addressed config_hash
├── models/
│   ├── protocol.py          # Classifier protocol & ModelOutput(logits, mode_logits, cond_embedding, cn2_pred)
│   ├── build.py             # build_model(), available_models(), parameter_count(), make_modulation_filter()
│   ├── heads.py             # ClassificationHead (15-way softmax logits) & MultilabelHead (4-bit BCE)
│   ├── backbones/
│   │   ├── base.py          # ConditionedBackbone mixin (setup_conditioning, encode_cond, concat_references, adapt_input)
│   │   ├── cnn.py           # cnn (CNNConfig)
│   │   ├── resnet.py        # resnet18_gn (ResNetConfig)
│   │   ├── convnext.py      # convnext (ConvNeXtConfig)
│   │   ├── fno.py           # fno (FNO2DConfig)
│   │   ├── shufflenet.py    # shufflenet (ShuffleNetV2Config)
│   │   ├── mixer.py         # mixer (MixerConfig)
│   │   ├── modal_projection.py # modal_projection (ModalProjectionConfig)
│   │   ├── vit.py           # vit (ViTConfig)
│   │   ├── swin.py          # swin (SwinConfig)
│   │   ├── funnel_vit.py    # funnel_vit (FunnelViTConfig)
│   │   └── vmamba.py        # vmamba (VMambaConfig — 2D selective scan SS2D)
│   ├── conditioning/
│   │   ├── encoders.py      # CNNSetEncoder (cnn_mean, cnn_deepsets), OracleCn2Encoder, build_encoder()
│   │   ├── lct.py           # LightweightConditioningTransformer (lct)
│   │   ├── fct.py           # FunnelConditioningTransformer (fct)
│   │   ├── hypernet.py      # ConditionalLoRA (hypernet_lora)
│   │   └── resampler.py     # PerceiverResampler (token_concat_resampled)
│   └── layers/              # conv.py, mlp.py, patch.py, attention.py, modulation.py (FiLM, AdaLN, AdaLNZeroGates), rope2d.py
├── generate/                # Paraxial wave solver integration: config.py, lg.py, medium.py, simulate.py, seeds.py, writer.py, run.py, coarsen.py
├── data/                    # format.py, sources.py (HDF5 reader), manifest.py, registry.py, memmap.py, pool.py, stats.py, transforms.py, augment.py, conditioning.py, pipeline.py
├── train/                   # trainer.py, steps.py, losses.py, checkpoint.py (Orbax), logging.py, workdir.py
├── eval/                    # evaluator.py, predict.py, writer.py, io.py (JAX-free HDF5 reader), metrics/
├── parallel/                # GpuPool, Scheduler, LocalBackend, SlurmBackend, SweepState (SQLite sweep.db)
└── launch/                  # CLI entrypoints: generate.py, train.py, eval.py, sweep.py, sweep_eval.py

configs/
├── data/                    # Dataset view registrations (study50_pilots.py, study500.py, small256.py, smoke64.py, res50/res100/res500_all_cn2.py)
├── experiments/             # Single-run ExperimentConfig files (get_config() -> ExperimentConfig)
└── sweeps/                  # Multi-run sweep definitions (get_sweep() -> list[ExperimentConfig])

scripts/
├── generate_dataset.sh      # Resumable multi-GPU HDF5 shard generation driver
├── pack_memmap.py           # Coarsen & pack HDF5 shards into float16 memmaps for fast training
├── train_model.sh           # Single-command manifest rebuild + csc-train + csc-eval
├── run_study.sh             # End-to-end pipeline driver (generate -> verify -> pack -> train -> eval)
├── compare_pairs.py         # Paired McNemar & binomial sign-test analysis across architectures
├── build_results_index.py   # Summarize all results.h5 under a directory into markdown & JSON
├── bench_pipeline.py        # Benchmark data pipeline throughput and per-stage cost
├── study_conditioning/      # Step-by-step shell runbook for the multi-resolution conditioning study
└── paper/                   # Optics Letters figures/tables + experiment queues (plot_*.py, table_*.py, eval_many.py, run_*.sh)

notebooks/
├── 01_offline_analysis.ipynb        # Offline analysis and plotting of results.h5 / predictions.h5 (no JAX needed)
├── 02_dataset_explorer.ipynb        # Visualizing LG modes, superpositions, turbulence shards, and coarsening
└── 03_shufflenet_inference_colab.ipynb # Self-contained checkpoint loading, live inference, and confusion matrices
```

---

## 2. Where the Models Live & How They Work

All models live under `csc/models/` and satisfy the `Classifier` protocol (`csc/models/protocol.py`):
- **Input layout:** Batch-first `NHWC` (`(B, H, W, C)` where `C=1` for `intensity`/`amplitude`/`log_intensity`, or `C=2` for `complex_2ch`).
- **Conditioning inputs:** Passed as keyword arguments (`cond`, `cond_mask`, `cond_scalar`, `cond_pool`, `cond_index`, `cond_chars`) or packed into a `cond` dict.
  - `cond`: `(B, K, H, W, C)` reference/pilot images padded to `k_max`.
  - `cond_mask`: `(B, K)` boolean/float mask (`1` for valid slots, `0` for padded slots).
  - `cond_chars`: `(B, K)` integer pilot basis indices (`0..3` for the 4 basis modes, or `-1` if unknown/masked).
- **Output:** `ModelOutput(logits=..., mode_logits=..., cond_embedding=..., cn2_pred=...)` where `logits` has shape `(B, num_classes)` (**raw unnormalised logits**, never `log_softmax`).

### Registered Backbones (`csc/models/backbones/`)

| Registry Name | Config Class | File | Supported Conditioning Mechanisms |
|---|---|---|---|
| `cnn` | `CNNConfig` | `csc/models/backbones/cnn.py` | `none`, `film`, `channel_concat`, `oracle_cn2`, `bn_adapt`, `hypernet_lora` |
| `resnet18_gn` | `ResNetConfig` | `csc/models/backbones/resnet.py` | `none`, `film`, `channel_concat`, `oracle_cn2`, `bn_adapt`, `hypernet_lora` |
| `convnext` | `ConvNeXtConfig` | `csc/models/backbones/convnext.py` | `none`, `film`, `channel_concat`, `oracle_cn2`, `bn_adapt`, `hypernet_lora` |
| `fno` | `FNO2DConfig` | `csc/models/backbones/fno.py` | `none`, `film`, `channel_concat`, `oracle_cn2`, `bn_adapt`, `hypernet_lora` |
| `shufflenet` | `ShuffleNetV2Config` | `csc/models/backbones/shufflenet.py` | `none`, `film`, `channel_concat`, `oracle_cn2`, `bn_adapt`, `hypernet_lora` |
| `mixer` | `MixerConfig` | `csc/models/backbones/mixer.py` | `none`, `film`, `channel_concat`, `oracle_cn2`, `bn_adapt`, `hypernet_lora` |
| `modal_projection` | `ModalProjectionConfig` | `csc/models/backbones/modal_projection.py` | `none`, `film`, `oracle_cn2`, `bn_adapt`, `hypernet_lora` |
| `vit` | `ViTConfig` | `csc/models/backbones/vit.py` | `none`, `adaln`, `adaln_zero`, `xattn`, `xattn_rope`, `token_concat`, `token_concat_resampled`, `channel_concat`, `oracle_cn2`, `bn_adapt`, `hypernet_lora` |
| `swin` | `SwinConfig` | `csc/models/backbones/swin.py` | `none`, `adaln`, `adaln_zero`, `channel_concat`, `oracle_cn2`, `bn_adapt`, `hypernet_lora` |
| `funnel_vit` | `FunnelViTConfig` | `csc/models/backbones/funnel_vit.py` | `none`, `adaln`, `adaln_zero`, `channel_concat`, `oracle_cn2`, `bn_adapt`, `hypernet_lora` |
| `vmamba` | `VMambaConfig` | `csc/models/backbones/vmamba.py` | `none`, `film`, `adaln_zero`, `channel_concat`, `oracle_cn2`, `bn_adapt`, `hypernet_lora` |

---

## 3. Data Generation & Memmap Packing

### Where the Generation Code Lives
- **Physics & configuration:** `csc/generate/config.py` (`GenerateConfig`, `PRESETS`), `csc/generate/lg.py` (Laguerre–Gaussian mode profiles $\mathrm{LG}_{p,\ell}$), `csc/generate/medium.py` (Von Kármán phase screens, correlated pilot/symbol media via `pilot_rho`), `csc/generate/simulate.py` (vmapped split-step Fourier propagation via `paraxial_wave_solver`), `csc/generate/seeds.py` (deterministic disjoint seed hashing), `csc/generate/writer.py` (streaming `.h5.partial` -> `.h5` shard writer).
- **CLI Entrypoint:** `csc-generate` (`csc/launch/generate.py`).

### Generating Datasets

1. **Estimate size and solver work before running:**
   ```bash
   csc-generate --estimate --preset study --train 200 --val 50 --test 50
   ```
2. **Generate standard presets via `scripts/generate_dataset.sh`:**
   ```bash
   # Syntax: GPUS=<devices> scripts/generate_dataset.sh <preset> <train> <val> <test> <outdir>
   # (the script reads only these five positional arguments; extra flags are silently ignored)
   GPUS=0-7 scripts/generate_dataset.sh small 20 6 6 data/v2/small
   GPUS=0-15 scripts/generate_dataset.sh study 200 50 50 data/v2/study

   # Pilots (for scope="same_realization") need csc-generate directly, with --pilots:
   XLA_PYTHON_CLIENT_PREALLOCATE=false python -m csc.launch.generate --all --out-dir data/v2/small_pilots \
       --preset small --train 20 --val 6 --test 6 --pilots 4 --gpus 0-7 --jobs-per-gpu 1
   # (--pilot-rho in [0,1] correlates the pilots' medium with the symbol's; 1.0 = same realization)
   ```
3. **Rebuild `manifest.json` for an existing shard directory** (there is no CLI flag; this is what `scripts/train_model.sh` does, and it overwrites `manifest.json`):
   ```bash
   python -c "from csc.data.manifest import build_manifest; build_manifest('data/v2/study', require_seed_ranges=True).save('data/v2/study/manifest.json')"
   ```
4. **Pack HDF5 shards into float16 memmaps for high-throughput training (`scope="same_cn2"` or `plain`):**
   ```bash
   python scripts/pack_memmap.py \
       --manifest data/v2/study/manifest.json \
       --dataset lg15/res500_bin1/train/all_cn2 \
       --resolution 100 \
       --out data/packs/study_100/train
   ```
   *(Note: Packs store only the coarsened real observable and cannot serve `scope="same_realization"` pilot beams; pilot studies read HDF5 shards directly.)*

---

## 4. Implementing a New Backbone or Conditioning Method

See [references/models_and_conditioning.md](./references/models_and_conditioning.md) for complete copy-paste templates.

### Adding a New Backbone (4 Steps)
1. **Create `csc/models/backbones/<my_net>.py`:**
   - Define `@MODELS.register("my_net")` on a frozen dataclass `MyNetConfig(ModelConfig)` implementing `name`, `supports`, `validate_for_input(height, width)`, and `build(*, rngs)`.
   - Define `MyNet(ConditionedBackbone)`:
     - In `__init__`: call `self.setup_conditioning(config.conditioning, in_channels, rngs=rngs, feature_dim=...)` and `self.head = build_head(config.head, feature_dim, config.num_classes, rngs=rngs)`. If supporting `channel_concat`, widen the first convolution's input channels by `in_channels * (1 + config.conditioning.k_max)`. If supporting `film`/`adaln`/`adaln_zero`, resolve active stage indices via `config.conditioning.resolve_stages(num_stages)`.
     - In `__call__(self, x, *, cond=None, cond_mask=None, cond_scalar=None, cond_pool=None, cond_index=None, cond_chars=None, train=False) -> ModelOutput`:
       1. Unpack conditioning via `self.unpack_conditioning(...)`.
       2. Compute pooled code via `code = self.encode_cond(...)`.
       3. Apply input-level conditioning via `x = self.adapt_input(x, cond, cond_mask)` and `x = self.concat_references(x, cond, cond_mask)`.
       4. Run stages, applying `FiLM` / `AdaLN` / `AdaLNZeroGates` when `code is not None`.
       5. Pool features and apply `features = self.condition_features(features, code)`.
       6. Return `ModelOutput(logits=logits, mode_logits=mode_logits, cond_embedding=code, cn2_pred=self.predict_cn2(code, train=train))`.
2. **Import the module in `csc/models/build.py`** so `@MODELS.register` executes on import.
3. **Add a `SMALL` config entry in `tests/test_models_backbones.py`** (enforced by `test_every_registered_model_has_a_small_test_config`).
4. **Run the automated backbone test suite:**
   ```bash
   pytest tests/test_models_backbones.py -k my_net
   ```

### Adding a New Conditioning Mechanism or Reference Encoder
- **New Injection Mechanism:**
  1. Add its name to `CONDITIONING_MECHANISMS` in `csc/configs/model.py` (and to `REFERENCE_ALIGNED_MECHANISMS` if it consumes spatial/token references rather than a pooled vector).
  2. Implement the module in `csc/models/layers/modulation.py` or `csc/models/conditioning/`. **Critical invariant:** when `init_scale == 0.0`, the conditional model at step 0 must be numerically identical to its unconditional `mechanism="none"` twin.
  3. Wire into `ConditionedBackbone` (`csc/models/backbones/base.py`) or the target backbones, and add its parameter name keywords to `is_modulation_param` / `make_modulation_filter` in `csc/models/build.py` so `freeze_backbone=True` trains it properly.
  4. Add the mechanism name to `supports` on each supporting `ModelConfig` subclass.
- **New Reference Encoder:**
  1. Add its name to `REFERENCE_ENCODERS` in `csc/configs/model.py`.
  2. Implement an `nnx.Module` in `csc/models/conditioning/` taking `(cond, cond_mask, cond_chars=None, *, train=False)` of shape `(B, K, H, W, C)` and returning `(B, embed_dim)`. **Critical invariants:** must be permutation-invariant over axis `1` (`K`) and must exclude masked slots (`cond_mask == 0`) rather than averaging zeros.
  3. Wire into `build_encoder()` in `csc/models/conditioning/encoders.py`.

---

## 5. Configurations & Running Experiments

### Configuration Format (`csc/configs/` & `configs/`)
Every config is a **frozen Python dataclass** (`ExperimentConfig` at the root):
- `ExperimentConfig`: `name`, `model` (`ModelConfig`), `data` (`DataConfig`), `train` (`TrainConfig`), `optim` (`OptimConfig`), `eval` (`EvalConfig`), `tags`, `workdir_root`.
- Single-experiment files live in `configs/experiments/*.py` and define `get_config() -> ExperimentConfig`.
- Dataset view files live in `configs/data/*.py` (`study50_pilots.py`, `study500.py`, `small256.py`, `smoke64.py`, `res50/res100/res500_all_cn2.py`), register dataset views in `DATASETS`, and define `get_config() -> DataConfig`.
- Sweep files live in `configs/sweeps/*.py` and define `get_sweep() -> list[ExperimentConfig]`.

### Running a Single Experiment (`csc-train` or `scripts/train_model.sh`)
Any nested dataclass field can be overridden from the CLI via `--cfg.<dot.path>=<value>`:
```bash
csc-train \
    --config configs/experiments/study_film_cnn.py \
    --manifest data/v2/study/manifest.json \
    --workdir runs/my_experiment \
    --cfg.optim.schedule.peak=3e-4 \
    --cfg.train.num_steps=10000 \
    --cfg.model.conditioning.k_max=4
```

### Running Multi-GPU Sweeps (`csc-sweep`)
`csc-sweep` schedules a `list[ExperimentConfig]` across a fixed `GpuPool` (`devices * jobs_per_gpu` slots) and tracks completion in `<workdir>/sweep.db` by `<name>-<config_hash>`:
```bash
# Dry-run to inspect the resolved jobs and config hashes:
csc-sweep --sweep configs/sweeps/conditioning_ablation.py --manifest data/v2/study/manifest.json --workdir runs/ablation --dry-run

# Launch / resume on 8 GPUs (ALWAYS pass --resume: without it every job, including finished ones, is queued again):
csc-sweep \
    --sweep configs/sweeps/conditioning_ablation.py \
    --manifest data/v2/study/manifest.json \
    --workdir runs/ablation \
    --gpus 0-7 \
    --jobs-per-gpu 2 \
    --resume
```
See [references/configs_and_data_generation.md](./references/configs_and_data_generation.md) for full details on sweep configuration and environment knobs.

---

## 6. Loading Checkpoints, Running Evaluation & Reading Results

### Loading Checkpoints (`csc/train/checkpoint.py`)
A run directory (`<run_dir>`) contains:
- `config.json`: The fully resolved `ExperimentConfig`.
- `checkpoints/best/` and `checkpoints/final/`: Named **model-only** Orbax checkpoints (`state/` + `metric.json`).
- `checkpoints/steps/`: Rolling full training state (model + optimizer + step + data iterator) used by `csc-train --resume`.

To load a trained model for inference or analysis in Python:
```python
from pathlib import Path
from flax import nnx
from csc.configs.serialize import read_json
from csc.models.build import build_model
from csc.train.checkpoint import CheckpointManager

run_dir = Path("runs/my_experiment/<run_id>")
config = read_json(run_dir / "config.json")
model = build_model(config.model, rngs=nnx.Rngs(config.train.seed))
record = CheckpointManager(run_dir / "checkpoints").restore_named(model, "best")
model.eval()
print(f"Loaded step {record.get('step')} with val metric {record.get('value'):.4f}")
```
*(See `notebooks/03_shufflenet_inference_colab.ipynb` for a complete standalone inference and confusion-matrix example.)*

### Running Evaluation (`csc-eval`, `eval_many.py`, `csc.launch.sweep_eval`)
- **Single run (`csc-eval`):**
  ```bash
  csc-eval \
      --run <run_dir> \
      --manifest data/v2/study/manifest.json \
      --checkpoint best
  ```
  `csc-eval` **overwrites** `<run>/eval/<subname>/` unconditionally. `--photons`/`--read-sigma` do not change the default subname, so always pass `--name` with them or you overwrite `eval/best/results.h5`.
   Optional diagnostic flags on `csc-eval`:
  - `--k <int>`: Evaluate at a specific reference count $K \in \{0, \dots, K_{\max}\}$ (writes to `<run>/eval/best_k<K>/` unless `--name` is set).
  - `--pilot-char <int>`: Force a single basis pilot index $p \in \{0, 1, 2, 3\}$.
  - `--shuffle-pilots --shuffle-seed <int>`: Permute pilot tensors across samples within each batch (derangement null test).
  - `--photons <float> --read-sigma <float>`: Apply Poisson shot noise and Gaussian read noise at evaluation time.
  - `--save-predictions`: Write per-sample float16 logits and targets to `predictions.h5`.
  - `--register <path.py>`: Replay a config or sweep file to register custom dataset names when evaluating a sweep run.
- **Parallel multi-GPU evaluation across many runs.** The `csc-sweep-eval` entry point is declared in `pyproject.toml` but is **not installed** in the `jax` env (`anaconda3/envs/jax/bin` has only csc-train/eval/generate/sweep). Use either `python scripts/paper/eval_many.py --runs '<glob>' --name <subname> --manifest <manifest>` (skips existing results unless `--overwrite`; its default manifest is the *old* uncorrected dataset, so always pass `--manifest`), or the module directly:
  ```bash
  python -m csc.launch.sweep_eval \
      --workdir runs/ablation \
      --manifest data/v2/study/manifest.json \
      --gpus 0-7 \
      --jobs-per-gpu 4
  ```

### Reading Evaluation Results & Plotting (`csc.eval.io`)
`csc.eval.io` imports **only** `h5py` and `numpy` (no JAX, no pandas) so analysis and plotting run anywhere:
```python
import matplotlib.pyplot as plt
from csc.eval.io import (
    scan,
    load_results,
    select,
    pivot,
    load_confusion,
    load_curve,
    paired_correctness,
)

# 1. Scan all results.h5 under a directory and load into a tidy column dict
runs = scan("runs/ablation")
table = load_results(list(runs["path"]))

# 2. Filter to accuracy across per-Cn2 test datasets and pivot to (n_cn2, n_runs)
acc = select(table, metric="accuracy")
cn2, run_ids, matrix = pivot(acc, index="cn2", column="run_id", value="value")

# 3. Plot accuracy vs. Cn2
fig, ax = plt.subplots(figsize=(6, 4))
for j, run_id in enumerate(run_ids):
    ax.semilogx(cn2, matrix[:, j], marker="o", label=str(run_id))
ax.set_xlabel(r"$C_n^2\ (\mathrm{m}^{-2/3})$")
ax.set_ylabel("Accuracy")
ax.legend()
```
See [references/evaluation_checkpoints_and_plotting.md](./references/evaluation_checkpoints_and_plotting.md) for the complete `results.h5` / `predictions.h5` schema, paired statistical tests (`scripts/compare_pairs.py`), summary indexing (`scripts/build_results_index.py`), and plotting recipes.

---

## 7. Project Gotchas (read before launching anything)

- **Corrected dataset.** The current study data is `data/v2/study50_pilots_hrmix` (the six levels with $C_n^2\ge2.5\times10^{-8}$ regenerated on a 1000² grid, Δx = 0.05 mm, binned 20×20, so that $r_0\ge\Delta x$). `data/v2/study50_pilots` is the old, under-resolved data. Partially decorrelated pilots live in `data/v2/study50_pilots_hrmix_rho<ρ>`.
- **Config hash.** `config_hash` covers every config field. Adding a field or changing a default changes the hash, and `csc-sweep --resume` then reruns finished work. Register new optional fields in `HASH_TRANSPARENT_DEFAULTS` (`csc/configs/serialize.py`); `scripts/paper/repair_hash_rename.py` repairs runs that were already renamed.
- **Resume semantics.** `--resume` skips a job if it is DONE in `sweep.db` or if its run dir already has `eval/best/results.h5` and `summary.json`. Failed jobs are retried by default (`CSC_SWEEP_RETRY_FAILED=1`). Run dirs: `<workdir>/<experiment name>/<name with / -> _>-<hash>`.
- **GPU memory.** The scheduler preallocates `XLA_PYTHON_CLIENT_MEM_FRACTION = headroom / jobs_per_gpu` per job (~18 GB, so 2 training jobs per 40 GB GPU). Never put two sweeps on the same GPUs. Data generation needs `XLA_PYTHON_CLIENT_PREALLOCATE=false` and its own GPUs.
- **Detach long jobs.** A process started with `nohup … &` from an agent shell dies when that shell session ends. Use `setsid nohup <cmd> > log 2>&1 < /dev/null & disown`, then check `ps`/`nvidia-smi`. Server restarts also kill jobs; rerunning a sweep with `--resume` is safe.
- **Plot scripts edit docs.** `scripts/paper/plot_mechanisms.py` (§12), `plot_k_scaling.py` (§13), `plot_extrap.py` (§14), `plot_e7_rho.py` (§17) and `plot_e8_photons.py` (§18) rewrite sections of `docs/PILOT_HYPOTHESIS_RESULTS.md`. Back it up before running them and restore it afterwards if needed.
- **`CSC_PILOT_LR=best`** reads `optics_letters/figures/hero/hero_data.json`; never overwrite that file. `CSC_PILOT_SIZE` (`base`/`large`) is read from `os.environ` only, so multi-queue blocks cannot set it.
- **Conditioning mechanics (as implemented).** `channel_concat` stacks the pilots as extra input channels in a *fixed* slot order (slot k = basis mode k), zeroes masked slots and uses **no** label embedding. Global conditioning (`cnn_deepsets`) runs a shared CNN per pilot, concatenates a learned mode-label embedding (`nnx.Embed(num_modes+1)`), fuses them with an MLP and pools with masked mean/max/std into `z`. FiLM applies `(1+γ)h+β` at the last block of each stage (`film` for cnn/resnet/convnext/shufflenet/fno/mixer). AdaLN-Zero is used in every block of vit/swin/funnel_vit/vmamba. Modulation init scale defaults to 0.02 in the pilot sweep (`CSC_PILOT_INIT_SCALE`).
- **Pilots.** Under `scope="same_realization"` the pilots are the K basis modes propagated through *each sample's own* turbulence volume. Every (realization, class) sample has its own volume, and seed blocks are disjoint across splits and levels.
