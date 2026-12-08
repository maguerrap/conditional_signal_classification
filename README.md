# Conditional Signal Classification

[![Run Tests](https://github.com/maguerrap/conditional_signal_classification/actions/workflows/ci.yml/badge.svg)](https://github.com/maguerrap/conditional_signal_classification/actions/workflows/run_tests.yml)
[![Dataset DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24984631.svg)](https://doi.org/10.5281/zenodo.24984631)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/maguerrap/conditional_signal_classification/blob/main/LICENSE)

Official JAX / Flax NNX codebase for *"Conditional Classification of Structured Light Propagating in Turbulent Media"* ([manuscript PDF](optics_letters/arxiv/arxiv_main.pdf)).

We study optical receivers that classify 15 Laguerre–Gaussian ($\mathrm{LG}_{p,\ell}$) modal superpositions propagated through simulated 3D Von Kármán turbulence across 13 turbulence strengths ($C_n^2 \in [4.4\times 10^{-10},\, 8.0\times 10^{-8}]\,\mathrm{m}^{-2/3}$) when given $K$ co-propagating pilot beams that probe the same turbulent channel realization.

---

## Headline Results

Test accuracy (%, mean ± std over 5 seeds) on the uniform `1000 × 1000 × 200` propagation benchmark (`lg15/res50_bin20/*`, `50 × 50` detector pixels). **Strong** averages over the five strongest levels ($C_n^2 \in [4.4, 8.0]\times 10^{-8}\,\mathrm{m}^{-2/3}$, plane-wave Rytov variance $\sigma_R^2 \in [61, 111]$); **Overall** averages over all 13 levels.

| Backbone | No pilots (Strong / Overall) | Global FiLM/AdaLN-Zero (Strong / Overall) | Channel concat (Strong / Overall) |
|---|---|---|---|
| CNN-3 (`cnn`) | 51.87 ± 0.58 / 78.18 ± 0.41 | 81.87 ± 0.96 / 92.18 ± 0.48 | **98.43 ± 0.24** / **99.40 ± 0.07** |
| ResNet-18 GN (`resnet18_gn`) | 53.85 ± 1.05 / 79.28 ± 0.42 | 84.03 ± 2.00 / 93.24 ± 0.80 | **99.03 ± 0.27** / **99.65 ± 0.09** |
| ConvNeXt-F (`convnext`) | 52.90 ± 1.28 / 78.06 ± 0.34 | 79.43 ± 0.94 / 90.01 ± 0.63 | **97.61 ± 0.30** / **99.09 ± 0.08** |
| ShuffleNet-V2 (`shufflenet`) | 52.30 ± 1.94 / 78.47 ± 1.48 | 83.53 ± 1.02 / 93.17 ± 0.38 | **98.55 ± 0.06** / **99.46 ± 0.05** |
| FNO-2D (`fno`) | 51.65 ± 0.49 / 79.99 ± 0.08 | 77.70 ± 0.98 / 91.51 ± 0.32 | **98.63 ± 0.12** / **99.49 ± 0.04** |
| MLP-Mixer (`mixer`) | 50.59 ± 0.75 / 77.64 ± 0.39 | 82.07 ± 0.63 / 92.25 ± 0.32 | **96.70 ± 0.45** / **98.43 ± 0.30** |
| ViT-Tiny (`vit`) | 47.79 ± 0.44 / 75.22 ± 0.12 | 79.54 ± 1.08 / 90.40 ± 0.56 | **96.87 ± 0.34** / **97.83 ± 0.22** |
| Swin-Tiny (`swin`) | 48.93 ± 0.38 / 76.08 ± 0.15 | 81.09 ± 0.49 / 91.82 ± 0.30 | **94.17 ± 0.48** / **96.41 ± 0.52** |
| Funnel-ViT (`funnel_vit`) | 48.69 ± 0.91 / 75.79 ± 0.40 | 80.92 ± 0.73 / 91.04 ± 0.34 | **96.85 ± 0.30** / **97.83 ± 0.16** |
| VMamba (`vmamba`) | 49.57 ± 0.31 / 75.45 ± 0.45 | 75.39 ± 2.02 / 88.22 ± 1.03 | **95.69 ± 0.80** / **97.50 ± 0.26** |

Across all 10 architecture families, spatially aligned pilot conditioning (`channel_concat`) lifts strong-turbulence accuracy from **48–54%** to **94–99%** (token concatenation reaches **89–96%** on sequence backbones; a training-free incoherent template matcher reaches **~95.6%** at $C_n^2 = 8.0 \times 10^{-8}\,\mathrm{m}^{-2/3}$). See the [manuscript PDF](optics_letters/arxiv/arxiv_main.pdf) for full tables and ablations.

---

## Physical Model & Conditioning Mechanisms

A transmitted symbol is a non-empty binary superposition of four Laguerre–Gaussian modes $\mathrm{LG}_{0,1}$, $\mathrm{LG}_{1,4}$, $\mathrm{LG}_{0,-6}$, and $\mathrm{LG}_{1,9}$ ($2^4 - 1 = 15$ classes, defined canonically in `csc/alphabet.py`), propagated over $Z = 2.5\,\mathrm{m}$ using the split-step Fourier solver [`paraxial_wave_solver`](https://github.com/Forgotten/paraxial_wave_solver) on a uniform `1000 × 1000 × 200` grid (`dx = 50 µm`, `dz = 1.25 cm`, `pml_width = 40`) and intensity-binned `20 × 20` onto `50 × 50` detector pixels.

Each `(split, C_n^2, realization, class)` sample gets an independent 3D Von Kármán medium realization (`csc/generate/seeds.py`) along with $K = 4$ basis pilot beams propagated through the same (or partially correlated, $\rho \in [0, 1]$) refractive-index volume.

| Axis | Shipped Options |
|---|---|
| **Backbones (10)** | `cnn`, `resnet18_gn`, `convnext`, `shufflenet`, `fno`, `mixer`, `vit`, `swin`, `funnel_vit`, `vmamba` |
| **Mechanisms (7)** | `none`, `film`, `adaln`, `adaln_zero`, `token_concat`, `token_concat_mid`, `channel_concat` |
| **Reference encoders (2)** | `cnn_deepsets`, `cnn_mean` |
| **Heads (2)** | `classification` (15-way softmax, optimal for SER), `multilabel` (4-bit BCE, optimal for BER) |

---

## Installation

```bash
git clone https://github.com/Forgotten/conditional_signal_classification.git
cd conditional_signal_classification

# CPU / analysis / tests:
pip install -e ".[dev,analysis]"

# CUDA GPU training:
pip install -e ".[cuda,dev,analysis]"

# Required only for data generation and physics diagnostics:
pip install -e /path/to/paraxial_wave_solver
```

Offline result analysis (`csc.eval.io` and `notebooks/01_offline_analysis.ipynb`) depends only on `h5py`, `numpy`, and `matplotlib` (no JAX or GPU required).

---

## Quickstart & Examples

### 1. Interactive Classification Notebook (Runs on CPU in < 1 min)

Start with [notebooks/04_simple_classification.ipynb](notebooks/04_simple_classification.ipynb): it loads a strong-turbulence shard if present — or simulates turbulent 15-class LG superpositions and $K=4$ pilots on the fly — evaluates the training-free template matcher, and trains and compares `plain`, `film` (`cnn_deepsets`), and `channel_concat` `CNN-3` classifiers.

Other shipped notebooks:
- [notebooks/03_shufflenet_inference_colab.ipynb](notebooks/03_shufflenet_inference_colab.ipynb) — Load trained ShuffleNet-V2 checkpoints, visualize live predictions, and compute $15 \times 15$ confusion matrices.
- [notebooks/02_dataset_explorer.ipynb](notebooks/02_dataset_explorer.ipynb) — Inspect HDF5 shards, LG basis modes, scintillation index $\sigma_I^2$, and pilot beams.
- [notebooks/01_offline_analysis.ipynb](notebooks/01_offline_analysis.ipynb) — JAX-free offline analysis of `results.h5` and `predictions.h5` (accuracy vs. $C_n^2$, calibration, selective prediction, McNemar tests, LaTeX tables).

### 2. Train & Evaluate a Single Model

Shipped single-run configs live in `configs/experiments/` (`resnet_plain.py`, `resnet_film.py`, `resnet_channel_concat.py`, `vit_token_concat.py`, `smoke_cnn.py`):

```bash
# Train and evaluate ResNet-18 (GN) with K=4 channel concatenation on the paper dataset:
scripts/train_model.sh configs/experiments/resnet_channel_concat.py data/v2/study50_pilots_hrmix

# Or call csc-train and csc-eval directly with CLI overrides:
csc-train \
    --config configs/experiments/resnet_channel_concat.py \
    --manifest data/v2/study50_pilots_hrmix/manifest.json \
    --workdir runs/resnet_channel_concat \
    --cfg.optim.schedule.peak=3e-3 \
    --cfg.train.num_steps=10000

csc-eval \
    --run runs/resnet_channel_concat/<run_id> \
    --manifest data/v2/study50_pilots_hrmix/manifest.json \
    --checkpoint best
```

For a tiny CPU plumbing check without generating the full dataset:

```bash
csc-generate --all --out-dir data/v2/smoke --preset smoke --train 4 --val 2 --test 2 --pilots 4
scripts/train_model.sh configs/experiments/smoke_cnn.py data/v2/smoke
```

---

## Reproducing the Paper

All datasets (195 shards), training sweeps (2,275 runs), post-hoc evaluations, diagnostics, figures, and LaTeX tables in [optics_letters/arxiv/arxiv_main.tex](optics_letters/arxiv/arxiv_main.tex) are reproduced end-to-end by `scripts/paper/reproduce_all.sh`:

```bash
# Full end-to-end reproduction (resumable via csc-sweep --resume):
GPUS=0-7 JOBS_PER_GPU=2 scripts/paper/reproduce_all.sh

# Or run selected stages independently:
STAGES=data GPUS=0-7 scripts/paper/reproduce_all.sh
STAGES=lrsweep,core GPUS=0-7 JOBS_PER_GPU=2 scripts/paper/reproduce_all.sh
STAGES=appendix,rho GPUS=0-7 JOBS_PER_GPU=2 scripts/paper/reproduce_all.sh
STAGES=evals,figures,audit GPUS=0-7 JOBS_PER_GPU=2 scripts/paper/reproduce_all.sh
```

| Stage | Description |
|---|---|
| `data` | Generates 39 main (`rho = 1`) and 156 partial-coherence (`rho in {0, 0.5, 0.9, 0.99}`) `1000 × 1000 × 200` shards (`scripts/paper/gen_exact_dataset.py`, `scripts/paper/gen_e7_rho_data.py`). |
| `lrsweep` | 180-run 6-LR validation sweep across all 10 backbones × 3 arms; writes `configs/sweeps/best_lrs.json`. |
| `core` | 150-run main 10-backbone × 3-arm × 5-seed benchmark (10k steps). |
| `appendix` | 1,825 appendix runs: 20k plain, warm-frozen/warm-FT, 2×-width capacity, variable-$K$, fixed-$K$, single-pilot identity, $C_n^2$ extrapolation, token concatenation, and photon-budget noisy training. |
| `rho` | 120 retrained partial-coherence runs ($\rho \in \{0, 0.5, 0.9\}$). |
| `evals` | Shuffled-pilot null (`scripts/paper/table_null.py`), variable-$K$ sweep (`scripts/paper/eval_many.py`), zero-shot $\rho$ and shot-noise evaluations (`scripts/paper/eval_e7_e8.py`). |
| `figures` | Regenerates physics diagnostics & LaTeX tables (`scripts/paper/`) and all 19 paper figures (`optics_letters/scripts/fig*.py`), then syncs assets into `optics_letters/arxiv/figures/`. |
| `audit` | Audits HDF5 integrity and run counts via `scripts/paper/audit_accuracy.py`. |

See [.agents/skills/reproduce-paper/SKILL.md](.agents/skills/reproduce-paper/SKILL.md) for the detailed stage-by-stage replication runbook, expected benchmark numbers, and manuscript compilation commands.

---

## Repository Layout

```text
csc/                  Core JAX/Flax NNX package (models, configs, generate, data, train, eval, parallel, launch)
configs/              Shipped data views (configs/data/), single-run examples (configs/experiments/), paper sweep (configs/sweeps/)
scripts/              train_model.sh, build_results_index.py, and scripts/paper/ (reproduce_all.sh, generators, evals, tables, diagnostics, audit)
notebooks/            Interactive classification demo, ShuffleNet-V2 inference, dataset explorer, offline analysis
optics_letters/       arXiv manuscript (optics_letters/arxiv/), submission tarball, numbered figure scripts (optics_letters/scripts/), and generated figures/tables
tests/                Unit, contract, config, doc, and notebook test suite
AGENTS.md             Repository guide and invariants for AI coding agents
.agents/skills/       Agent skills for codebase usage and full paper reproduction
```

---

## Guides & Agent Skills

- [AGENTS.md](AGENTS.md) — Quick reference, repository map, and invariants for AI agents working in this repository.
- [.agents/skills/csc-codebase/SKILL.md](.agents/skills/csc-codebase/SKILL.md) — Codebase guide covering models/conditioning, `lg15/res50_bin20/*` data generation, Orbax checkpoints, and offline `csc.eval.io` analysis (with detailed manuals under [.agents/skills/csc-codebase/references/](.agents/skills/csc-codebase/references/)).
- [.agents/skills/reproduce-paper/SKILL.md](.agents/skills/reproduce-paper/SKILL.md) — End-to-end paper replication runbook, expected benchmark tables, and arXiv PDF build commands.

---

## Development & Tests

```bash
# Run the fast unit-test suite on CPU:
JAX_PLATFORMS=cpu pytest -q -m "not slow"

# Verify documentation links, shipped configs, and stripped notebooks:
JAX_PLATFORMS=cpu pytest -q tests/test_docs.py tests/test_shipped_configs.py tests/test_notebooks.py

# Lint with ruff:
ruff check --select F,E9,W,I --ignore F722 csc/ configs/ scripts/ optics_letters/scripts/ tests/
```

---

## Dataset and Pretrained Weights

The full HDF5 turbulence dataset shards and pretrained model checkpoints for the ShuffleNet-V2 with channel concatenation used in the paper are archived on Zenodo:

* **Dataset & Weights DOI:** [10.5281/zenodo.24984631](https://doi.org/10.5281/zenodo.24984631)

### Setup

1. Download the files from the Zenodo record above into the repository root.
2. Unpack the dataset shards and checkpoints into `data/` and `checkpoints/` (adjust filenames if you downloaded individual `.h5` shards):

```bash
mkdir -p data checkpoints
tar -xf study50_pilots_hrmix.tar -C data/
tar -xzf shufflenet_same_real_spatial_seed0.tar.gz -C checkpoints/
```

See [`docs/data_format.md`](docs/data_format.md) and [`docs/results_format.md`](docs/results_format.md) for the expected shard schemas and checkpoint directory layout.

---

## License

MIT — see [LICENSE](LICENSE).
