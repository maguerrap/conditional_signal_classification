# Conditional Classification of Structured Light Propagating in Turbulent Media

A JAX/Flax pipeline for classifying Laguerre–Gaussian (LG) modal superpositions transmitted through turbulent media by conditioning an intensity-based neural classifier on known pilot beams traversing the **same turbulence realization** as the unknown signal.

Built on **JAX**, **Flax NNX**, **Optax**, **Orbax**, and **Grain**.

> **Reference:** M. Guerra, Q. Li, S. N. Stechmann, and L. Zepeda-Núñez, *"Conditional Classification of Structured Light Propagating in Turbulent Media"* (2026).

---

## Table of Contents

- [Overview](#overview)
- [Physical Setup & Signal Encoding](#physical-setup--signal-encoding)
- [Architectures & Conditioning Mechanisms](#architectures--conditioning-mechanisms)
- [Installation](#installation)
- [Data & Preprocessing](#data--preprocessing)
- [Quickstart & Reproducing Paper Experiments](#quickstart--reproducing-paper-experiments)
- [Repository Layout & Pipeline Map](#repository-layout--pipeline-map)
- [Testing & Development](#testing--development)
- [Citation & License](#citation--license)

---

## Overview

Spatially structured optical beams such as Laguerre–Gaussian ($\mathrm{LG}_{p,\ell}$) modes enable high-capacity optical communications, but refractive-index fluctuations in atmospheric or underwater turbulence scramble their transverse intensity profiles and cause severe inter-modal crosstalk. Under strong turbulence, a single received intensity image no longer uniquely identifies the transmitted symbol.

This repository implements and benchmarks **pilot-conditioned neural receivers** across **10 neural-network architectures** and **13 turbulence levels** ($C_n^2 \in [4.4\times 10^{-10},\, 8.0\times 10^{-8}]\ \mathrm{m^{-2/3}}$). By feeding $K \le 4$ known pilot beams propagated through the same turbulence realization alongside the unknown signal intensity:

- **Channel concatenation** stacks the received pilots with the signal as input channels, raising strong-turbulence ($C_n^2 \in \{6.0, 7.0, 7.5, 8.0\}\times 10^{-8}\ \mathrm{m^{-2/3}}$) 15-class accuracy from **47.8–53.8%** (unconditioned) to **94.2–99.0%**.
- **Global conditioning** encodes the pilots via a permutation-invariant DeepSets encoder into a conditioning vector $\mathbf{z} \in \mathbb{R}^{128}$ that modulates intermediate features via FiLM or AdaLN-Zero, reaching **75.4–84.0%** under strong turbulence.
- **Token concatenation** appends pilot patch tokens directly to the token sequence in patch-based architectures (`ViT-Tiny`, `Swin-Tiny`, `Funnel-ViT`, `VMamba`), reaching **89.0–95.9%**.

---

## Physical Setup & Signal Encoding

### Transmitted Alphabet (15 Classes)

Each transmitted symbol is a non-empty binary superposition ($a_m \in \{0, 1\}$, $2^4 - 1 = 15$ classes) of four LG modes:

| Mode Index ($k$) | Radial ($p$) | Azimuthal ($\ell$) | 4-Bit Label |
| :---: | :---: | :---: | :---: |
| 1 | 0 | 1 | `1000` |
| 2 | 1 | 4 | `0100` |
| 3 | 0 | −6 | `0010` |
| 4 | 1 | 9 | `0001` |

`csc/alphabet.py` is the single source of truth for class-to-bit mappings across data loading, losses, and metrics.

- **Unknown signal ($Y$):** Active modes at $z=0$ include independent Gaussian amplitude jitter ($\sigma_{\mathrm{amp}} = 0.15$) and phase jitter ($\sigma_\phi = 0.3\ \mathrm{rad}$) to model transmitter preparation variability.
- **Pilot beams ($\mathcal{R} = \{(Y^{\mathrm{ref},k}, k)\}_{k=1}^K$):** The individual constituent LG modes transmitted without jitter through the **exact same turbulence realization** ($\delta n$) as the signal.

### Simulation & Detector Model

Following a water-tank turbulence geometry ($n_0 = 1.33$, propagation distance $Z = 2.5\ \mathrm{m}$, $\lambda = 632.8\ \mathrm{nm}$, waist $w_0 = 3.0\ \mathrm{mm}$, mode power $I_0 = 2.0\ \mathrm{mW}$, modified von Kármán spectrum with outer scale $L_0 = 2.0\ \mathrm{cm}$ and inner scale $l_0 = 1.0\ \mathrm{mm}$ on a $5 \times 5\ \mathrm{cm}$ domain):

- **Propagation grid:** Split-step Fourier paraxial wave solver on a $1000 \times 1000$ transverse grid ($\Delta x = 0.05\ \mathrm{mm}$) with $200$ longitudinal steps ($\Delta z = 1.25\ \mathrm{cm}$), block-averaged ($20 \times 20$) onto a **$50 \times 50$ detector pixel grid** ($1\ \mathrm{mm}$ pixel pitch).
- **Dataset split:** 13 $C_n^2$ levels $\times$ (3,000 train / 750 val / 750 test samples) = 39,000 train / 9,750 val / 9,750 test realizations (200 / 50 / 50 per class per level).
- **Training noise & augmentation:** Poisson shot noise ($N_{\mathrm{phot}} = 10^6$ photons/frame), Gaussian readout noise ($\sigma_{\mathrm{read}} = 0.02\ \mathrm{W/m^2}$), and joint random camera roll ($\pm 5^\circ$) and shift ($\pm 3\ \mathrm{px}$) applied identically to signal and pilots, followed by per-image $z$-score standardization. Baseline evaluation uses noiseless $50 \times 50$ binned intensities (with dedicated shot-noise sweeps in the photon-budget study).

---

## Architectures & Conditioning Mechanisms

All models are registered in `csc/models/` and operate on $50 \times 50$ inputs using instance-level normalization (`GroupNorm` or `LayerNorm`) so predictions never depend on other samples in a mixed-$C_n^2$ mini-batch.

| Family | Backbone | Registry / Config Key | Global Modulation |
| :--- | :--- | :--- | :--- |
| Convolutional | **CNN-3** (3-stage ConvNet) | `cnn` (`cnn_baseline.py`) | FiLM |
| Convolutional | **ResNet-18 (GN)** (3-stage) | `resnet18_gn` (`resnet18_gn_baseline.py`) | FiLM |
| Convolutional | **ConvNeXt-F** (3-stage) | `convnext` (`convnext_baseline.py`) | FiLM |
| Convolutional | **ShuffleNet-V2** (3-stage) | `shufflenet` (`shufflenet_baseline.py`) | FiLM |
| Neural Operator | **FNO-2D** ($12\times 12$ modes) | `fno` (`fno_baseline.py`) | FiLM |
| All-MLP | **MLP-Mixer** ($5\times 5$ patches) | `mixer` (`mixer_baseline.py`) | FiLM |
| Transformer | **ViT-Tiny** ($5\times 5$ patches, radial-angular PE) | `vit` (`vit_small.py`) | AdaLN-Zero |
| Transformer | **Swin-Tiny** ($5\times 5$ windows) | `swin` (`swin_baseline.py`) | AdaLN-Zero |
| Transformer | **Funnel-ViT** ($10\times 10 \to 5\times 5 \to 3\times 3$) | `funnel_vit` (`funnel_vit.py`) | AdaLN-Zero |
| State-Space | **VMamba** (2D selective scan S6) | `vmamba` (`vmamba_baseline.py`) | AdaLN-Zero |

**Conditioning mechanisms** (`--cfg.model.conditioning.mechanism=...`):
- `none`: Unconditioned baseline ($Y$ only).
- `channel_concat`: Stacks $Y$ and the $K$ pilots along the channel dimension ($(1+K) \times 50 \times 50$).
- `film` / `adaln_zero`: Encodes $\mathcal{R}$ via a 4-block CNN + mode embedding + DeepSets pooling (`cnn_deepsets`) into $\mathbf{z} \in \mathbb{R}^{128}$.
- `token_concat`: Appends patchified pilot tokens to the image token sequence (`vit`, `swin`, `funnel_vit`, `vmamba`).
- `oracle_cn2` / `bn_adapt`: Diagnostic controls (ground-truth $\log_{10} C_n^2$ conditioning and parameter-free reference-set normalization).

See [configs/README.md](configs/README.md) for the full mapping between experiment configs and model settings.

---

## Installation

Requires **Python 3.11+**.

### Using standard Python `venv` (recommended)

```bash
git clone [https://github.com/maguerrap/conditional_signal_classification.git](https://github.com/maguerrap/conditional_signal_classification.git)
cd conditional_signal_classification

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,analysis]"
```

For GPU training with CUDA 12:

```bash
pip install -e ".[cuda,dev,analysis]"
```

### Using Conda

```bash
conda env create -f environment.yml
conda activate csc
```

Offline result inspection (`csc.eval.io` and, `notebooks/01_offline_analysis.ipynb` and `notebooks/02_dataset_explorer.ipynb`) requires only `numpy` and `h5py` (no GPU or JAX required).

---

## Data & Preprocessing

1. **Pre-generated Paper Sample Dataset (Zenodo):** Because the full multi-terabyte $1000 \times 1000$ complex-field dataset exceeds repository storage limits, a representative subset of HDF5 shards (including matched pilots) and evaluation artifacts is hosted on Zenodo:
   > **Zenodo Archive:** `https://doi.org/10.5281/zenodo.[XXXXXXX]` *(replace with final DOI)*
   Download and extract the archive into `data/` and build a `manifest.json` pointing to the `.h5` shards (see [docs/data_format.md](docs/data_format.md)).

2. **Fast Memmap Packing (`scripts/pack_memmap.py`):** Reading raw complex shards and block-averaging on the fly is I/O-bound during training. Pack HDF5 shards into contiguous float16 intensity memmaps once before training:
   ```bash
   for split in train val; do
       python scripts/pack_memmap.py \
           --manifest data/study/manifest.json \
           --dataset "lg15/res500_bin1/${split}/all_cn2" \
           --resolution 50 \
           --out "data/packs/res50/${split}"
   done
   ```
   *(Note: Evaluation automatically reads from the original HDF5 shards rather than training packs.)*

3. **Local Lightweight Dataset Generation (for quick tests):** While the full paper dataset was generated externally, this repository includes a built-in generator wrapper (`csc-generate` / `scripts/generate_dataset.sh`, requiring [`paraxial_wave_solver`](https://github.com/Forgotten/paraxial_wave_solver)) for generating small local datasets on CPU/GPU:
   ```bash
   scripts/generate_dataset.sh smoke 4 2 2 data/smoke   # < 1 min on CPU
   ```

---

## Quickstart & Reproducing Paper Experiments

Every experiment is configured via a typed Python dataclass in `configs/experiments/` and can be customized on the command line using `--cfg.<path>=<value>`.

### 1. Fast CPU Smoke Test (< 2 Minutes)

Verify the end-to-end training and evaluation pipeline on CPU using the `smoke` dataset:

```bash
scripts/generate_dataset.sh smoke 4 2 2 data/smoke
scripts/train_model.sh configs/experiments/smoke_cnn.py data/smoke
```

### 2. Training & Evaluating Paper Models ($50 \times 50$, Matched Pilots)

Assuming your manifest is at `data/study/manifest.json` (with 50px packs in `data/packs/res50/{train,val}`):

```bash
# Unconditioned baseline (e.g., ShuffleNet-V2)
csc-train --config configs/experiments/shufflenet_baseline.py \
    --manifest data/study/manifest.json \
    --cfg.data.array_resolution=50 \
    --cfg.data.memmap_dir=data/packs/res50/train \
    --cfg.data.val_memmap_dir=data/packs/res50/val \
    --cfg.train.num_steps=10000 --cfg.train.seed=0

# Channel concatenation with K=4 matched pilots (primary method)
csc-train --config configs/experiments/shufflenet_baseline.py \
    --manifest data/study/manifest.json \
    --cfg.data.array_resolution=50 \
    --cfg.data.memmap_dir=data/packs/res50/train \
    --cfg.data.val_memmap_dir=data/packs/res50/val \
    --cfg.model.conditioning.mechanism=channel_concat \
    --cfg.model.conditioning.scope=same_realization \
    --cfg.model.conditioning.k_max=4 \
    --cfg.train.num_steps=10000 --cfg.train.seed=0

# Global conditioning (DeepSets + FiLM or AdaLN-Zero) with K=4 matched pilots
csc-train --config configs/experiments/vit_adaln.py \
    --manifest data/study/manifest.json \
    --cfg.data.array_resolution=50 \
    --cfg.model.resolution=50 --cfg.model.patch_size=5 \
    --cfg.model.conditioning.scope=same_realization \
    --cfg.model.conditioning.k_max=4 \
    --cfg.train.num_steps=10000 --cfg.train.seed=0

# Score the best checkpoint across all 13 per-Cn2 test splits
csc-eval --run runs/<run-id> --manifest data/study/manifest.json --checkpoint best
```

### 3. Running Multi-Seed / Multi-GPU Sweeps

`csc-sweep` schedules jobs across local GPUs or SLURM with SQLite-backed resumption (`--resume`):

```bash
# Run an ablation sweep across GPUs 0-7 (2 jobs per GPU)
csc-sweep --sweep configs/sweeps/conditioning_ablation.py \
    --manifest data/study/manifest.json \
    --gpus 0-7 --jobs-per-gpu 2 --resume
```

### Run Directory Artifacts

Every training run writes a self-contained directory under `runs/`:

```text
runs/<experiment>/<timestamp>-<hash>/
├── config.py                # Verbatim experiment config
├── config.json              # Fully resolved hyperparameters
├── metadata.json            # Git commit, hardware, library versions, CLI argv
├── requirements.lock.txt    # Exact frozen Python environment
├── artifacts/
│   ├── model_summary.txt    # Architecture, parameter count, input data geometry
│   └── norm_stats.json      # Applied normalization statistics
├── logs/
│   ├── train_metrics.jsonl  # Step-level training loss & accuracy
│   └── eval_metrics.jsonl   # Validation metrics
├── checkpoints/{best,final}/
└── eval/<eval-name>/
    ├── results.h5           # Accuracy, cross-entropy (bits), per-mode BER, calibration, bootstrap CIs
    └── predictions.h5       # Saved per-sample logits for offline significance tests (McNemar)
```

---

## Repository Layout & Pipeline Map

```text
Data Flow:
  HDF5 shards (.h5) ──► scripts/pack_memmap.py ──► csc/data/ (Grain loader + noise/jitter)
                                                        │
  csc/eval/ ◄── csc/train/ (Optax + Orbax) ◄── csc/models/ (Backbones + Conditioning)
```

```text
csc/
├── alphabet.py      # Binary mode-subset encoding (15 classes) & bit-marginals
├── cn2.py           # 13-level Cn2 grid and strong/OOD split definitions
├── registry.py      # Central registry for backbones and dataset views
├── configs/         # Typed dataclasses (DataConfig, ModelConfig, ExperimentConfig)
├── models/
│   ├── backbones/   # 10 spatial backbones (CNN, ResNet, ConvNeXt, ShuffleNet, FNO, Mixer, ViT, Swin, Funnel-ViT, VMamba)
│   ├── conditioning/# Pilot encoders (cnn_deepsets, etc.) & modulation (FiLM, AdaLN-Zero, token/channel concat)
│   └── layers/      # Radial-angular 2D positional encodings, GroupNorm/LayerNorm blocks
├── data/            # HDF5 readers, memmap loader, area resizing, shot/readout noise, pilot pairing
├── train/           # Flax NNX training loop, checkpointing, JSONL/HDF5 logging
├── eval/            # Logit inference, accuracy, cross-entropy, mode BER, bootstrap CIs
├── generate/        # Optional split-step PWE dataset generator wrapper
├── launch/          # CLI entrypoints: csc-train, csc-eval, csc-generate, csc-sweep, csc-sweep-eval
└── parallel/        # Multi-GPU & SLURM job scheduler with SQLite state

configs/             # data/, experiments/, sweeps/ (see configs/README.md)
docs/                # Technical specs: data_format.md, results_format.md, adding_a_model.md
notebooks/           # Offline analysis & inference notebooks (01_offline_analysis, 02_dataset_explorer, 03_shufflenet_inference_colab)
scripts/             # pack_memmap.py, generate_dataset.sh, train_model.sh, compare_pairs.py
tests/               # CPU-only unit and integration test suite
```

Importing `csc` has **no side effects** (it does not initialize JAX or touch `CUDA_VISIBLE_DEVICES`), allowing `csc-sweep` to isolate GPU visibility per worker process.

---

## Testing & Development

Run the CPU test suite and linter (no GPU or external data required):

```bash
pytest -m "not slow and not gpu and not data"
ruff check .
```

See [docs/adding_a_model.md](docs/adding_a_model.md) for instructions on registering a new backbone or conditioning mechanism.

---

## Citation & License

If you use this code or data in your research, please cite:

```bibtex
@article{guerra2026conditional,
  title   = {Conditional Classification of Structured Light Propagating in Turbulent Media},
  author  = {Guerra, Martin and Li, Qin and Stechmann, Sam N. and Zepeda-N{\'u}{\~n}ez, Leonardo},
  year    = {2026},
  note    = {Code and sample dataset: \url{[https://doi.org/10.5281/zenodo](https://doi.org/10.5281/zenodo).[XXXXXXX]}}
}
```

Released under the [MIT License](LICENSE).