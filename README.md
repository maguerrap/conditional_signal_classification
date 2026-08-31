# Conditional Signal Classification

A deep learning framework built with **JAX** and **Equinox** for robust classification of optical signals (Laguerre-Gaussian modal superpositions) transmitted through turbulent media.

This repository implements standard and conditional neural network architectures—specifically **Feature-wise Linear Modulation (FiLM)**—to classify optical spatial modes distorted by varying levels of refractive index turbulence ($C_n^2$).

---

## Table of Contents

- [Overview](#overview)
- [Physical Problem & Signal Encoding](#physical-problem--signal-encoding)
- [Simulation & Solver Dependency](#simulation--solver-dependency)
- [Model Architectures](#model-architectures)
  - [Baseline CNN & ShuffleNetV2](#baseline-cnn--shufflenetv2)
  - [FiLM-Conditioned Architectures](#film-conditioned-architectures)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Workflow](#workflow)
  - [1. Data Generation & Preprocessing](#1-data-generation--preprocessing)
  - [2. Model Training](#2-model-training)
  - [3. Evaluation & Benchmarking](#3-evaluation--benchmarking)
- [License](#license)

---

## Overview

Free-space and underwater optical communications utilizing Orbital Angular Momentum (OAM) and spatial mode division multiplexing face severe signal degradation due to media turbulence. As the beam propagates, random fluctuations in the index of refraction distort spatial intensity and phase profiles, causing inter-modal crosstalk and degrading classification accuracy.

This project investigates deep learning approaches to classify modal superposition states under turbulence regimes ranging from weak ($C_n^2 = 4.4 \times 10^{-10} \, \text{m}^{-2/3}$) to very strong ($C_n^2 = 8.0 \times 10^{-8} \, \text{m}^{-2/3}$). By conditioning the network on reference channel measurements using FiLM, the models dynamically adapt their feature representations to the instantaneous channel distortion.

---

## Physical Problem & Signal Encoding

Signals are formed by linear combinations of 4 orthogonal Laguerre-Gaussian ($\text{LG}_{p, l}$) spatial modes:
- Mode 1: $(p=0, l=1)$
- Mode 2: $(p=1, l=4)$
- Mode 3: $(p=0, l=-6)$
- Mode 4: $(p=1, l=9)$

The transmitted initial field at $z = 0$ is defined by:
$$\psi_0(x, y) = \sum_{i=1}^4 a_i \cdot \text{LG}_{p_i, l_i}(x, y)$$
where binary coefficients $a_i \in \{0, 1\}$ define $2^4 - 1 = 15$ active signal classes (excluding the all-zero state).

---

## Simulation & Solver Dependency

The synthetic dataset of turbulent optical beam propagation is simulated using **[`paraxial_wave_solver`](https://github.com/Forgotten/paraxial_wave_solver)**.

`paraxial_wave_solver` is a JAX-accelerated 3D numerical solver for the Paraxial Wave Equation:
$$2 i k_0 n_0 \frac{\partial \psi}{\partial z} + \nabla_\perp^2 \psi + k_0^2 \left(n^2(x, y, z) - n_0^2\right) \psi = 0$$

Key solver capabilities leveraged:
- **Split-Step Fourier Method**: High-throughput pseudo-spectral propagation.
- **Random Media Generation**: Von Kármán / Kolmogorov spectral turbulence modeling with configurable structure constant $C_n^2$, inner scale $l_0$, and outer scale $L_0$.
- **Boundary Absorption**: Perfectly Matched Layers (PML) to prevent non-physical boundary reflections.

---

## Model Architectures

All models are implemented in **[Equinox](https://github.com/patrick-kidger/equinox)** / **[JAX](https://github.com/google/jax)**:

### Baseline CNN & ShuffleNetV2
- **CNN**: 4 convolutional blocks with Group Normalization, ReLU activations, Max Pooling, and Global Average Pooling.
- **ShuffleNetV2**: Efficient lightweight architecture employing channel split, depthwise separable convolutions, and channel shuffling operations.

### FiLM-Conditioned Architectures
- **FiLM CNN & FiLM ShuffleNet**: Incorporate a secondary *Conditioning Network* that extracts a latent turbulence representation vector $\mathbf{z}_{\text{cond}}$ from $K$ auxiliary reference beam samples transmitted through the same turbulent channel realization.
- **Feature Modulation**: FiLM generator heads produce channel-wise scale ($\gamma$) and shift ($\beta$) vectors to dynamically modulate intermediate activations:
  $$\text{FiLM}(\mathbf{x}) = (1 + \gamma(\mathbf{z}\_{\text{cond}})) \odot \mathbf{x} + \beta(\mathbf{z}_{\text{cond}})$$

---

## Project Structure

```text
conditional_signal_classification/
├── data/
│   ├── pre_processing/           # Data generation, coarsening, and test split scripts
│   │   ├── data_generation.py    # Beam simulation using paraxial_wave_solver
│   │   ├── coarsen_data.py       # Spatial downsampling utilities (e.g., 500x500 -> 100x100)
│   │   └── test_data.py          # Data validation scripts
│   ├── 100x100/                  # Processed HDF5 datasets (100x100 resolution)
│   ├── 250x250/                  # Processed HDF5 datasets (250x250 resolution)
│   └── 500x500/                  # High-resolution HDF5 datasets
├── models/                       # Serialized trained Equinox model checkpoints (.eqx)
├── results/                      # Evaluation figures, accuracy plots, and confusion analyses
├── src/
│   ├── data/
│   │   └── datasets.py           # PyTorch Dataset loaders (standard & FiLM conditioning)
│   ├── models/
│   │   ├── cnn.py                # Baseline CNN implementation
│   │   ├── shufflenet.py         # ShuffleNetV2 implementation
│   │   └── film_cnn.py           # FiLM-CNN & FiLM-ShuffleNet architectures
│   ├── training/
│   │   ├── train_cnn.py          # Training pipeline for baseline CNN
│   │   ├── train_shufflenet.py   # Training pipeline for ShuffleNetV2
│   │   ├── train_film_cnn.py     # Training pipeline for FiLM-CNN
│   │   └── train_film_shufflenet.py # Training pipeline for FiLM-ShuffleNet
│   └── compare_all_models.py     # Comprehensive multi-model benchmark evaluation
└── README.md
```

---

## Installation

1. Clone the repository and navigate into the directory:
   ```bash
   git clone https://github.com/maguerrap/conditional_signal_classification.git
   cd conditional_signal_classification
   ```

2. Install dependencies (JAX, Equinox, PyTorch, H5Py, etc.):
   ```bash
   pip install jax jaxlib equinox optax torch torchvision h5py matplotlib scipy tqdm jaxtyping
   ```

3. Ensure `paraxial_wave_solver` is installed or accessible in your `PYTHONPATH`:
   ```bash
   # From the paraxial_wave_solver repository directory:
   pip install -e ../paraxial_wave_solver
   ```

---

## Workflow

### 1. Data Generation & Preprocessing

Generate synthetic propagation datasets using **[`paraxial_wave_solver`](https://github.com/Forgotten/paraxial_wave_solver)**:
```bash
python data/pre_processing/data_generation.py
```

Downsample grid resolution if needed for faster iteration:
```bash
python data/pre_processing/coarsen_data.py
```

### 2. Model Training

Train baseline or FiLM-conditioned models:
```bash
# Train baseline CNN
python src/training/train_cnn.py

# Train FiLM-conditioned CNN
python src/training/train_film_cnn.py

# Train ShuffleNetV2
python src/training/train_shufflenet.py

# Train FiLM-conditioned ShuffleNetV2
python src/training/train_film_shufflenet.py
```

### 3. Evaluation & Benchmarking

Evaluate and compare classification accuracy and loss across different $C_n^2$ turbulence regimes:
```bash
python src/compare_all_models.py
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
