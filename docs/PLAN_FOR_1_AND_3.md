# Execution Plan: Architectures & Experiments (1 and 3)

**Author:** Antigravity  
**Date:** October 5, 2026  
**Context:** Optical Signal Classification under Physical Kolmogorov Scintillation  
**Hardware Target:** 16x NVIDIA A100-SXM4-40GB GPUs  

---

## 1. Executive Summary & Objective

In response to the recommendation query, two distinct numbered lists (1, 2, 3, 4) were formulated:
- **Part A (New Architectures):** 
  - **Item 1:** Fourier Neural Operators (FNO) / Neural Wave Operators.
  - **Item 3:** State-Space Models (Vision Mamba / VMamba).
- **Part B (New Experiments):**
  - **Item 1:** Out-of-Distribution (OOD) Scintillation Generalization (Weak-to-Severe Extrapolation).
  - **Item 3:** Bandwidth-Constrained & Quantized Pilot Telemetry.

To deliver complete, publication-grade research without ambiguity, this execution plan implements and executes **both tracks (Track A and Track B) for items 1 and 3**.

```mermaid
flowchart TD
    subgraph TrackA["Track A: Architectural Paradigms (1 and 3)"]
        A1["1. Fourier Neural Operator (FNO-2D)<br/>Directly mimics split-step spectral wave propagation"]
        A3["3. Vision Mamba (VMamba / S6)<br/>2D Selective Scan with linear O(N) complexity"]
    end

    subgraph TrackB["Track B: Physical & Operational Experiments (1 and 3)"]
        B1["1. Out-of-Distribution (OOD) Scintillation<br/>Train on weak Cn2, evaluate zero-shot on severe Cn2"]
        B3["3. Bandwidth-Constrained & Quantized Telemetry<br/>1-bit / 2-bit / 4-bit ADC & spatial downsampling"]
    end

    TrackA --> Verification["Flax NNX Unit Test Suite & Parameter Audit"]
    TrackB --> Execution16GPU["Distributed Multi-GPU Evaluation & Benchmarking"]
    Verification --> Documentation["Final Publication Report & Visualizations"]
    Execution16GPU --> Documentation
```

---

## 2. Track A: New Architectural Paradigms (1 and 3)

### 2.1 Architecture 1: Fourier Neural Operator (FNO-2D)

#### Physical & Mathematical Rationale
Free-space laser beam propagation through atmospheric turbulence is governed by the paraxial Helmholtz equation (Fresnel approximation):
$$\frac{\partial u(\mathbf{r}_\perp, z)}{\partial z} = \frac{i}{2k_0}\nabla_\perp^2 u(\mathbf{r}_\perp, z) + i k_0 \delta n(\mathbf{r}_\perp, z) u(\mathbf{r}_\perp, z)$$
In classical computational optics, this is integrated via the **Split-Step Fourier Method (SSFM)**, which alternates between:
1. Diffractive propagation in the spatial frequency domain: $\hat{u}(\mathbf{k}_\perp, z + \Delta z) = \exp\left(-i \frac{|\mathbf{k}_\perp|^2 \Delta z}{2k_0}\right) \hat{u}(\mathbf{k}_\perp, z)$
2. Phase-screen refraction in spatial coordinates: $u(\mathbf{r}_\perp, z + \Delta z) = \exp(i \phi(\mathbf{r}_\perp)) u(\mathbf{r}_\perp, z + \Delta z)$

Standard localized CNNs ($3\times 3$ or $7\times 7$ kernels) require many cascaded layers to build an effective receptive field, failing to capture non-local diffraction. An FNO ([Li et al., 2021](https://arxiv.org/abs/2010.08895)) directly parameterizes integral operators in Fourier space:
$$v_{l+1}(x) = \sigma\left( \text{GroupNorm}\left( W v_l(x) + \mathcal{F}^{-1}\left( R_\theta \cdot \mathcal{F}(v_l) \right)(x) \right) \right)$$
where $\mathcal{F}$ is the 2D Real Fast Fourier Transform (`jnp.fft.rfft2`), $R_\theta \in \mathbb{C}^{C_{\text{in}} \times C_{\text{out}} \times M_x \times M_y}$ are learnable complex weights truncating high-frequency noise beyond modes $(M_x, M_y)$, and $W \in \mathbb{R}^{C_{\text{in}} \times C_{\text{out}}}$ is a spatial $1\times 1$ point-wise linear skip connection.

#### Conditioning Integration
- **FiLM Modulation:** Conditioned on the reference pilot embedding $c \in \mathbb{R}^D$ from the LCT or CNN set encoder:
  $$\tilde{v}_{l+1}(x) = (1 + \gamma_l(c)) \odot v_{l+1}(x) + \beta_l(c)$$
  with zero-initialized modulation generators ($\gamma(0) = 0, \beta(0) = 0$).
- **Supported Mechanisms:** `("none", "film", "oracle_cn2", "bn_adapt", "channel_concat")`.

#### Deliverables for Architecture 1
1. `csc/models/backbones/fno.py`: Implementation of `SpectralConv2d`, `FNOBlock2d`, `FNO2D`, and `FNO2DConfig`.
2. Integration into `csc/models/build.py` and `tests/test_models_backbones.py`.

---

### 2.2 Architecture 3: Vision Mamba (VMamba / 2D Selective State Space S6)

#### Physical & Mathematical Rationale
Real-time coherent free-space optical transceivers operate at multi-gigabit to terabit line rates (10 Gbps – 1 Tbps). While Vision Transformers (ViT, Swin) deliver strong global receptive fields, quadratic self-attention complexity $\mathcal{O}(N^2)$ in sequence length $N = (H/P \times W/P)$ imposes severe latency bottlenecks and memory consumption on high-speed hardware.

State-space models (Mamba / S6; [Gu & Dao, 2023](https://arxiv.org/abs/2312.00752); [Zhu et al., 2024](https://arxiv.org/abs/2401.09417)) process sequences in linear time $\mathcal{O}(N)$ with time-varying parameters:
$$h_t = \bar{\mathbf{A}}_t h_{t-1} + \bar{\mathbf{B}}_t x_t, \quad y_t = \mathbf{C}_t h_t + \mathbf{D} x_t$$
where $\bar{\mathbf{A}}_t = \exp(\Delta_t \mathbf{A})$ and $\bar{\mathbf{B}}_t = (\Delta_t \mathbf{A})^{-1}(\exp(\Delta_t \mathbf{A}) - \mathbf{I})\Delta_t \mathbf{B}_t$.

In 2D vision (VMamba), the **2D Cross-Scan Module (CSM)** unfolds the 2D spatial grid into 4 complementary 1D scanning trajectories:
1. Horizontal forward: $(x, y) \to (0,0) \to (W-1, H-1)$
2. Horizontal backward: $(x, y) \to (W-1, H-1) \to (0,0)$
3. Vertical forward: $(y, x) \to (0,0) \to (H-1, W-1)$
4. Vertical backward: $(y, x) \to (H-1, W-1) \to (0,0)$

In JAX, this selective scan is parallelized using `jax.lax.associative_scan`, maintaining 100% pure JAX functional semantics, static shapes, and full XLA compilation without requiring external proprietary C++/CUDA extensions.

#### Conditioning Integration
- **AdaLN-Zero Modulation:** Conditioning embedding modulates layer scale and shift before the S6 SSM block, with zero-initialized gating factors $\alpha_l$:
  $$\hat{x} = x + \alpha_l \cdot \text{SSM}(\text{AdaLN}(x, c))$$
- **Supported Mechanisms:** `("none", "adaln_zero", "film", "oracle_cn2", "bn_adapt")`.

#### Deliverables for Architecture 3
1. `csc/models/backbones/vmamba.py`: Implementation of `SelectiveScan2d`, `VMambaBlock`, `VMamba`, and `VMambaConfig`.
2. Integration into `csc/models/build.py` and `tests/test_models_backbones.py`.

---

## 3. Track B: New Experimental Directions (1 and 3)

### 3.1 Experiment 1: Out-of-Distribution (OOD) Scintillation Generalization

#### Hypothesis & Physical Question
Can an optical receiver trained **exclusively on weak-to-moderate turbulence** ($C_n^2 \le 4.4 \times 10^{-9}$, shards 0–5) generalize **zero-shot to unseen severe scintillation** ($C_n^2 \ge 1.4 \times 10^{-8}$ up to $8.0 \times 10^{-8}$)?
- **Plain Receivers:** Expected to catastrophically degrade, having never observed severe branch points, optical vortices, or deep phase speckle.
- **Conditioned Receivers:** Receive instantaneous pilot field observations $p_k$. If the conditioning mechanism performs true physical channel state estimation, the pilot should guide the network to invert the severe channel distortion zero-shot!

#### Experimental Protocol
1. Filter existing checkpoints trained on weak $C_n^2$ vs train weak-only checkpoints.
2. Evaluate systematically across all 13 test shards ($C_n^2 \in [4.4\times 10^{-10}, 8.0\times 10^{-8}]$).
3. Compute OOD Degradation Index:
   $$\text{OOD\_Retention} = \frac{\text{Accuracy}_{\text{severe\_test}}}{\text{Accuracy}_{\text{weak\_test}}}$$
4. Compare: Plain Base vs Plain Large (Capacity) vs Oracle $C_n^2$ vs Conditioned (FiLM / LCT).

---

### 3.2 Experiment 3: Bandwidth-Constrained & Quantized Pilot Telemetry

#### Practical & Engineering Rationale
In practical Free-Space Optical (FSO) satellite downlinks and terrestrial links, pilot transmission is constrained by:
1. **ADC Bit-Depth:** High-speed optical wavefront sensors or coherent detector arrays operate at 1-bit to 4-bit quantization due to power and thermal limits.
2. **Spatial Telemetry Overhead:** Downsampling the pilot grid saves uplink/downlink telemetry bandwidth.

#### Experimental Protocol
Evaluate winning models under two stress modalities:
1. **Nonlinear ADC Bit Quantization:**
   - **1-bit (Sign Quantization):** $q(p) = \text{sign}(p - \mu_p) \cdot \sigma_p$ (extreme 1-bit comparator).
   - **2-bit Quantization:** 4 uniform reconstruction levels spanning $[\mu - 2\sigma, \mu + 2\sigma]$.
   - **4-bit Quantization:** 16 uniform reconstruction levels.
   - **8-bit Quantization:** 256 uniform levels.
   - **Full Precision:** 16-bit / 32-bit floating point.
2. **Spatial Decimation (Downsampling & Bilinear Reconstruction):**
   - $50 \times 50 \to 25 \times 25 \to 50 \times 50$ ($4\times$ bandwidth compression).
   - $50 \times 50 \to 12 \times 12 \to 50 \times 50$ ($17\times$ bandwidth compression).
   - $50 \times 50 \to 5 \times 5 \to 50 \times 50$ ($100\times$ bandwidth compression).
3. **Pareto Frontier:** Plot Accuracy vs. Pilot Telemetry Bitrate (bits/frame). Determine the "knee" of the curve where pilot conditioning remains resilient.

---

## 4. Execution Workflow & Milestones

| Milestone | Target | Script / Module | Status |
| :--- | :--- | :--- | :---: |
| **M1: Implement FNO-2D Backbone** | Spectral convolution, modes=12, FiLM | `csc/models/backbones/fno.py` | In Progress |
| **M2: Implement VMamba Backbone** | 2D Cross-Scan, parallel S6, AdaLN-Zero | `csc/models/backbones/vmamba.py` | In Progress |
| **M3: Pytest & Verification** | Shape, masking, zero-init identity, grad flow | `tests/test_models_backbones.py` | In Progress |
| **M4: OOD Scintillation Study** | Weak-to-severe zero-shot evaluation across 13 $C_n^2$ | `scripts/eval_ood_scintillation.py` | Scheduled |
| **M5: Quantized Pilot Telemetry** | 1-bit, 2-bit, 4-bit, 8-bit & decimation sweeps | `scripts/eval_quantized_pilots.py` | Scheduled |
| **M6: Fast 16-GPU Training Sweeps** | Train FNO & VMamba baselines & conditioned | `scripts/study_conditioning/09_new_architectures.sh` | Scheduled |
| **M7: Analysis & Visualization** | Publication figures & tables in `figures/` & `docs/` | `scripts/plot_new_architectures_and_experiments.py` | Scheduled |
