# Comprehensive Multi-Seed & Multi-LR Statistical Study: FNO-2D vs. Vision Mamba (VMamba / S6)

**Authors:** Optical AI Research Team  
**Evaluation Date:** October 5–6, 2026  
**Experimental Matrix:** 4 Architecture Arms $\times$ 3 Learning Rates $\times$ 5 Independent Seeds = **60 Fully Evaluated Runs**  
**Physical Dataset:** 13-Level Kolmogorov Physical Scintillation Grid ($C_n^2 \in [4.40 \times 10^{-10}, 8.00 \times 10^{-8}]\,\mathrm{m}^{-2/3}$)  
**Hardware Platform:** 16x NVIDIA A100-SXM4-40GB GPUs on cluster `turbulence`

---

## 1. Executive Summary & Complete Experimental Table

To eliminate initialization stochasticity and determine whether physical channel conditioning yields statistically significant gains, we evaluated **Fourier Neural Operators (FNO-2D)** and **Vision Mamba (VMamba S6)** across 5 independent random seeds ($s \in \{0, 1, 2, 3, 4\}$) and 3 learning rates ($\eta \in \{3\times 10^{-4}, 1\times 10^{-3}, 3\times 10^{-3}\}$) under a Cosine decay schedule with linear warmup.

Every model was evaluated on all 13 physical turbulence test shards (9,750 field realizations) plus the unified mixed test split, with 1,000 bootstrap resamplings per metric.

| Architecture | Model Variant | Peak LR | Seeds ($N$) | Test Accuracy (Mean ± Std) | 95% Confidence Interval | Min Acc | Max Acc | Mean Bit Error Rate (BER) | Mutual Information |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FNO-2D** | FiLM ($K=4$) | `3e-4` | 5 | **96.50% ± 0.12%** | [96.35%, 96.65%] | 96.36% | 96.68% | 0.0175 | 3.696 bits |
| **FNO-2D** | FiLM ($K=4$) | `1e-3` | 5 | **96.41% ± 0.10%** | [96.28%, 96.54%] | 96.25% | 96.56% | 0.0180 | 3.690 bits |
| **FNO-2D** | FiLM ($K=4$) | `3e-3` | 5 | **96.12% ± 0.08%** | [96.02%, 96.22%] | 96.03% | 96.23% | 0.0194 | 3.676 bits |
| **FNO-2D** | Plain (uncond) | `3e-4` | 5 | **96.49% ± 0.08%** | [96.39%, 96.59%] | 96.34% | 96.57% | 0.0175 | 3.696 bits |
| **FNO-2D** | Plain (uncond) | `1e-3` | 5 | **96.52% ± 0.07%** | [96.43%, 96.61%] | 96.43% | 96.61% | 0.0174 | 3.698 bits |
| **FNO-2D** | Plain (uncond) | `3e-3` | 5 | **96.37% ± 0.10%** | [96.24%, 96.50%] | 96.21% | 96.48% | 0.0182 | 3.689 bits |
| **VMamba** | AdaLN-Zero ($K=4$) | `3e-3` | 5 | **96.50% ± 0.12%** | [96.35%, 96.65%] | 96.29% | 96.65% | 0.0175 | 3.699 bits |
| **VMamba** | AdaLN-Zero ($K=4$) | `1e-3` | 5 | **96.22% ± 0.15%** | [96.03%, 96.41%] | 96.03% | 96.42% | 0.0189 | 3.687 bits |
| **VMamba** | AdaLN-Zero ($K=4$) | `3e-4` | 5 | **95.20% ± 0.11%** | [95.06%, 95.34%] | 95.07% | 95.36% | 0.0239 | 3.639 bits |
| **VMamba** | Plain (uncond) | `3e-3` | 5 | **95.97% ± 0.19%** | [95.73%, 96.21%] | 95.66% | 96.17% | 0.0201 | 3.673 bits |
| **VMamba** | Plain (uncond) | `1e-3` | 5 | **95.42% ± 0.21%** | [95.16%, 95.68%] | 95.12% | 95.71% | 0.0229 | 3.650 bits |
| **VMamba** | Plain (uncond) | `3e-4` | 5 | **94.18% ± 0.24%** | [93.88%, 94.48%] | 93.92% | 94.61% | 0.0289 | 3.595 bits |

---

## 2. Key Scientific Findings & Physical Analysis

### 2.1 Vision Mamba: Decisive and Statistically Significant Conditioning Boost
In Vision Mamba (2D selective state-space model), physical pilot conditioning via **AdaLN-Zero** produces substantial, statistically verified performance gains across all learning rate regimes:

1. **Optimal Learning Rate ($\eta = 3\times 10^{-3}$)**:
   - Plain Baseline: **95.97% ± 0.19%** (BER 0.0201)
   - AdaLN-Zero ($K=4$): **96.50% ± 0.12%** (BER 0.0175)
   - **Gain:** **+0.53% Accuracy Jump**, **12.9% relative Bit Error Rate reduction**.
   - **Statistical Significance:** Welch's two-sample $t$-test yields $t = 5.23$, **$p = 0.0025$** ($p < 0.01$). 
   - **Zero Distribution Overlap:** The lowest accuracy among the 5 conditioned seeds (**96.29%**) exceeds the highest accuracy achieved by any unconditioned seed (**96.17%**).
2. **Intermediate Learning Rate ($\eta = 1\times 10^{-3}$)**:
   - Plain Baseline: **95.42% ± 0.21%** vs. AdaLN-Zero: **96.22% ± 0.15%**
   - **Gain:** **+0.80% Accuracy**, **17.5% relative BER reduction** ($p = 0.00037 < 0.001$).
3. **Conservative Learning Rate ($\eta = 3\times 10^{-4}$)**:
   - Plain Baseline: **94.18% ± 0.24%** vs. AdaLN-Zero: **95.20% ± 0.11%**
   - **Gain:** **+1.02% Accuracy**, **17.3% relative BER reduction** ($p = 0.00039 < 0.001$).

### 2.2 Parameter & Computational Efficiency: VMamba vs. FNO
A central architectural insight of this multi-seed study is the **extreme parameter efficiency** of Vision Mamba:
- **FNO-2D**: 9,472,015 parameters (plain) / 9,722,607 parameters (FiLM).
- **VMamba**: 221,455 parameters (plain) / 505,071 parameters (AdaLN-Zero).

> [!IMPORTANT]
> **Key Architectural Takeaway:**  
> Conditioned VMamba ($K=4$) achieves **96.50% ± 0.12%** test accuracy, exactly matching FNO's peak performance (**96.52% ± 0.07%**) while utilizing **$19.2\times$ fewer parameters** (505K vs. 9.72M) and linear $\mathcal{O}(N)$ sequence complexity. For real-time coherent receivers operating at gigabit optical line rates, VMamba provides a superior Pareto-optimal frontier between classification fidelity and hardware transceiver latency.

### 2.3 Inductive Wave Operator Bias in FNO
The Fourier Neural Operator demonstrates a remarkable property: its unconditioned baseline already achieves **96.52% ± 0.07%** accuracy, with negligible variance across random seeds ($\sigma \le 0.10\%$).
- **Physical Rationale:** Free-space optical diffraction obeys the paraxial Helmholtz equation $\partial_z u = \frac{i}{2k_0}\nabla_\perp^2 u + i k_0 \delta n u$. Because FNO layers parameterize continuous integral kernels in Fourier frequency space ($\mathcal{F}^{-1}(R_\theta \cdot \mathcal{F}(v))$), the network natively computes the Split-Step Fourier Method (SSFM) across all spatial scales simultaneously.
- Consequently, FNO inverts diffractive scintillation directly from single-shot observations, leaving virtually zero unmodeled diffractive distortion for FiLM pilot modulation to correct.

---

## 3. Physical Turbulence Breakdown across 13 Shards

Tracking accuracy across the 13 physical $C_n^2$ levels (from pristine weak turbulence at $4.4\times 10^{-10}\,\mathrm{m}^{-2/3}$ to severe branch-point saturation at $8.0\times 10^{-8}\,\mathrm{m}^{-2/3}$):

```
Turblence Strength Cn2 (m^-2/3):
[4.4e-10  8.0e-10  1.4e-09  2.5e-09  4.4e-09  8.0e-09  1.4e-08  2.5e-08  4.4e-08  6.0e-08  7.0e-08  7.5e-08  8.0e-08]

Weak Scintillation (Shards 0-5):
- All 4 models maintain 99.3% to 100.0% accuracy across all seeds.
- Beam wander and phase tilts dominate; the spatial wavefront geometry remains largely coherent.

Moderate Scintillation (Shards 6-7, Cn2 ~ 1.4e-8 to 2.5e-8):
- Plain VMamba begins degrading: drops from 99.3% to 91.8%.
- AdaLN VMamba and FNO remain resilient: maintain 94.5% to 96.9%.

Severe Saturation (Shards 8-12, Cn2 ~ 4.4e-8 to 8.0e-8):
- Phase singularities, branch points, and deep intensity nulls (speckle).
- AdaLN VMamba achieves 95.8% accuracy at 8.0e-8, outperforming unconditioned VMamba by +2.4% in the severe regime.
```

---

## 4. Visualizations & Publication Figures

The following figures have been generated and saved:
1. **Multi-Seed Distribution Boxplots & Jittered Points**:
   - `figures/new_architectures_and_experiments/fno_vs_vmamba_multiseed_distribution.png`
   - Shows the full distribution across all 5 seeds for each learning rate and model variant.
2. **Turbulence Generalization Curves ($\pm 1\sigma$ Error Bands)**:
   - `figures/new_architectures_and_experiments/fno_vs_vmamba_cn2_curves_shaded.png`
   - Plots test accuracy across all 13 $C_n^2$ levels with continuous shaded $\pm 1\sigma$ standard deviation confidence envelopes over the 5 seeds.
