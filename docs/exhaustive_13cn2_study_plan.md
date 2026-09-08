# Exhaustive Conditioning Study on 13 Turbulence Levels: Engineering & Experimental Plan

## Executive Summary & Scientific Objective

### Core Scientific Hypothesis
Free-space optical (FSO) communication signals propagating through atmospheric turbulence suffer severe wavefront distortion, modal scattering, and scintillation. The central hypothesis of this project is:

> **Giving a receiver a handful ($K=1\dots 4$) of reference measurements taken through the same atmospheric turbulence strength significantly boosts communication signal classification accuracy across all turbulence regimes.**

In the previous study (`runs/exhaustive`), 118 experimental runs evaluated 8 architectural backbones across 59 conditioning variants and 2 random seeds on a **6-level coarse grid** (`CN2_GRID_COARSE`) using a flat `ConstantSchedule(peak=1e-3)`. 

This document defines the comprehensive plan to run the study on the full physical **13-level turbulence grid** (`CN2_GRID`), spanning weak scintillation ($C_n^2 = 4.4 \times 10^{-10}\,\text{m}^{-2/3}$) to complete saturation ($C_n^2 = 8.0 \times 10^{-8}\,\text{m}^{-2/3}$), focused specifically at **50px resolution** with **strict file and directory isolation**.

### Key Decisions & Constraints for this Study
1. **Pinned 50px Resolution (`coarse50`)**:
   - The study is strictly constrained to 50px resolution (`coarse50`), which offers the best signal-to-noise ratio after coarsening, broad spatial receptive field coverage relative to the beam waist ($w_0 / dx = 3.0$), and the fastest epoch throughput (609 steps/epoch at batch size 64). This provides the cleanest, most statistically reliable signal across all 8 architectural backbones and 59 conditioning variants.
2. **Zero Overlap with Existing Run Files**:
   - All runs, databases, logs, configs, checkpoints, and evaluations are placed in a strictly separated workspace: `runs/exhaustive_13cn2/`.
   - Experiment identifiers use the unique prefix `exhaustive_13cn2/coarse50/...`, ensuring zero naming collision with `runs/exhaustive/`.
   - The existing `runs/exhaustive/` directory (with its 6-level models and logs) is 100% preserved and left untouched.
3. **13-Level 50px Packs Verified**:
   - The canonical `data/packs/pairs/50/` pack has been cryptographically audited against `data/v2/study/manifest.json`. Both `train` (`[39000, 50, 50, 1]`, 186 MB) and `val` (`[9750, 50, 50, 1]`, 47 MB) hold all 13 physical shards with **zero SHA-256 hash mismatches**.
4. **Cosine Learning Rate Schedule with Linear Warmup**:
   - Upgrades optimization from constant learning rate to a 500-step linear ramp-up followed by cosine decay, stabilizing early modulation gradients and preventing late-stage oscillation.
5. **Resilient 16-GPU Cluster Orchestration**:
   - Hardened execution script (`08_exhaustive_13cn2.sh`) featuring SQLite WAL mode on `runs/exhaustive_13cn2/sweep.db`, shared-memory leak sanitation, atomic completion verification, and decoupled parallel evaluation (64 concurrent slots).
6. **Audited Metric Evaluation**:
   - Replaces skewed raw scalar averaging with log-trapezoidal Area Under the Curve ($\text{AUC}_{\text{log}}$), per-$C_n^2$ bootstrap intervals, and empirical null hypothesis controls.

---

## Technical Audit: Synthesis of Expert Reviews

Before finalizing this plan, four specialized subagents were deployed to critique the pipeline architecture:
- **JAX Runtime Expert**: Static compilation guarantees, XLA memory fragmentation, remainder batch handling, and precision casting.
- **Flax NNX & Optax Expert**: Learning rate schedule boundaries, parameter weight decay masking (`_decay_mask`), modulation initialization dynamics, and state resumption.
- **ML Infrastructure Expert**: Memory-mapped cache isolation, SQLite lock contention, process lifecycle, and shared memory (`/dev/shm`) leaks.
- **Adversarial Scientific Auditor**: Confounding variables, seed disjointness, cross-sample leakage in reference pools, evaluation failures, and metric distortion in non-linear grids.

Their critical findings and concrete solutions are integrated directly into the sections below.

---

## 1. Physical Turbulence Grid & Dataset Audit

### The 13-Level Grid Specification
The physical turbulence grid is defined in [`csc/cn2.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/csc/cn2.py#L23-L37):

$$\text{CN2\_GRID} = (4.4\times 10^{-10},\, 8.0\times 10^{-10},\, 1.4\times 10^{-9},\, 2.5\times 10^{-9},\, 4.4\times 10^{-9},\, 8.0\times 10^{-9},\, 1.4\times 10^{-8},\, 2.5\times 10^{-8},\, 4.4\times 10^{-8},\, 6.0\times 10^{-8},\, 7.0\times 10^{-8},\, 7.5\times 10^{-8},\, 8.0\times 10^{-8})$$

- **Weak Scintillation**: $4.4\times 10^{-10} \dots 2.5\times 10^{-9}\,\text{m}^{-2/3}$ (Rytov variance $\sigma_R^2 \ll 1$)
- **Intermediate Regime**: $4.4\times 10^{-9} \dots 1.4\times 10^{-8}\,\text{m}^{-2/3}$ (onset of speckle formation)
- **Saturation Regime**: $2.5\times 10^{-8} \dots 8.0\times 10^{-8}\,\text{m}^{-2/3}$ (strong focusing, multiple scattering, scintillation saturation)

### Raw Dataset Audit (`data/v2/study`)
The dataset in `data/v2/study` contains exactly 39 shards at native resolution $500 \times 500$:

| Split | Shards | Realizations / Shard | Total Samples / Shard (15 classes) | Total Split Samples | Disk Footprint |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Train** | 13 | 200 | 3,000 | 39,000 | ~78 GB |
| **Val** | 13 | 50 | 750 | 9,750 | ~19.5 GB |
| **Test** | 13 | 50 | 750 | 9,750 | ~19.5 GB |
| **Total** | **39** | **300** | **4,500** | **58,500** | **~117 GB** |

### Mathematical Seed Disjointness Proof
To guarantee zero data contamination between training, validation, and testing, the shard seed allocations are strictly partitioned in [`data/v2/study/manifest.json`](file:///home/lzepedanunez_google_com/conditional_signal_classification/data/v2/study/manifest.json):

$$\mathcal{S}_{\text{train}} = [0,\, 39000), \quad \mathcal{S}_{\text{val}} = [39000,\, 48750), \quad \mathcal{S}_{\text{test}} = [48750,\, 58500)$$

$$\mathcal{S}_{\text{train}} \cap \mathcal{S}_{\text{val}} = \emptyset, \quad \mathcal{S}_{\text{train}} \cap \mathcal{S}_{\text{test}} = \emptyset, \quad \mathcal{S}_{\text{val}} \cap \mathcal{S}_{\text{test}} = \emptyset$$

Each turbulence level occupies a contiguous, non-overlapping 3,000-sample slice in training and 750-sample slices in validation and testing.

---

## 2. 50px Data Pack Audit & Memory Architecture

### Double-Check Verification of `data/packs/pairs/50/`
A comprehensive filesystem and cryptographic audit of `data/packs/` has verified that **the 13 turbulence levels are already fully packed at 50px resolution in `data/packs/pairs/50/`**:

| Pack Location | Resolution | Split | Shards | Tensor Shape | Dtype | Size | Manifest Checksum Mismatches |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `data/packs/pairs/50/train` | 50 px | train | 13 | `[39000, 50, 50, 1]` | `float16` | 186 MB | **0 (Verified)** |
| `data/packs/pairs/50/val` | 50 px | val | 13 | `[9750, 50, 50, 1]` | `float16` | 47 MB | **0 (Verified)** |

Both packs match `data/v2/study/manifest.json` with **0 SHA-256 mismatches**. No re-packing is required.

### Memory & I/O Footprint for 50px Study
- **Train Pack**: $39{,}000 \times 50 \times 50 \times 1 \times 2\,\text{bytes} = 195{,}000{,}000\,\text{bytes} \approx 186\,\text{MB}$.
- **Val Pack**: $9{,}750 \times 50 \times 50 \times 1 \times 2\,\text{bytes} = 48{,}750{,}000\,\text{bytes} \approx 47\,\text{MB}$.
- **Total In-Memory Footprint**: $\approx 233\,\text{MB}$.

When 16 concurrent training workers read via `np.memmap`, Linux maps this single file into the kernel page cache. The host pays **233 MB of page cache once**, rather than 16 separate copies of 78 GB raw `.h5` files.

### Upstream Accelerator Safety (Float16 to Float32 Cast)
As flagged by the JAX Runtime Expert, memmap packs store intensity as `float16`. 
- **Danger**: If uncast `float16` tensors are passed into `GroupNorm`, `LayerNorm`, or attention mechanisms, variance squaring $(\sum x_i^2)$ or attention exponentials $(\exp(q k^T / \sqrt{d}))$ easily exceed $65{,}504$, causing immediate `NaN` / `Inf` breakdown.
- **Guarantee**: In [`csc/data/transforms.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/csc/data/transforms.py) and [`csc/train/trainer.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/csc/train/trainer.py#L137-L145), the pipeline converts incoming samples to the model's configured `compute_dtype` (`float32`), ensuring all normalization and attention operations execute in 32-bit floating point.

---

## 3. Optimization Architecture: Cosine Schedule with Linear Ramp-Up

### Mathematical Formulation
The previous study used `ConstantSchedule(peak=1e-3)`. The new study replaces this with `CosineSchedule` configured with linear warmup.

The learning rate $\eta(t)$ at step $t \in [0, T_{\text{total}}]$ is defined by:

$$\eta(t) = \begin{cases} 
\eta_{\text{peak}} \cdot \left[ \eta_{\text{init}} + (1 - \eta_{\text{init}}) \frac{t}{T_{\text{warmup}}} \right], & 0 \le t \le T_{\text{warmup}} \\
\eta_{\text{peak}} \cdot \left[ \alpha + (1 - \alpha) \frac{1 + \cos\left( \pi \frac{t - T_{\text{warmup}}}{T_{\text{total}} - T_{\text{warmup}}} \right)}{2} \right], & T_{\text{warmup}} < t \le T_{\text{total}}
\end{cases}$$

### Hyperparameter Selection
```python
schedule = CosineSchedule(
    peak=1e-3,             # Maximum learning rate (eta_peak)
    warmup_steps=500,       # 5% of 10,000 total steps (T_warmup)
    warmup_init_frac=1e-4,  # Small non-zero start to kick-start gradient updates
    end_frac=1e-4,          # Residual learning rate at final step (alpha)
)
```

### Rationale for Hyperparameters
1. **Warmup Duration ($T_{\text{warmup}} = 500$ steps)**:
   - For batch size 64 over 39,000 training samples, 1 epoch $\approx 609$ steps.
   - 500 steps is $\sim 0.82$ epochs, allowing initial batch norm / layer norm statistics and feature map projections to stabilize before peak gradient updates.
2. **Non-Zero Initial Fraction ($\eta_{\text{init}} = 10^{-4}$)**:
   - With identity modulation (`init_scale=0.0`), starting with $\eta(0) = 0$ leaves the modulation parameters completely frozen on step 0. Setting $\eta_{\text{init}} = 10^{-4}$ allows parameter tracking to commence immediately.
3. **End Fraction ($\alpha = 10^{-4}$)**:
   - Decaying to an end fraction of $10^{-4}$ ($\text{LR} = 10^{-7}$) allows late-stage convergence without premature gradient freeze.

### Optax Transformation Chain & Parameter Masking
In [`csc/configs/base.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/csc/configs/base.py#L213-L248):
1. **Gradient Clipping**: Global norm clipping at `grad_clip_norm = 1.0` precedes optimizer update calculation.
2. **Weight Decay Masking (`_decay_mask`)**:
   - Only parameters with `ndim > 1` receive $L_2$ weight decay (`weight_decay = 1e-4`).
   - 1D biases and normalization scales are strictly excluded, preventing decay from collapsing batch norm or layer norm scaling factors.
   - 2D kernel matrices in FiLM / AdaLN modulation generators *do* receive weight decay, acting as a natural regularizer pulling the network towards identity when conditioning is uninformative.

### Flax NNX Checkpoint Resumption Determinism
In Flax NNX, `nnx.Optimizer` holds the `optax.OptState`, which stores the step integer in an `nnx.Variable`. When saving or restoring checkpoints via `CheckpointManager`, `nnx.state(state)` captures this step count. Upon resumption at step $K$, Optax evaluates the schedule at step $K$ rather than resetting to step 0.

---

## 4. Sweep Specification & Architecture Matrix

### Sweep Configuration File: `configs/sweeps/exhaustive_13cn2.py`
The new sweep file defines the complete combinatorial grid across backbones, mechanisms, and controls, pinned strictly to 50px resolution and isolated run naming.

### Architectural Backbones (8 Families)
As defined in [`configs/sweeps/_pairs.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/configs/sweeps/_pairs.py#L35):
1. `cnn`: Standard Convolutional Network (3 stages, channels `[20, 40, 80]`, GroupNorm)
2. `modal_projection`: Physics-Informed (orthonormal mode projection onto Zernike basis followed by CNN)
3. `shufflenet`: Efficient ConvNet (ShuffleNet-V2 with channel shuffle and depthwise separable convolutions)
4. `mixer`: MLP-Only Architecture (MLP-Mixer with patch and channel mixing MLPs)
5. `resnet`: Residual ConvNet (ResNet-18 with Group Normalization)
6. `convnext`: Modern ConvNet (ConvNeXt blocks with $7 \times 7$ depthwise convolutions and LayerNorm)
7. `vit`: Vision Transformer (Patch size $5 \times 5$, 100 tokens, 192 embed dim, 6 heads, 6 layers)
8. `swin`: Hierarchical Transformer (Shifted window self-attention, 4 stages)

### The 59 Experimental Variants per Seed

```
├── Baseline & Ceiling Controls (3 variants)
│   ├── plain                      # Unconditional backbone (mechanism="none")
│   ├── bn_adapt                   # Batch-norm adaptation to test turbulence
│   └── oracle_cn2                 # Upper bound ceiling: exact Cn2 scalar provided
│
├── Core Modulation Mechanisms (23 variants)
│   ├── film                       # All-stage FiLM (cnn, resnet, convnext, shufflenet, mixer, modal)
│   ├── film_late                  # Last-stage FiLM ablation (resnet, convnext)
│   ├── adaln                      # Standard AdaLN (vit, swin)
│   ├── adaln_zero                 # AdaLN-Zero identity start (vit, swin)
│   ├── xattn                      # Cross-attention over reference tokens (vit)
│   ├── token_concat_resampled     # Perceiver-style resampled reference tokens (vit)
│   ├── channel_concat             # Early channel concatenation (cnn)
│   ├── hypernet_lora_r4           # Low-rank hypernetwork rank 4 (resnet)
│   ├── hypernet_lora_r8           # Low-rank hypernetwork rank 8 (cnn, resnet, convnext, shufflenet, vit)
│   └── hypernet_lora_r16          # Low-rank hypernetwork rank 16 (resnet)
│
├── Representation & Regularization Ablations (10 variants)
│   ├── film_cnn_mean              # Spatial mean pooling vs DeepSets (cnn, resnet)
│   ├── adaln_zero_cnn_mean        # Spatial mean pooling vs DeepSets (vit)
│   ├── film_aux_cn2               # Auxiliary Cn2 regression loss weight=0.05 (cnn, resnet)
│   ├── adaln_zero_aux_cn2         # Auxiliary Cn2 regression loss weight=0.05 (vit)
│   ├── film_init01                # Gradient bypass init_scale=0.01 (resnet)
│   └── adaln_zero_init01          # Gradient bypass init_scale=0.01 (vit)
│
└── Empirical Null Controls (6 variants)
    └── global_ctrl                # Unmatched random turbulence references (cnn, resnet, vit, swin, mixer, modal)
```

**Total Configurations**: 59 variants $\times$ 2 seeds (`seed0`, `seed1`) = **118 total experimental runs**.

### Non-Overlapping Run Naming & Tagging
In `configs/sweeps/exhaustive_13cn2.py`:
```python
tag = "coarse50"  # Strictly pinned to 50px
name = f"exhaustive_13cn2/{tag}/{bb}/{arm_name}/seed{seed}"
tags = ("exhaustive_13cn2", tag, bb, arm_name, f"seed{seed}")
```
This guarantees that:
- Run paths are `runs/exhaustive_13cn2/exhaustive_13cn2/coarse50/{bb}/{arm_name}/seed{seed}/...`
- No collisions can ever occur with `runs/exhaustive/exhaustive/coarse50/...`.

### Static Shape Guarantee at 50px
At 50px resolution, patch sizes and stride divisors are verified:
- ViT patch size: $5 \times 5 \implies 10 \times 10 = 100$ tokens. Divides 50 evenly.
- CNN / ResNet downsampling: $50 \to 25 \to 13 \to 7$. Feature maps remain positive and strictly non-zero across all stages.
- Batch size: Fixed at 64 during training. Zero dynamic shape recompilation in XLA.

---

## 5. Non-Overlapping Cluster Infrastructure & Execution Script

### Cluster Profile (`node turbulence`)
- **Hardware**: Single workstation / server node with **16x NVIDIA GPUs**.
- **System Memory**: High-capacity host RAM backing Linux page cache.
- **Storage**: Fast local NVMe scratch storage.

### Workspace Isolation Specification

| Resource | Previous Study (`runs/exhaustive`) | New Study (`runs/exhaustive_13cn2`) | Overlap Risk |
| :--- | :--- | :--- | :--- |
| **Root Workdir** | `runs/exhaustive` | `runs/exhaustive_13cn2` | **Zero (Disjoint directories)** |
| **Run Name Prefix** | `exhaustive/coarse50/...` | `exhaustive_13cn2/coarse50/...` | **Zero (Unique namespace)** |
| **State Database** | `runs/exhaustive/sweep.db` | `runs/exhaustive_13cn2/sweep.db` | **Zero (Fresh isolated DB)** |
| **Sweep Logs** | `runs/exhaustive/sweep_logs` | `runs/exhaustive_13cn2/sweep_logs` | **Zero (Disjoint directories)** |
| **Eval Logs** | `runs/exhaustive/sweep_eval_logs`| `runs/exhaustive_13cn2/sweep_eval_logs` | **Zero (Disjoint directories)** |
| **Data Packs** | `data/packs/pairs/50` | `data/packs/pairs/50` | **Shared Read-Only (Audited 13 shards)** |

### Runner Script: `scripts/study_conditioning/08_exhaustive_13cn2.sh`

```bash
#!/usr/bin/env bash
# ==============================================================================
# Exhaustive Conditioning Study on 13 Turbulence Levels across 16 GPUs (50px)
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

export SWEEP="configs/sweeps/exhaustive_13cn2.py"
export WORKDIR="${WORKDIR:-runs/exhaustive_13cn2}"
export SEEDS="${SEEDS:-0,1}"
export CSC_EXHAUSTIVE_SEEDS="${SEEDS}"
export DATA_CONFIG="${DATA_CONFIG:-study500}"
export DATA_DIR="${DATA_DIR:-data/v2/study}"
export GPUS="${GPUS:-0-15}"
export PYTHON="${PYTHON:-/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python}"
export JOBS_PER_GPU="${JOBS_PER_GPU:-1}"
export JOBS_PER_GPU_EVAL="${JOBS_PER_GPU_EVAL:-4}"
export PACKS="${PACKS:-data/packs/pairs}"

# Strictly pin resolution to 50px
export CSC_EXHAUSTIVE_RESOLUTION="50"
TARGET_RES="50"

source scripts/study_conditioning/_common.sh
export SWEEP="configs/sweeps/exhaustive_13cn2.py"

# Pre-flight sanitation: clean leaked POSIX shared memory segments from Python multiprocessing
echo "=== Purging orphaned POSIX shared memory objects..."
find /dev/shm -user "$(whoami)" -name "psm_*" -delete 2>/dev/null || true

ensure_manifest

export CSC_EXHAUSTIVE_DATA="${DATA_CONFIG}"
export CSC_EXHAUSTIVE_STEPS="${STEPS:-10000}"
export CSC_EXHAUSTIVE_PACKS="${PACKS}"

# Preflight verification of existing 13-level memmap packs at 50px
echo "=== Verifying 13-level memmap packs in ${PACKS}/${TARGET_RES}..."
for split in train val; do
    out_dir="${PACKS}/${TARGET_RES}/${split}"
    if [[ ! -f "${out_dir}/header.json" ]]; then
        echo "Pack ${out_dir} not found! Packing ${split} split at ${TARGET_RES}px..."
        "${PYTHON}" scripts/pack_memmap.py \
            --manifest "${MANIFEST}" \
            --dataset "study500/${split}/all_cn2" \
            --register "configs/data/${DATA_CONFIG}.py" \
            --resolution "${TARGET_RES}" \
            --workers 13 \
            --out "${out_dir}"
    else
        echo "Pack ${out_dir} exists. Verifying SHA-256 against manifest..."
        "${PYTHON}" scripts/pack_memmap.py \
            --manifest "${MANIFEST}" \
            --dataset "study500/${split}/all_cn2" \
            --register "configs/data/${DATA_CONFIG}.py" \
            --out "${out_dir}" \
            --verify
    fi
done

# Set SQLite WAL mode on workdir initialization
mkdir -p "${WORKDIR}"
if [[ ! -f "${WORKDIR}/sweep.db" ]]; then
    "${PYTHON}" -c "
import sqlite3
con = sqlite3.connect('${WORKDIR}/sweep.db')
con.execute('PRAGMA journal_mode=WAL;')
con.execute('PRAGMA busy_timeout=30000;')
con.commit()
con.close()
"
fi

echo "=== Launching 118-run training sweep across GPUs ${GPUS} (50px, workdir: ${WORKDIR})..."
"${PYTHON}" -m csc.launch.sweep \
    --sweep "${SWEEP}" \
    --manifest "${MANIFEST}" \
    --workdir "${WORKDIR}" \
    --gpus "${GPUS}" \
    --jobs-per-gpu "${JOBS_PER_GPU}" \
    --python "${PYTHON}" \
    --resume

echo "=== Training complete. Launching parallel evaluation queue across GPUs ${GPUS}..."
"${PYTHON}" -m csc.launch.sweep_eval \
    --workdir "${WORKDIR}" \
    --manifest "${MANIFEST}" \
    --register "configs/data/${DATA_CONFIG}.py" \
    --gpus "${GPUS}" \
    --jobs-per-gpu "${JOBS_PER_GPU_EVAL}" \
    --python "${PYTHON}" \
    --checkpoint best

echo "================================================================================"
echo " 13-Level Exhaustive Conditioning Study Completed Successfully!"
echo " Workdir: ${WORKDIR}"
echo "================================================================================"
```

### Execution Metrics & Timing Estimates
- **Training**:
  - 118 jobs distributed across 16 GPUs = $\lceil 118 / 16 \rceil = 8$ waves of sequential runs.
  - Average run duration at 10,000 steps $\approx 25\,\text{minutes}$.
  - Total Training Wall Time $\approx 8 \times 25\,\text{minutes} \approx \mathbf{3.3\,\text{hours}}$.
- **Evaluation**:
  - 64 concurrent evaluation slots (4 per GPU).
  - Scoring 13 test sets plus shuffled reference controls takes $\approx 3\,\text{minutes}$ per model.
  - Total Evaluation Wall Time $\approx \lceil 118 / 64 \rceil \times 3\,\text{minutes} \approx \mathbf{6\,\text{minutes}}$.
- **Total End-to-End Execution**: Under **4 hours**.

---

## 6. Evaluation Protocol & Scientific Analysis

### Addressing the Adversarial Critic's Findings
The Adversarial Scientific Auditor identified three critical risks:
1. **Eval Dataset Registry Crash**: In the previous study, 86 evaluation jobs failed due to `KeyError: study500/test/all_cn2`.
   - *Mitigation*: Both `configs/data/study500.py` and `configs/sweeps/exhaustive_13cn2.py` register explicit aliases and `sweep_eval` is passed `--register configs/data/study500.py`.
2. **Remainder Batch Recompilation**: Evaluation over 750 samples per shard with batch size 64 leaves a remainder batch of $750 \pmod{64} = 46$ samples, triggering XLA recompilation on the final batch.
   - *Mitigation*: Set `eval_batch_size=50` (since 750 divides cleanly by 50: $750 / 50 = 15$ exact static batches). This guarantees **zero dynamic batch shapes**, preventing XLA compilation thrashing during evaluation.
3. **Metric Distortion from Density Skew**: The 13-level grid has 5 levels in the highest half-decade ($6.0 \times 10^{-8} \dots 8.0 \times 10^{-8}$). Simple macro-averaging over `all_cn2` overweights the failure regime.
   - *Mitigation*: Adopt the log-trapezoidal Area Under the Curve metric.

### Metric Specification: Log-Trapezoidal Area Under the Curve ($\text{AUC}_{\text{log}}$)
Rather than relying on raw mean accuracy, models are ranked by their integrated performance across the logarithmic turbulence spectrum:

$$\text{AUC}_{\text{log}} = \frac{1}{\log_{10}(C_{n,\text{max}}^2) - \log_{10}(C_{n,\text{min}}^2)} \sum_{i=1}^{12} \frac{\text{Acc}(C_{n,i}^2) + \text{Acc}(C_{n,i+1}^2)}{2} \left[ \log_{10}(C_{n,i+1}^2) - \log_{10}(C_{n,i}^2) \right]$$

### Primary Evaluation Reporting Deliverables
1. **Per-$C_n^2$ Degradation Curves**: 13 discrete evaluation points per model comparing `plain` vs `conditioned` across all 8 backbones.
2. **Null Hypothesis Control Gap ($\Delta_{\text{null}}$)**:
   $$\Delta_{\text{null}}(C_n^2) = \text{Acc}_{\text{same\_cn2}}(C_n^2) - \text{Acc}_{\text{shuffled}}(C_n^2)$$
   A positive gap proves the model exploits physical channel matching rather than extracting generic statistical regularization from extra data.
3. **Capacity Thresholds**: $C_{n,80\%}^2$ (the turbulence strength at which accuracy drops below 80%) to measure operational range extension.
4. **Bootstrap Confidence Intervals**: 1,000 resamples computed per turbulence level for rigorous statistical error bounds.

---

## 7. Step-by-Step Implementation Roadmap

| Step | Action Item | Target Files | Verification Method |
| :--- | :--- | :--- | :--- |
| **1** | Verify 39-shard dataset and manifest | `data/v2/study/manifest.json` | Run `check_seed_disjointness` and verify all 13 $C_n^2$ levels present. (Done & Verified) |
| **2** | Audit existing 13-level 50px memmap packs | `data/packs/pairs/50/{train,val}` | Run SHA-256 cross-check against manifest; verify zero mismatches. (Done & Verified) |
| **3** | Create new isolated sweep configuration | `configs/sweeps/exhaustive_13cn2.py` | Verify 118 jobs with prefix `exhaustive_13cn2/coarse50/` and cosine schedule. |
| **4** | Build isolated 16-GPU runner script | `scripts/study_conditioning/08_exhaustive_13cn2.sh` | Bash syntax check (`bash -n`), verify WAL pragma, workdir `runs/exhaustive_13cn2`. |
| **5** | Dry-run verification | `runs/exhaustive_13cn2` | Launch `csc-sweep --dry-run` and `csc-train --dry-run` for 1 conditional and 1 baseline job. |
| **6** | Execute training & parallel evaluation | `runs/exhaustive_13cn2` | Full cluster execution across GPUs 0-15; monitor via `runs/exhaustive_13cn2/sweep.db`. |
| **7** | Generate figures & results index | `docs/paper_figures_plan.md`, `scripts/build_results_index.py` | Build results database, generate 13-point performance curves and pair comparisons. |

---

## 8. Summary of Reviewer Critiques & Integrated Solutions

| Reviewer Role | Critique / Potential Failure Mode | Implemented Technical Solution |
| :--- | :--- | :--- |
| **User Constraint** | User requests strictly 50px resolution and zero run overlap. | Pin `resolution=50` (`coarse50`); isolate workdir to `runs/exhaustive_13cn2` with unique run prefixes. |
| **ML Infrastructure** | Reusing stale packs with old headers. | Double-check verified `data/packs/pairs/50/` holds 13 shards with 0 hash mismatches. |
| **ML Infrastructure** | SQLite lock contention across 16 train / 64 eval workers. | Enable SQLite WAL mode (`PRAGMA journal_mode=WAL;`) and 30-second busy timeout in isolated DB. |
| **ML Infrastructure** | Leaked `/dev/shm/psm_*` shared memory objects crash host. | Add automated pre-flight `find /dev/shm -name "psm_*" -delete` trap in runner script. |
| **JAX Runtime** | ViT/Swin patch divisibility and dynamic shape recompilation at 50px. | Patch size $5\times 5$ divides 50px into 100 tokens; candidate selector guarantees static shapes. |
| **JAX Runtime** | Remainder batch in eval ($750 \pmod{64} = 46$) thrashes XLA compilation. | Set `eval_batch_size=50` ($750 / 50 = 15$ exact static batches, 0 remainder). |
| **JAX Runtime** | Float16 inputs overflow during LayerNorm / GroupNorm variance squaring. | Pipeline explicitly upcasts input batches to `float32` prior to normalization. |
| **Flax / Optax** | Identity start (`init_scale=0.0`) + $\text{LR}=0$ at step 0 freezes modulation gradients. | Set `warmup_init_frac=1e-4` in `CosineSchedule` so parameters update immediately. |
| **Flax / Optax** | Weight decay on 1D normalization scales collapses layer representations. | `_decay_mask` masks out parameters with `ndim <= 1`, only decaying 2D weights. |
| **Adversarial Auditor** | Confounding LR schedule change with 13-level dataset expansion. | Maintain explicit baseline comparisons and log optimizer curves alongside loss curves. |
| **Adversarial Auditor** | 86 previous eval failures due to unregistered `study500/test/all_cn2`. | Pass explicit `--register configs/data/study500.py` in `sweep_eval` and alias registry names. |
| **Adversarial Auditor** | Dense high-turbulence sampling artificially crushes mean accuracy. | Report log-trapezoidal $\text{AUC}_{\text{log}}$ and per-$C_n^2$ curves with bootstrap intervals. |
