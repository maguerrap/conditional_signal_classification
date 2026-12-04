---
name: reproduce-paper
description: >-
  Step-by-step runbook to reproduce every dataset, experiment, evaluation, figure, LaTeX table,
  diagnostic, and the arXiv PDF for "Conditional Classification of Structured Light Propagating in
  Turbulent Media" on the uniform 1000x1000x200 grid. Use whenever the user asks to replicate the
  paper, regenerate datasets or sweeps, run post-hoc evaluations, rebuild figures/tables, or audit
  results against the published numbers.
---

# Reproducing *"Conditional Classification of Structured Light Propagating in Turbulent Media"*

This skill gives the exact, end-to-end instructions to reproduce every table, figure, and diagnostic in `optics_letters/arxiv/arxiv_main.tex` from scratch (or resume/rerun any individual stage).

All results in the paper use a **single uniform `1000 × 1000 × 200` split-step Fourier grid** (`dx = 50 µm`, `dz = 1.25 cm`, `Z = 2.5 m`, `pml_width = 40`, `20 × 20` intensity binning onto `50 × 50` detector pixels, family `lg15/res50_bin20`) across all 13 turbulence levels $C_n^2 \in [4.4 \times 10^{-10}, 8.0 \times 10^{-8}]\,\mathrm{m}^{-2/3}$.

---

## 0. Environment Setup & Verification

```bash
# 1. Install csc (with CUDA JAX + dev/analysis extras)
pip install -e ".[cuda,dev,analysis]"

# 2. Required ONLY for Stage 1 (data generation) and physics diagnostics:
pip install -e /path/to/paraxial_wave_solver

# 3. Verify package, configs, and tests before launching GPU workloads
JAX_PLATFORMS=cpu pytest -q -m "not slow"
```

---

## 1. One-Command Orchestrator (`scripts/paper/reproduce_all.sh`)

The full study consists of **8 resumable stages** orchestrated by `scripts/paper/reproduce_all.sh`:

| Stage | Name | Work Performed | Outputs |
|---|---|---|---|
| 1 | `data` | 39 main shards (`rho=1`) + 156 partial-coherence shards (`rho in {0, 0.5, 0.9, 0.99}`) at `1000×1000×200` | `data/v2/study50_pilots_hrmix/` & `data/v2/study50_pilots_hrmix_rho*/` |
| 2 | `lrsweep` | 6-LR validation sweep (`1e-4`..`1e-2`, seed 0, 10k steps: 180 runs) + validation LR selection | `runs/pilot_study/all_per_image_zscore_10k_hrmix_lrsweep/` + `configs/sweeps/best_lrs.json` |
| 3 | `core` | Main 10-backbone × 3-arm × 5-seed benchmark (150 runs, 10k steps) | `runs/pilot_study/all_per_image_zscore_10k_hrmix/` |
| 4 | `appendix` | All appendix sweeps (1,825 runs): 20k plain, warm-frozen/warm-FT, 2×-width capacity, variable-$K$, fixed-$K$, single-pilot identity, $C_n^2$ extrapolation, token concatenation, photon-budget noisy training | `runs/pilot_study/all_per_image_zscore_*_hrmix*` & `extrap_*` |
| 5 | `rho` | Retrained partial-coherence sweeps for $\rho \in \{0, 0.5, 0.9\}$ across 4 backbones × 2 arms × 5 seeds (120 runs) | `runs/pilot_study/all_per_image_zscore_10k_hrmix_rho{0,0.5,0.9}/` |
| 6 | `evals` | Shuffled-pilot derangement null, variable-$K \in \{0..4\}$, zero-shot $\rho$ evals, clean-model shot-noise evals | `eval/best_shuffled/`, `eval/best_k{0..4}/`, `eval/rho*/`, `eval/phot*/` |
| 7 | `figures` | Turbulence diagnostics & LaTeX tables (`scripts/paper/`), all 19 paper figures (`optics_letters/scripts/fig*.py`), and sync to `optics_letters/arxiv/figures/` | `optics_letters/figures/` & `optics_letters/arxiv/figures/` |
| 8 | `audit` | Cross-check HDF5 `results.h5` integrity and run counts across all 2,275 runs | stdout audit report |

**Total training runs:** `180 + 150 + 1,825 + 120 = 2,275` runs (10k steps each, except 50 runs at 20k steps).

```bash
# Run everything end-to-end on GPUs 0-7 (2 concurrent jobs per GPU):
GPUS=0-7 JOBS_PER_GPU=2 scripts/paper/reproduce_all.sh

# Or run individual stages (always safe to re-run; csc-sweep --resume skips finished jobs):
STAGES=data GPUS=0-7 scripts/paper/reproduce_all.sh
STAGES=lrsweep,core GPUS=0-7 JOBS_PER_GPU=2 scripts/paper/reproduce_all.sh
STAGES=appendix,rho GPUS=0-7 JOBS_PER_GPU=2 scripts/paper/reproduce_all.sh
STAGES=evals,figures,audit GPUS=0-7 JOBS_PER_GPU=2 scripts/paper/reproduce_all.sh
```

---

## 2. Detailed Stage-by-Stage Commands

### Stage 1: Generate Uniform `1000 × 1000 × 200` Datasets (`data`)

```bash
# Main dataset: 13 Cn2 levels x (train=200, val=50, test=50 realizations) x 15 classes x (1 signal + 4 pilots) = 39 shards
python scripts/paper/gen_exact_dataset.py --gpus 0,1,2,3,4,5,6,7

# Zero-shot partial-coherence test shards for rho in {0, 0.5, 0.9, 0.99} (52 shards)
python scripts/paper/gen_e7_rho_data.py --gpus 0,1,2,3,4,5,6,7 --test-only

# Train/val/test partial-coherence shards for retrained rho in {0, 0.5, 0.9} (104 additional shards)
CSC_E7_TRAIN_RHOS="0,0.5,0.9" python scripts/paper/gen_e7_rho_data.py --gpus 0,1,2,3,4,5,6,7
```

Each shard directory automatically writes a verified `manifest.json` with disjoint seed ranges across `train`/`val`/`test`.

### Stage 2: Validation Learning-Rate Selection (`lrsweep`)

Runs 10 backbones × 3 arms (`plain`, `same_real_global`, `same_real_spatial`) × 6 learning rates (`1e-4, 3e-4, 1e-3, 3e-3, 5e-3, 1e-2`) on seed 0 (180 runs), then selects each `(backbone, arm)` peak LR strictly by **validation** accuracy and writes `configs/sweeps/best_lrs.json`:

```bash
CSC_PILOT_MULTI_QUEUE=hrmix_lrsweep_full \
    csc-sweep --sweep configs/sweeps/pilot_hypothesis.py \
              --manifest data/v2/study50_pilots_hrmix/manifest.json \
              --gpus 0-7 --jobs-per-gpu 2 --resume

JAX_PLATFORMS=cpu python scripts/paper/select_hrmix_lrs.py --from-lrsweep-only --apply
```

### Stage 3: Main 10-Backbone Benchmark (`core`)

Runs all 10 backbones × 3 arms × 5 seeds (`0..4`) at the validation-selected LRs from `configs/sweeps/best_lrs.json` (150 runs):

```bash
CSC_PILOT_MULTI_QUEUE=hrmix_core_all \
    csc-sweep --sweep configs/sweeps/pilot_hypothesis.py \
              --manifest data/v2/study50_pilots_hrmix/manifest.json \
              --gpus 0-7 --jobs-per-gpu 2 --resume
```

### Stage 4: Appendix Sweeps (`appendix`)

Launches all 1,825 appendix runs in one resumable sweep queue (`hrmix_appendix_all` in `configs/sweeps/pilot_hypothesis.py`):
- 20k-step unconditioned control (50 runs)
- Warm-started frozen-backbone & full fine-tuning controls (200 runs)
- 2×-width / 4×-parameter capacity control (150 runs)
- Variable-$K$ uniform training (100 runs), fixed-$K \in \{1,2,3\}$ (300 runs), and single-pilot mode identity (400 runs)
- $C_n^2$ extrapolation holdout training on $C_n^2 \le 4.4\times 10^{-8}$ (150 runs)
- Token concatenation LR sweep + 5-seed runs for ViT-Tiny, Swin-Tiny, Funnel-ViT, VMamba + mid-depth ViT (200 runs)
- Photon-budget noisy training for $N_\mathrm{ph} \in \{10^2, 3\times 10^2, 10^3, 3\times 10^3, 10^4\}$ under fixed per-frame and equal total photon budgets (275 runs)

```bash
CSC_PILOT_MULTI_QUEUE=hrmix_appendix_all \
    csc-sweep --sweep configs/sweeps/pilot_hypothesis.py \
              --manifest data/v2/study50_pilots_hrmix/manifest.json \
              --gpus 0-7 --jobs-per-gpu 2 --resume
```

### Stage 5: Retrained Partial-Coherence Sweeps (`rho`)

Retrains `resnet`, `vit`, `fno`, `vmamba` × `{same_real_spatial, same_real_global}` × 5 seeds on $\rho \in \{0, 0.5, 0.9\}$ (120 runs):

```bash
for RHO in 0 0.5 0.9; do
    CSC_PILOT_STEPS=10000 CSC_PILOT_WARMUP=500 CSC_PILOT_SEEDS=0,1,2,3,4 \
    CSC_PILOT_SCENARIO=all CSC_PILOT_K_MAX=4 CSC_PILOT_K_TRAIN=fixed CSC_PILOT_LR=best \
    CSC_PILOT_TAG_SUFFIX="_10k_hrmix_rho${RHO}" \
    CSC_PILOT_BACKBONES="resnet,vit,fno,vmamba" CSC_PILOT_ARMS="same_real_spatial,same_real_global" \
        csc-sweep --sweep configs/sweeps/pilot_hypothesis.py \
                  --manifest "data/v2/study50_pilots_hrmix_rho${RHO}/manifest.json" \
                  --gpus 0-7 --jobs-per-gpu 2 --resume
done
```

### Stage 6: Post-Hoc Evaluations (`evals`)

```bash
# 1. Shuffled-pilot derangement null test (all 10 backbones x 2 conditioned arms x 5 seeds)
python scripts/paper/table_null.py --run-eval --gpus 0-7 --jobs-per-gpu 2

# 2. Variable-K inference curves (K = 0, 1, 2, 3, 4 on uniformly-trained K_max=4 models)
for K in 0 1 2 3 4; do
    python scripts/paper/eval_many.py \
        --glob "runs/pilot_study/all_per_image_zscore_10k_hrmix_kuni/*/*/seed*/*" \
        --manifest data/v2/study50_pilots_hrmix/manifest.json \
        --gpus 0-7 --jobs-per-gpu 2 --k "${K}" --name "best_k${K}"
done

# 3. Zero-shot partial-coherence evaluation (rho in {0, 0.5, 0.9, 0.99})
python scripts/paper/eval_e7_e8.py --gpus 0,1,2,3,4,5,6,7 --jobs-per-gpu 2 --mode e7

# 4. Zero-shot clean-model shot-noise evaluation (N_ph in {1e2..1e4}, equal & per-frame budgets)
python scripts/paper/eval_e7_e8.py --gpus 0,1,2,3,4,5,6,7 --jobs-per-gpu 2 --mode e8_clean
```

### Stage 7: Regenerate All Figures, Tables, Diagnostics & Manuscript PDF (`figures`)

Most plotting scripts (`optics_letters/scripts/fig*.py`) and table builders (`scripts/paper/table_*.py`) run on CPU in seconds (`JAX_PLATFORMS=cpu`); `scripts/paper/turbulence_diagnostics.py` benefits from GPU if recomputing field statistics.

```bash
# Run all figure/table/diagnostic scripts and sync into optics_letters/arxiv/figures/
STAGES=figures scripts/paper/reproduce_all.sh

# Compile the arXiv LaTeX manuscript (requires pdflatex + bibtex)
(cd optics_letters/arxiv && pdflatex -interaction=nonstopmode arxiv_main.tex && bibtex arxiv_main && pdflatex -interaction=nonstopmode arxiv_main.tex && pdflatex -interaction=nonstopmode arxiv_main.tex)

# Rebuild the self-contained arXiv submission tarball
tar -czf optics_letters/arxiv_submission.tar.gz -C optics_letters/arxiv arxiv_main.tex arxiv_main.bbl reference.bib figures
```

### Stage 8: Automated Integrity Audit (`audit`)

```bash
JAX_PLATFORMS=cpu python scripts/paper/audit_accuracy.py
```

---

## 3. Expected Headline Benchmark Numbers (Verification Targets)

Mean ± std test accuracy (%) over 5 seeds (`table_main.tex`, `Strong` = average over $C_n^2 \in \{4.4, 6.0, 7.0, 7.5, 8.0\} \times 10^{-8}\,\mathrm{m}^{-2/3}$; `Overall` = all 13 levels):

| Backbone | No pilots (Strong / Overall) | Global FiLM/AdaLN-Zero (Strong / Overall) | Channel concat (Strong / Overall) |
|---|---|---|---|
| CNN-3 | `51.87 ± 0.58` / `78.18 ± 0.41` | `81.87 ± 0.96` / `92.18 ± 0.48` | `98.43 ± 0.24` / `99.40 ± 0.07` |
| ResNet-18 (GN) | `53.85 ± 1.05` / `79.28 ± 0.42` | `84.03 ± 2.00` / `93.24 ± 0.80` | `99.03 ± 0.27` / `99.65 ± 0.09` |
| ConvNeXt-F | `52.90 ± 1.28` / `78.06 ± 0.34` | `79.43 ± 0.94` / `90.01 ± 0.63` | `97.61 ± 0.30` / `99.09 ± 0.08` |
| ShuffleNet-V2 | `52.30 ± 1.94` / `78.47 ± 1.48` | `83.53 ± 1.02` / `93.17 ± 0.38` | `98.55 ± 0.06` / `99.46 ± 0.05` |
| FNO-2D | `51.65 ± 0.49` / `79.99 ± 0.08` | `77.70 ± 0.98` / `91.51 ± 0.32` | `98.63 ± 0.12` / `99.49 ± 0.04` |
| MLP-Mixer | `50.59 ± 0.75` / `77.64 ± 0.39` | `82.07 ± 0.63` / `92.25 ± 0.32` | `96.70 ± 0.45` / `98.43 ± 0.30` |
| ViT-Tiny | `47.79 ± 0.44` / `75.22 ± 0.12` | `79.54 ± 1.08` / `90.40 ± 0.56` | `96.87 ± 0.34` / `97.83 ± 0.22` |
| Swin-Tiny | `48.93 ± 0.38` / `76.08 ± 0.15` | `81.09 ± 0.49` / `91.82 ± 0.30` | `94.17 ± 0.48` / `96.41 ± 0.52` |
| Funnel-ViT | `48.69 ± 0.91` / `75.79 ± 0.40` | `80.92 ± 0.73` / `91.04 ± 0.34` | `96.85 ± 0.30` / `97.83 ± 0.16` |
| VMamba | `49.57 ± 0.31` / `75.45 ± 0.45` | `75.39 ± 2.02` / `88.22 ± 1.03` | `95.69 ± 0.80` / `97.50 ± 0.26` |

- **Training-free incoherent template matcher (`optics_letters/scripts/fig02_09_10_hero_and_all_backbones.py`):** `~95.6%` at the strongest level $C_n^2 = 8.0 \times 10^{-8}\,\mathrm{m}^{-2/3}$.
- **Shuffled-pilot null (`table_null.tex`):** Global conditioning drops from `88.2–93.2%` to `69.0–75.2%`; channel concatenation collapses from `96.4–99.7%` to `37.9–54.8%`.
- **Token concatenation (`table_token_concat.tex`, Strong / Overall):** ViT-Tiny `94.4 ± 0.9` (`97.2`), Swin-Tiny `95.9 ± 1.0` (`98.0`), Funnel-ViT `89.3 ± 0.4` (`94.6`), VMamba `89.0 ± 0.6` (`95.1`); mid-depth ViT `78.7 ± 1.7` (`89.0`).

---

## 4. Resumability & Troubleshooting Notes

- **Resuming interrupted sweeps:** Always pass `--resume` to `csc-sweep`. Completed jobs are skipped via `<workdir>/sweep.db` AND by checking for `eval/best/results.h5` + `summary.json`.
- **Dry-run any queue before launching:** Pass `--dry-run` to `csc-sweep` with the desired `CSC_PILOT_MULTI_QUEUE=...` to verify exact job count, workdirs, and resolved hyperparameters.
- **CPU-only figure regeneration:** If `runs/` and `data/` are already populated, `STAGES=figures,audit scripts/paper/reproduce_all.sh` regenerates every plot and LaTeX table without modifying any trained checkpoints.
- **Warm-start dependency:** Inside `hrmix_appendix_all`, warm-start runs read checkpoints from `runs/pilot_study/all_per_image_zscore_10k_hrmix/<backbone>/plain/seed<S>/`, so always finish Stage 3 (`core`) before Stage 4 (`appendix`).
