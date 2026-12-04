# Scripts

Utility and paper-reproduction scripts for training, dataset generation, post-hoc evaluation, LaTeX table generation, physics diagnostics, and result auditing.

*(Figure-plotting scripts live inside the paper directory at [optics_letters/scripts/](../optics_letters/scripts/README.md), numbered by figure in the manuscript.)*

---

## General Scripts (`scripts/`)

| Script | Purpose | Example Usage |
|---|---|---|
| `scripts/train_model.sh` | Rebuilds `<data_dir>/manifest.json` (with disjoint seed-range verification), trains a single experiment config via `csc-train`, and evaluates its `best` checkpoint via `csc-eval`. | `scripts/train_model.sh configs/experiments/resnet_channel_concat.py data/v2/study50_pilots_hrmix` |
| `scripts/build_results_index.py` | Walks a `runs/` directory (JAX-free, via `csc.eval.io`), discovers every `results.h5`, and writes a consolidated Markdown table + JSON summary index. | `python scripts/build_results_index.py --runs runs/pilot_study/all_per_image_zscore_10k_hrmix --out results/index.md` |

---

## Paper Reproduction Scripts (`scripts/paper/`)

### Orchestration

| Script | Purpose |
|---|---|
| `scripts/paper/reproduce_all.sh` | End-to-end 8-stage reproduction driver (`STAGES=data,lrsweep,core,appendix,rho,evals,figures,audit`). Resumable via `csc-sweep --resume`; invokes the data generators, training sweeps, post-hoc evaluations, LaTeX table builders, `optics_letters/scripts/fig*.py`, asset sync to `optics_letters/arxiv/figures/`, and HDF5 integrity audit. |

### Dataset Generation (Uniform `1000 × 1000 × 200` Split-Step Fourier Grid)

| Script | Purpose | Outputs |
|---|---|---|
| `scripts/paper/gen_exact_dataset.py` | Generates the 39 main shards (13 $C_n^2$ levels × `{train, val, test}`, `200/50/50` realizations × 15 classes × `(1 signal + 4 pilots)`, `dx = 50 µm`, `dz = 1.25 cm`, `20×20` intensity binning -> `50×50` detector pixels) and writes `manifest.json`. | `data/v2/study50_pilots_hrmix/` |
| `scripts/paper/gen_e7_rho_data.py` | Generates partial-coherence shards where pilot refractive-index volumes satisfy $\delta n_p = \rho\,\delta n + \sqrt{1-\rho^2}\,\delta n'$ (`--test-only` for zero-shot $\rho \in \{0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99\}$; full splits via `CSC_E7_TRAIN_RHOS="0,0.5,0.9"` for retrained controls). | `data/v2/study50_pilots_hrmix_rho*/` |

### Hyperparameter Selection & Post-Hoc Evaluation

| Script | Purpose | Outputs |
|---|---|---|
| `scripts/paper/select_hrmix_lrs.py` | Reads the 180-run 6-LR validation sweep (`runs/pilot_study/all_per_image_zscore_10k_hrmix_lrsweep/`), selects the peak LR per `(backbone, arm)` strictly by validation accuracy, and writes the locked lookup table when `--apply` is passed. | `configs/sweeps/best_lrs.json`, `optics_letters/figures/hrmix_lr_sweep.json` |
| `scripts/paper/eval_many.py` | Multi-GPU parallel wrapper around `csc-eval` for evaluating arbitrary glob-matched sets of finished runs under custom inference flags (used for variable-$K \in \{0,1,2,3,4\}$ evaluation `best_k{K}`). | `<run>/eval/<name>/results.h5` |
| `scripts/paper/eval_e7_e8.py` | Multi-GPU evaluator for zero-shot partial-coherence tests (`--mode e7`, scoring $\rho=1$ models across decorrelated $\rho$ test shards) and zero-shot pure Poisson shot-noise tests (`--mode e8_clean`, fixed per-frame and equal-total photon budgets). | `<run>/eval/best_rho*/`, `<run>/eval/best_*phot*/` |

### LaTeX Tables, Physics Diagnostics & Audit

| Script | Purpose | Outputs |
|---|---|---|
| `scripts/paper/table_hrmix.py` | Aggregates the 150 core benchmark runs (10 backbones × 3 arms × 5 seeds) into **Table 2** of the paper (Strong & Overall accuracy, mean ± std). | `optics_letters/figures/tables/table_hrmix.tex`, `optics_letters/figures/hrmix_comparison.json` |
| `scripts/paper/table_warmstart.py` | Aggregates the compute-matched 20k `plain` control, warm-started frozen-backbone (`warm_frozen`), warm-started full fine-tuning (`warm_finetune`), and from-scratch 10k arms into **Table 3** of the paper. | `optics_letters/figures/tables/table_warmstart.tex`, `optics_letters/figures/table_warmstart.json` |
| `scripts/paper/table_null.py` | Runs batch-deranged shuffled-pilot null evaluations (`--run-eval`, via `csc-eval --shuffle-pilots`) across all 10 backbones × 2 conditioned arms × 5 seeds and exports **Table 5** of the paper. | `optics_letters/figures/tables/table_null.tex`, `optics_letters/figures/table_null.json` |
| `scripts/paper/turbulence_diagnostics.py` | Computes physical turbulence diagnostics across all 13 $C_n^2$ levels (plane-wave Rytov variance $\sigma_R^2$, Fried parameter $r_0/\Delta x$, discrete-spectrum phase coherence length $r_c/\Delta x$, unbinned & binned scintillation index $\sigma_I^2$, within-class cosine similarity, LOO centroid accuracy) plus $2\times$ axial ($n_z=400$) and $1.5\times$ transverse ($N=1500$) grid-convergence controls. | `optics_letters/figures/turbulence_diagnostics.json`, `optics_letters/figures/tables/turbulence_diagnostics.tex` |
| `scripts/paper/audit_accuracy.py` | Cross-checks HDF5 `results.h5` integrity, sample counts, seed coverage, and numerical consistency across all 2,275 paper runs. | Verification report on stdout |
