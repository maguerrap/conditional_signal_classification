# Scripts

Utility and paper-reproduction scripts for the Conditional Signal Classification (`csc`) study.

## General Utilities
- `scripts/train_model.sh` — Rebuild manifest, train a single experiment config, and evaluate its best checkpoint.
- `scripts/build_results_index.py` — Scan all `results.h5` files under a runs directory into a markdown/JSON index (JAX-free).

## Paper Reproduction (`scripts/paper/`)
- `scripts/paper/reproduce_all.sh` — End-to-end portable reproduction driver (`STAGES=data,lrsweep,core,appendix,rho,evals,figures,audit`).
- **Dataset Generation:**
  - `gen_exact_dataset.py` — Generate all 39 main `1000 × 1000 × 200` shards (`data/v2/study50_pilots_hrmix/`).
  - `gen_e7_rho_data.py` — Generate all 156 partial-decorrelation ($\rho$) shards (`data/v2/study50_pilots_hrmix_rho*/`).
- **Hyperparameter Selection, Post-Hoc Evals & Audits:**
  - `select_hrmix_lrs.py` — Select validation-best learning rates across the 6-LR sweep (`configs/sweeps/best_lrs.json`).
  - `eval_many.py` — Multi-GPU wrapper for `csc-eval` (shuffled-pilot null & variable-$K$ evaluations).
  - `eval_e7_e8.py` — Multi-GPU zero-shot evaluations for partial decorrelation ($\rho$) and shot-noise photon budgets.
  - `audit_accuracy.py` — Verify internal HDF5 consistency and independent checkpoint re-evaluation.
  - `turbulence_diagnostics.py` — Physical resolution ($r_0/\Delta x$, $r_c/\Delta x$, $D_\phi(\Delta x)$), scintillation, and convergence diagnostics.
- **Figures, Tables & Schematics:**
  - `plot_hero.py` / `plot_hero_hrmix.py` — Main hero accuracy curves, 10-backbone accuracy, and cross-entropy plots.
  - `table_hrmix.py`, `table_null.py`, `table_warmstart.py` — Core, shuffled-pilot null, and warm-start LaTeX tables.
  - `plot_confusion.py`, `plot_warmstart.py`, `plot_capacity.py`, `plot_k_scaling.py`, `plot_extrap.py`, `plot_token_concat.py`, `plot_e7_rho.py`, `plot_e8_photons.py` — Appendix figures and LaTeX tables.
  - `plot_lg_beams.py`, `plot_pipeline_architecture.py`, `plot_conditioning_diagram.py`, `plot_token_concat_diagram.py` — Beam galleries and architecture schematics.
  - `build_shufflenet_colab.py` — Rebuilds `notebooks/03_shufflenet_inference_colab.ipynb`.
