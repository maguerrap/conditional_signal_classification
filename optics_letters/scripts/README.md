# Paper Figure Scripts (`optics_letters/scripts/`)

Scripts for generating every figure in *"Conditional Classification of Structured Light Propagating in Turbulent Media"* ([arxiv_main.pdf](../arxiv/arxiv_main.pdf)), named by figure number in the manuscript.

Run any script from the repository root (CPU is sufficient for all scripts):

```bash
JAX_PLATFORMS=cpu python optics_letters/scripts/fig02_09_10_hero_and_all_backbones.py
```

Or regenerate all figures, tables, diagnostics, and sync into `optics_letters/arxiv/figures/` in one command:

```bash
STAGES=figures scripts/paper/reproduce_all.sh
```

## Script Map

| Script | Paper Figure(s) & Table(s) | Primary Outputs (`optics_letters/figures/...`) |
|---|---|---|
| `_common.py` | *(shared helpers)* | Publication Matplotlib style, Okabe–Ito colorblind-safe palette, `BACKBONES`, `CN2`, `_read_run`, and `_latest_finished_run_per_seed` imported by the figure and table scripts. |
| `fig01_pipeline_architecture.py` | **Fig. 1** | `diagrams/pipeline_architecture.{png,pdf}` — End-to-end schematic of conditional optical beam classification with matched pilots. |
| `fig02_09_10_hero_and_all_backbones.py` | **Fig. 2, Fig. 9, Fig. 10** | `hero/hero_hrmix.{pdf,png}` (6 representative backbones + training-free template matcher), `supplement/supp_acc_all_hrmix.{pdf,png}` (all 10 backbones accuracy), `supplement/supp_xent_all_hrmix.{pdf,png}` (all 10 backbones cross-entropy in bits), and `hero/hero_hrmix_plot_data.json`. |
| `fig03_to_07_lg_beams.py` | **Figs. 3–7** | `all_lg_beams_initial.png` and `all_lg_beams_turbulent_cn2_{4.4e-10,4.4e-09,4.4e-08,8.0e-08}.png` (unbinned 15-symbol LG galleries at $z=0$ and $z=2.5\,\mathrm{m}$). |
| `fig08_conditioning_diagram.py` | **Fig. 8** | `diagrams/conditioning.{pdf,png}` — Schematics of channel concatenation vs. DeepSets + FiLM / AdaLN-Zero global conditioning. |
| `fig11_confusion.py` | **Fig. 11** | `confusion/confusion_shufflenet.{pdf,png}` & `confusion_shufflenet_data.json` — $15\times 15$ row-normalized confusion matrices for ShuffleNet-V2 at $C_n^2 = 8.0 \times 10^{-8}\,\mathrm{m}^{-2/3}$. |
| `fig12_warmstart.py` | **Fig. 12** | `warmstart/warmstart.{pdf,png}` & `warmstart_data.json` — Warm-started frozen-backbone, full fine-tuning, 20k plain control, and from-scratch comparison. |
| `fig13_capacity.py` | **Fig. 13, Table 4** | `capacity/capacity.{pdf,png}`, `capacity_data.json`, and `tables/table_capacity.tex` — $2\times$-width ($4\times$-parameter) capacity control. |
| `fig14_k_scaling.py` | **Fig. 14** | `k_scaling/k_scaling.{pdf,png}`, `k_scaling_data.json`, and `tables/table_k_{fixed,variable,identity}.tex` — Fixed-$K$, variable-$K$, and single-pilot mode-identity scaling. |
| `fig15_extrap.py` | **Fig. 15** | `extrap/extrap.{pdf,png}`, `extrap_data.json`, and `tables/table_extrap.tex` — Out-of-distribution extrapolation to held-out $C_n^2 \in \{7.0, 7.5, 8.0\}\times 10^{-8}\,\mathrm{m}^{-2/3}$. |
| `fig16_token_concat_diagram.py` | **Fig. 16** | `diagrams/token_concat_diagram.{pdf,png}` — Early vs. mid-depth token-concatenation schematic. |
| `fig17_token_concat.py` | **Fig. 17, Table 6** | `token_concat/token_concat.{pdf,png}`, `token_concat_data.json`, and `tables/table_token_concat.tex` — Token concatenation across ViT-Tiny, Funnel-ViT, Swin-Tiny, and VMamba. |
| `fig18_rho.py` | **Fig. 18, Table 7** | `rho/rho_coherence.{pdf,png}`, `rho_data.json`, and `tables/table_rho.tex` — Zero-shot and retrained accuracy vs. pilot–signal channel correlation $\rho \in [0, 1]$. |
| `fig19_photons.py` | **Fig. 19, Table 8** | `photons/photon_budget.{pdf,png}`, `photon_data.json`, and `tables/table_photons.tex` — Pure Poisson shot-noise performance under equal-per-frame and equal-total photon budgets. |
