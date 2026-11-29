# Adaptive-Optics Pilot Conditioning Study: Verified Experimental Results

> [!IMPORTANT]
> **Two Datasets Are Documented in This File:**
> - **Current Manuscript / Paper Results (Sections 10, 11, 13–18):** Evaluated on the **two-grid dealiased dataset** `data/v2/study50_pilots_hrmix/manifest.json` (and partial-coherence variants `data/v2/study50_pilots_hrmix_rho*/manifest.json`), which uses a $500 \times 500$ grid ($\Delta x = 0.10\text{ mm}$, `sensor_pool = 10`) for $C_n^2 < 2.5 \times 10^{-8}\text{ m}^{-2/3}$ and a refined $1000 \times 1000$ grid ($\Delta x = 0.05\text{ mm}$, `sensor_pool = 20`) for $C_n^2 \ge 2.5 \times 10^{-8}\text{ m}^{-2/3}$, preserving identical $50 \times 50$ ($1\text{ mm}$) detector pixels. All figures and tables in `optics_letters/arxiv/arxiv_main.tex` come from this dealiased dataset.
> - **Legacy Results (Sections 1–6, 8, 9, and 12):** Evaluated on the superseded **uniform $500 \times 500$ aliased dataset** `data/v2/study50_pilots/manifest.json` ($\Delta x = 0.10\text{ mm}$ across all 13 $C_n^2$ levels), where transverse-grid aliasing causes an artificial speckle-averaging rebound at $C_n^2 \ge 2.5 \times 10^{-8}$ (unconditioned `plain` strong-turbulence accuracy $\approx 68\text{--}74\%$ vs. $32\text{--}39\%$ on `study50_pilots_hrmix`). These sections are grouped under [Legacy (Aliased Data)](#legacy-aliased-data--uniform-500x500-study50_pilots) at the bottom of this document for historical traceability (Section 8 documents the legacy 6-LR sweep used to choose `configs/sweeps/best_lrs.json`).
> - **Codebase Reference (Section 7):** Dataset-independent catalog of all 11 registered backbones and conditioning mechanisms.

**Physical Channel Model ([`csc/generate/config.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/csc/generate/config.py), [`csc/generate/medium.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/csc/generate/medium.py)):** 2.5 m laboratory water-tank / underwater optical turbulence link ($n_0 = 1.33$, $L = 2.5\text{ m}$ across $n_z = 100$ phase screens at $dz = 0.025\text{ m}$, $\lambda = 632.8\text{ nm}$, beam waist $w_0 = 3\text{ mm}$, outer scale $L_0 = 2\text{ cm}$, inner scale $l_0 = 1\text{ mm}$, transmit modal jitter $\sigma_{\text{amp}} = 0.15$, $\sigma_\phi = 0.3\text{ rad}$, intensity-only detection $I = |\psi|^2$; 13 $C_n^2 \in [4.4 \times 10^{-10}, 8.0 \times 10^{-8}]\text{ m}^{-2/3}$ defined in [`csc/cn2.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/csc/cn2.py); 15 non-zero 4-mode Laguerre-Gaussian OAM superposition classes $(p, \ell) \in \{(0, 1), (1, 4), (0, -6), (1, 9)\}$; $K_{\max} = 4$ orthogonal single-mode basis pilots per realization).  
**Evaluation Split (shared across both datasets):** Held-out **Test Split** (`test/all_cn2` = **9,750 samples** across all 13 $C_n^2$ levels [$13 \times 50\text{ realizations} \times 15\text{ classes}$]; `Strong Turbulence` = **3,000 samples** across the top 4 levels $C_n^2 \in \{6.0, 7.0, 7.5, 8.0\} \times 10^{-8}\text{ m}^{-2/3}$; `train/all_cn2` = **39,000 samples**; `val/all_cn2` = **9,750 samples**).  
**Statistical Convention:** Current Paper sections (**§§10, 11, 13–18**) and Legacy **§12** report unbiased sample standard deviation (`ddof=1`) across $N$ seeds; Legacy **§§1–6, 8–9** report population standard deviation (`ddof=0`; multiply by $\sqrt{N/(N-1)}$ for `ddof=1`, i.e. $\times 1.1180$ for $N=5$, $\times 1.2247$ for $N=3$).

### Section-by-Section Dataset Index

| Section | Title | Dataset | `ddof` | Status in `arxiv_main.tex` |
| :---: | :--- | :--- | :---: | :--- |
| **§10** | Turbulence Simulation Diagnostics & Resolution Verification (E6) | **Dealiased** (`study50_pilots_hrmix`) | — | Active (simulation diagnostics cited in text) |
| **§11** | Shuffled-Pilot Null Test (E5, 10k, $N=5$) | **Dealiased** (`study50_pilots_hrmix`) | `1` | Active (Table 5 `tab:null`) |
| **§13** | Pilot-Count Scaling $K \in \{0..4\}$ & Single-Pilot Identity (E2, 10k, $N=5$) | **Dealiased** (`study50_pilots_hrmix`) | `1` | Active (Fig. 14 `fig:k_scaling` & text) |
| **§14** | OOD Extrapolation to Unseen Strong Turbulence (E3, 10k, $N=5$) | **Dealiased** (`study50_pilots_hrmix`) | `1` | Active (Fig. 15 `fig:extrap` & text) |
| **§15** | Compute-Matched 20k Plain Control vs. Warm-Start (E4, $N=5$) | **Dealiased** (`study50_pilots_hrmix`) | `1` | Active (Fig. 12 `fig:warmstart`, Table 3 `tab:warmstart`) |
| **§16** | Two-Grid Strong-Turbulence Benchmark (E10, 10k, $N=5$) | **Dealiased** (`study50_pilots_hrmix`) | `1` | Active (Figs. 2, 9–10; Table 2 `tab:hrmix`) |
| **§17** | Partial Channel Decorrelation $\rho \in [0, 1]$ (E7, 10k, $N=5$) | **Dealiased** (`study50_pilots_hrmix_rho*`) | `1` | Active (Fig. 18 `fig:rho`, Table 7 `tab:rho`) |
| **§18** | Photon Budget & Detector Noise (E8, 10k, $N=5$) | **Dealiased** (`study50_pilots_hrmix`, `e8_clean`) | `1` | Active (Fig. 19 `fig:photons`, Table 8 `tab:photons`) |
| **§7** | Complete Codebase Catalog (11 Backbones & Conditioning Options) | *Dataset-independent* | — | Codebase reference (cf. Table 1 `tab:arch_space`) |
| **§1** | Executive Summary & Answers to Core Questions | Legacy aliased (`study50_pilots`, $500^2$) | `0` | Superseded by §§10–18 |
| **§2** | 2,000-Step Multi-Seed Baseline Sweep | Legacy aliased (`study50_pilots`, $500^2$) | `0` | Superseded |
| **§3** | Pre-Trained `plain` Warm-Start Experiment (2k & 10k) | Legacy aliased (`study50_pilots`, $500^2$) | `0` | Superseded by §15 |
| **§4** | Pilot-Count Scaling (2k Sweep) | Legacy aliased (`study50_pilots`, $500^2$) | `0` | Superseded by §13 |
| **§5** | Learning-Rate Ablation (2k Sweep) | Legacy aliased (`study50_pilots`, $500^2$) | `0` | Superseded |
| **§6** | OOD Strong-Turbulence Extrapolation (2k, $N=3$) | Legacy aliased (`study50_pilots`, $500^2$) | `0` | Superseded by §14 |
| **§8** | 10,000-Step Convergence & 6-LR Sweep (`1e-4`–`1e-2`) | Legacy aliased (`study50_pilots`, $500^2$) | `0` | Legacy LR source (`best_lrs.json`) |
| **§9** | Classical Baselines, Physical Scope Audit & Methodological Notes | Legacy aliased (`study50_pilots`, $500^2$) | `0` | Superseded (hrmix template matcher reported in text) |
| **§12** | Conditioning Mechanisms & Stage-Selective Modulation (E1, `lr=1e-3`) | Legacy aliased (`study50_pilots`, $500^2$) | `1` | Not in `arxiv_main.tex` |

---

## Current Paper Results (Two-Grid Dealiased Dataset: `study50_pilots_hrmix` & `study50_pilots_hrmix_rho*`)

All sections in this part (Sections 10, 11, and 13–18) report results on the dealiased two-grid dataset (`data/v2/study50_pilots_hrmix/manifest.json` and `data/v2/study50_pilots_hrmix_rho*/manifest.json`) matching `optics_letters/arxiv/arxiv_main.tex`. Each section is auto-updated in place by its corresponding script under `scripts/paper/`.

---

## 10. Turbulence Simulation Diagnostics & Resolution Verification (Experiment E6)

All numbers in this section are computed programmatically from the physical split-step simulator ([`csc/generate/`](file:///home/lzepedanunez_google_com/conditional_signal_classification/csc/generate/)), the anti-aliased held-out test shards (`data/v2/study50_pilots_hrmix/manifest.json`), and the 10,000-step `plain` evaluations (`runs/pilot_study/all_per_image_zscore_10k_hrmix/*/plain/**/results.h5`) by [`scripts/paper/turbulence_diagnostics.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/turbulence_diagnostics.py) (LaTeX table snippet exported to [`optics_letters/figures/tables/turbulence_diagnostics.tex`](file:///home/lzepedanunez_google_com/conditional_signal_classification/optics_letters/figures/tables/turbulence_diagnostics.tex)).

### 10.1 Nominal Kolmogorov Regime, Actual Path-Integrated Phase Coherence ($1.72\times$ Nearest-Plane Lookup), Scintillation, and `plain` Accuracy Across All 13 $C_n^2$ Levels

With propagation path $L = n_z \Delta z = 100 \times 0.025\text{ m} = 2.5\text{ m}$, refractive index $n_0 = 1.33$, wavelength $\lambda = 632.8\text{ nm}$ ($k_0 = 2\pi / \lambda = 9.929\times 10^6\text{ rad/m}$, nominal Kolmogorov $\sigma_R^2 = 1.23\,C_n^2 k_0^{7/6} n_0^{-5/6} L^{11/6}$, $r_0 = (0.423\,k_0^2 C_n^2 L)^{-3/5}$), transverse grid spacing $\Delta x = 0.10\text{ mm}$ ($500\times 500$, `sensor_pool = 10`) for $C_n^2 < 2.5\times 10^{-8}$ and $\Delta x = 0.05\text{ mm}$ ($1000\times 1000$, `sensor_pool = 20`) for $C_n^2 \ge 2.5\times 10^{-8}$ (fixed $\Delta x_{\text{bin}} = 1.0\text{ mm}$, $50\times 50$ detector pixels), inner scale $l_0 = 1.0\text{ mm}$, and outer scale $L_0 = 2.0\text{ cm}$. Accounting for the solver's IEEE-754 float32 midpoint nearest-plane lookup (`64/100` unique slices: `28` once, `36` twice, `36` skipped $\Rightarrow 1.72\times$ path phase variance factor):

| Shard | $C_n^2\;(\text{m}^{-2/3})$ | Grid $N$ | Nom. $\sigma_R^2$ | Nom. $r_0\;(\text{mm})$ | $r_0 / \Delta x$ | Emp. $r_c / \Delta x$ | $\text{rms}(\Delta\phi_{\text{path}})\;(\text{rad})$ | Unbinned $\sigma_I^2(\text{LG}_{0,1})$ | $1\text{ mm}$ Binned $\sigma_I^2(\text{LG}_{0,1})$ | Within-Class Cosine Sim. | LOO Centroid Acc. (\%) | 10-Backbone Mean `plain` Acc. (\%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `00` | $4.4\times 10^{-10}$ | `$500^2$` | $0.33$ | $1.596$ | $15.96$ | — | $0.174$ | $0.195$ | $0.119$ | $0.9282$ | $98.27\%$ | **$99.39\%$** |
| `01` | $8.0\times 10^{-10}$ | `$500^2$` | $0.61$ | $1.115$ | $11.15$ | $16.53$ | $0.233$ | $0.349$ | $0.211$ | $0.8944$ | $98.53\%$ | **$98.96\%$** |
| `02` | $1.4\times 10^{-9}$ | `$500^2$` | $1.06$ | $0.797$ | $7.97$ | $9.72$ | $0.324$ | $0.513$ | $0.324$ | $0.8493$ | $96.13\%$ | **$97.80\%$** |
| `03` | $2.5\times 10^{-9}$ | `$500^2$` | $1.89$ | $0.563$ | $5.63$ | $6.79$ | $0.430$ | $0.685$ | $0.486$ | $0.7996$ | $93.07\%$ | **$94.60\%$** |
| `04` | $4.4\times 10^{-9}$ | `$500^2$` | $3.33$ | $0.401$ | $4.01$ | $5.12$ | $0.551$ | $0.868$ | $0.640$ | $0.7550$ | $83.20\%$ | **$87.29\%$** |
| `05` | $8.0\times 10^{-9}$ | `$500^2$` | $6.06$ | $0.280$ | $2.80$ | $3.61$ | $0.750$ | $0.899$ | $0.759$ | $0.7305$ | $68.40\%$ | **$81.17\%$** |
| `06` | $1.4\times 10^{-8}$ | `$500^2$` | $10.60$ | $0.200$ | $2.00$ | $2.64$ | $1.000$ | $0.942$ | $0.685$ | $0.7324$ | $51.33\%$ | **$73.28\%$** |
| `07` | $2.5\times 10^{-8}$ | `$1000^2$` | $18.93$ | $0.141$ | $2.83$ | $3.86$ | $0.684$ | $0.981$ | $0.615$ | $0.7463$ | $39.73\%$ | **$60.48\%$** |
| `08` | $4.4\times 10^{-8}$ | `$1000^2$` | $33.33$ | $0.101$ | $2.01$ | $2.92$ | $0.900$ | $0.955$ | $0.639$ | $0.7639$ | $27.33\%$ | **$44.27\%$** |
| `09` | $6.0\times 10^{-8}$ | `$1000^2$` | $45.44$ | $0.084$ | $1.67$ | $2.54$ | $1.021$ | $0.836$ | $0.543$ | $0.7750$ | $24.40\%$ | **$37.81\%$** |
| `10` | $7.0\times 10^{-8}$ | `$1000^2$` | $53.02$ | $0.076$ | $1.52$ | $2.30$ | $1.123$ | $0.828$ | $0.534$ | $0.7799$ | $21.87\%$ | **$36.41\%$** |
| `11` | $7.5\times 10^{-8}$ | `$1000^2$` | $56.80$ | $0.073$ | $1.46$ | $2.21$ | $1.171$ | $0.966$ | $0.544$ | $0.7827$ | $23.20\%$ | **$36.81\%$** |
| `12` | $8.0\times 10^{-8}$ | `$1000^2$` | $60.59$ | $0.070$ | $1.41$ | $2.18$ | $1.187$ | $0.874$ | $0.522$ | $0.7838$ | $21.20\%$ | **$34.54\%$** |

### 10.2 Resolution Sensitivity Control ($\Delta x = 0.10\text{ mm}$ vs. $\Delta x = 0.05\text{ mm}$ and $n_z = 200$)

To confirm why refining the transverse grid from $N=500$ ($\Delta x=0.10\text{ mm}$) to $N=1000$ ($\Delta x=0.05\text{ mm}$) at $C_n^2 \ge 2.5\times 10^{-8}$ eliminates the legacy $500^2$ aliasing rebound while keeping the physical $1\text{ mm}\times 1\text{ mm}$ sensor bin identical (`sensor_pool = 10` vs. `20`), we propagated $\text{LG}_{0,1}$ fields under three grid resolutions:

| Grid Configuration | $C_n^2 = 4.4\times 10^{-10}$ ($\sigma_{I,\text{bin}}^2$ / CosSim) | $C_n^2 = 1.4\times 10^{-8}$ ($\sigma_{I,\text{bin}}^2$ / CosSim) | $C_n^2 = 2.5\times 10^{-8}$ ($\sigma_{I,\text{bin}}^2$ / CosSim) | $C_n^2 = 4.4\times 10^{-8}$ ($\sigma_{I,\text{bin}}^2$ / CosSim) | $C_n^2 = 8.0\times 10^{-8}$ ($\sigma_{I,\text{bin}}^2$ / CosSim) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Default ($N=500, \Delta x=0.10\text{ mm}, n_z=100$)** | $0.087$ / $0.9656$ ($r_0/\Delta x=15.96$) | $0.533$ / $0.8126$ ($r_0/\Delta x=2.00$) | $0.450$ / $0.8202$ ($r_0/\Delta x=1.41$) | $0.249$ / $0.8974$ ($r_0/\Delta x=1.01$) | $0.195$ / $0.9021$ ($r_0/\Delta x=0.70$) |
| **2x Axial ($N=500, \Delta x=0.10\text{ mm}, n_z=200$)** | $0.081$ / $0.9642$ ($r_0/\Delta x=15.96$) | $0.466$ / $0.7951$ ($r_0/\Delta x=2.00$) | $0.495$ / $0.7868$ ($r_0/\Delta x=1.41$) | $0.255$ / $0.8678$ ($r_0/\Delta x=1.01$) | $0.191$ / $0.8944$ ($r_0/\Delta x=0.70$) |
| **2x Transverse ($N=1000, \Delta x=0.05\text{ mm}, n_z=100$)** | $0.087$ / $0.9571$ ($r_0/\Delta x=31.92$) | $0.422$ / $0.8339$ ($r_0/\Delta x=4.00$) | $0.486$ / $0.7855$ ($r_0/\Delta x=2.83$) | $0.382$ / $0.8105$ ($r_0/\Delta x=2.01$) | $0.343$ / $0.8203$ ($r_0/\Delta x=1.41$) |

### 10.3 Diagnosis & Verification Summary

- **Dealiased `study50_pilots_hrmix` resolution:** Refining from $500^2$ ($\Delta x=0.10\text{ mm}$) to $1000^2$ ($\Delta x=0.05\text{ mm}$) at $C_n^2 \ge 2.5\times 10^{-8}$ keeps both the nominal Kolmogorov Fried parameter ($r_0 / \Delta x \ge 1.41$) and the empirically measured path-integrated phase coherence length ($r_c / \Delta x \ge 2.18$ at $8.0\times 10^{-8}$, $3.86$ at $2.5\times 10^{-8}$, and $2.64$ at $1.4\times 10^{-8}$) well-resolved across all 13 levels.
- **Monotonic unconditioned decay:** On `study50_pilots_hrmix`, 10-backbone mean `plain` accuracy decreases cleanly to **$34.54\%$** at $8.0\times 10^{-8}$ (LOO centroid accuracy **$21.20\%$**, within-class cosine similarity **$0.7838$**), eliminating the legacy $500^2$ sub-pixel speckle-averaging uptick.
- **Resolution control:** Doubling axial steps ($n_z=200$) at $\Delta x=0.10\text{ mm}$ leaves the $500^2$ binning rebound intact ($\sigma_{I,\text{bin}}^2: 0.495 \to 0.191$, CosSim: $0.7868 \to 0.8944$), whereas halving $\Delta x$ to $0.05\text{ mm}$ ($N=1000$) keeps binned scintillation higher ($0.343$ vs. $0.195$ at $8.0\times 10^{-8}$) and prevents the sharp cosine-similarity rebound ($0.8203$ vs. $0.9021$).
---

## 11. Shuffled-Pilot Null Test (Experiment E5, 10k, N=5, val-selected)

To verify that the gains of `same_real_global` (`FiLM` / `AdaLN-Zero`) and `same_real_spatial` (`channel_concat`) require pilots that traversed the *same* turbulence realization $\delta n(x, y, z)$ as the target symbol (rather than merely providing extra network activations or shard-level $C_n^2$ statistics), we evaluated all 100 validation-selected 10,000-step checkpoints ($10\text{ backbones} \times 2\text{ arms} \times 5\text{ seeds}$) under a batch-deranged pilot permutation (`csc-eval --shuffle-pilots`, ensuring $\text{realization\_id}(\pi(i)) \ne \text{realization\_id}(i)$ for every sample in every evaluation batch). Generated by [`scripts/paper/table_null.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/table_null.py) (`optics_letters/figures/tables/table_null.tex`).

| Backbone | `plain` Overall / Strong (\%) | `same_real_global` Matched Overall / Strong (\%) | `same_real_global` **Shuffled** Overall / Strong (\%) | `same_real_spatial` Matched Overall / Strong (\%) | `same_real_spatial` **Shuffled** Overall / Strong (\%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cnn` (CNN-3) | $68.84 \pm 0.54$ / $36.67 \pm 0.99$ | **$87.33 \pm 0.52$** / **$73.39 \pm 1.05$** | $64.16 \pm 0.46$ / $33.99 \pm 0.90$ | **$99.33 \pm 0.15$** / **$98.47 \pm 0.26$** | $33.82 \pm 2.74$ / $16.37 \pm 2.21$ |
| `resnet` (ResNet-18 (GN)) | $69.28 \pm 1.06$ / $38.55 \pm 1.16$ | **$89.20 \pm 0.53$** / **$76.31 \pm 1.24$** | $64.49 \pm 0.53$ / $34.27 \pm 0.58$ | **$99.64 \pm 0.03$** / **$99.22 \pm 0.12$** | $32.84 \pm 3.76$ / $14.79 \pm 3.42$ |
| `convnext` (ConvNeXt-F) | $67.98 \pm 0.60$ / $37.89 \pm 0.91$ | **$86.00 \pm 1.18$** / **$72.21 \pm 1.60$** | $62.95 \pm 0.56$ / $32.99 \pm 0.47$ | **$98.88 \pm 0.11$** / **$97.43 \pm 0.28$** | $43.80 \pm 1.73$ / $20.73 \pm 2.53$ |
| `shufflenet` (ShuffleNet-V2) | $69.36 \pm 0.77$ / $37.39 \pm 1.75$ | **$89.20 \pm 0.65$** / **$76.45 \pm 1.00$** | $64.13 \pm 0.49$ / $34.11 \pm 0.48$ | **$99.30 \pm 0.05$** / **$98.35 \pm 0.17$** | $35.29 \pm 5.11$ / $14.63 \pm 3.62$ |
| `fno` (FNO-2D) | $71.19 \pm 0.34$ / $39.01 \pm 0.89$ | **$86.31 \pm 0.26$** / **$68.17 \pm 0.86$** | $68.11 \pm 0.41$ / $33.27 \pm 0.60$ | **$99.34 \pm 0.05$** / **$98.41 \pm 0.12$** | $32.37 \pm 2.83$ / $12.79 \pm 2.70$ |
| `mixer` (MLP-Mixer) | $68.70 \pm 0.46$ / $37.04 \pm 0.34$ | **$87.76 \pm 0.65$** / **$73.36 \pm 1.37$** | $62.78 \pm 0.64$ / $31.19 \pm 0.54$ | **$98.21 \pm 0.35$** / **$96.51 \pm 0.64$** | $38.49 \pm 3.02$ / $13.65 \pm 2.84$ |
| `vit` (ViT-Tiny) | $65.95 \pm 0.54$ / $34.57 \pm 1.27$ | **$85.75 \pm 1.08$** / **$70.89 \pm 2.01$** | $63.04 \pm 0.54$ / $32.59 \pm 0.40$ | **$97.43 \pm 0.25$** / **$96.68 \pm 0.54$** | $31.63 \pm 0.59$ / $14.29 \pm 0.91$ |
| `swin` (Swin-Tiny) | $65.72 \pm 0.34$ / $33.03 \pm 0.82$ | **$87.52 \pm 0.35$** / **$73.69 \pm 0.46$** | $63.94 \pm 0.52$ / $32.93 \pm 0.31$ | **$95.69 \pm 0.32$** / **$93.96 \pm 0.27$** | $34.49 \pm 1.00$ / $15.30 \pm 1.51$ |
| `funnel_vit` (Funnel-ViT) | $66.61 \pm 0.54$ / $34.64 \pm 0.70$ | **$85.00 \pm 0.91$** / **$70.39 \pm 1.48$** | $62.53 \pm 0.69$ / $32.16 \pm 0.57$ | **$97.35 \pm 0.37$** / **$96.46 \pm 0.36$** | $30.45 \pm 1.15$ / $13.37 \pm 1.39$ |
| `vmamba` (VMamba) | $65.44 \pm 0.67$ / $35.15 \pm 1.01$ | **$85.05 \pm 0.67$** / **$70.25 \pm 1.21$** | $62.85 \pm 0.36$ / $33.42 \pm 0.35$ | **$96.48 \pm 0.34$** / **$94.91 \pm 0.20$** | $38.56 \pm 1.69$ / $17.55 \pm 2.48$ |
---

## 13. Pilot-Count Scaling $K \in \{0, 1, 2, 3, 4\}$ & Single-Pilot Identity (Experiment E2, 10k, N=5, val-selected)

> [!IMPORTANT]
> **Pilot selection convention for $K < 4$:** In Fixed-$K$ (E2a) and Variable-$K$ (E2b), `channel_concat` (`same_real_spatial`) takes the **first $K$ pilots in fixed basis order** ($\text{LG}_{0,1}$, then $\text{LG}_{1,4}$, then $\text{LG}_{0,-6}$, then $\text{LG}_{1,9}$), so $K=1$ `same_real_spatial` uses only the $\text{LG}_{0,1}$ pilot. Set-encoder arms (`same_real_global`) draw a uniform random subset of $K$ pilots. Experiment E2c (Section 13.3) isolates each individual basis pilot $p \in \{0, 1, 2, 3\}$ at $K=1$ for both arms.

### 13.1 Fixed-$K$ Dedicated Models (`CSC_PILOT_K_MAX=K, k_train=fixed`, 10k steps, $N=5$ seeds, val-selected LR)

| Backbone | Arm | $K=0$ (`plain`, Overall / Strong) | $K=1$ (Overall / Strong) | $K=2$ (Overall / Strong) | $K=3$ (Overall / Strong) | $K=4$ (Overall / Strong) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `cnn` (CNN-3) | `same_real_spatial` | $68.84 \pm 0.54$ / $36.67 \pm 0.99$ | $87.26 \pm 0.55$ / $74.55 \pm 1.49$ | $96.76 \pm 0.19$ / $92.67 \pm 0.53$ | $98.69 \pm 0.16$ / $96.91 \pm 0.46$ | $99.33 \pm 0.15$ / $98.47 \pm 0.26$ |
| `cnn` (CNN-3) | `same_real_global` | $68.84 \pm 0.54$ / $36.67 \pm 0.99$ | $76.33 \pm 0.39$ / $56.00 \pm 1.25$ | $82.36 \pm 0.30$ / $65.23 \pm 0.88$ | $85.38 \pm 0.57$ / $70.19 \pm 1.36$ | $87.33 \pm 0.52$ / $73.39 \pm 1.05$ |
| `resnet` (ResNet-18 (GN)) | `same_real_spatial` | $69.28 \pm 1.06$ / $38.55 \pm 1.16$ | $90.25 \pm 0.13$ / $80.05 \pm 0.59$ | $97.81 \pm 0.08$ / $94.82 \pm 0.12$ | $98.64 \pm 0.13$ / $96.85 \pm 0.30$ | $99.64 \pm 0.03$ / $99.22 \pm 0.12$ |
| `resnet` (ResNet-18 (GN)) | `same_real_global` | $69.28 \pm 1.06$ / $38.55 \pm 1.16$ | $75.85 \pm 1.53$ / $55.32 \pm 2.08$ | $84.08 \pm 0.58$ / $66.80 \pm 1.27$ | $87.35 \pm 0.61$ / $73.19 \pm 1.16$ | $89.20 \pm 0.53$ / $76.31 \pm 1.24$ |
| `convnext` (ConvNeXt-F) | `same_real_spatial` | $67.98 \pm 0.60$ / $37.89 \pm 0.91$ | $82.53 \pm 0.67$ / $65.65 \pm 1.28$ | $93.78 \pm 0.23$ / $86.04 \pm 0.78$ | $97.30 \pm 0.34$ / $94.27 \pm 0.78$ | $98.88 \pm 0.11$ / $97.43 \pm 0.28$ |
| `convnext` (ConvNeXt-F) | `same_real_global` | $67.98 \pm 0.60$ / $37.89 \pm 0.91$ | $76.44 \pm 0.51$ / $55.34 \pm 1.03$ | $82.26 \pm 0.43$ / $64.41 \pm 0.83$ | $84.20 \pm 0.46$ / $69.01 \pm 0.63$ | $86.00 \pm 1.18$ / $72.21 \pm 1.60$ |
| `shufflenet` (ShuffleNet-V2) | `same_real_spatial` | $69.36 \pm 0.77$ / $37.39 \pm 1.75$ | $87.79 \pm 1.19$ / $75.83 \pm 1.71$ | $96.54 \pm 0.39$ / $92.26 \pm 0.93$ | $98.25 \pm 0.17$ / $95.89 \pm 0.47$ | $99.30 \pm 0.05$ / $98.35 \pm 0.17$ |
| `shufflenet` (ShuffleNet-V2) | `same_real_global` | $69.36 \pm 0.77$ / $37.39 \pm 1.75$ | $78.33 \pm 0.68$ / $57.81 \pm 1.51$ | $84.43 \pm 0.60$ / $66.87 \pm 0.78$ | $87.03 \pm 0.51$ / $72.49 \pm 0.84$ | $89.20 \pm 0.65$ / $76.45 \pm 1.00$ |
| `fno` (FNO-2D) | `same_real_spatial` | $71.19 \pm 0.34$ / $39.01 \pm 0.89$ | $85.78 \pm 0.19$ / $67.97 \pm 0.72$ | $95.95 \pm 0.26$ / $89.99 \pm 0.74$ | $98.84 \pm 0.14$ / $97.14 \pm 0.35$ | $99.34 \pm 0.05$ / $98.41 \pm 0.12$ |
| `fno` (FNO-2D) | `same_real_global` | $71.19 \pm 0.34$ / $39.01 \pm 0.89$ | $76.18 \pm 0.15$ / $49.65 \pm 0.92$ | $81.48 \pm 0.27$ / $59.85 \pm 0.42$ | $84.46 \pm 0.54$ / $65.35 \pm 0.54$ | $86.31 \pm 0.26$ / $68.17 \pm 0.86$ |
| `mixer` (MLP-Mixer) | `same_real_spatial` | $68.70 \pm 0.46$ / $37.04 \pm 0.34$ | $83.14 \pm 0.32$ / $66.29 \pm 0.46$ | $94.19 \pm 0.10$ / $87.25 \pm 0.38$ | $97.86 \pm 0.07$ / $95.30 \pm 0.19$ | $98.21 \pm 0.35$ / $96.51 \pm 0.64$ |
| `mixer` (MLP-Mixer) | `same_real_global` | $68.70 \pm 0.46$ / $37.04 \pm 0.34$ | $77.62 \pm 0.47$ / $56.57 \pm 0.56$ | $83.14 \pm 0.75$ / $64.49 \pm 1.03$ | $86.14 \pm 0.39$ / $71.07 \pm 1.07$ | $87.76 \pm 0.65$ / $73.36 \pm 1.37$ |
| `vit` (ViT-Tiny) | `same_real_spatial` | $65.95 \pm 0.54$ / $34.57 \pm 1.27$ | $77.67 \pm 0.45$ / $58.91 \pm 0.94$ | $91.47 \pm 0.76$ / $84.15 \pm 0.92$ | $94.32 \pm 0.41$ / $90.60 \pm 0.28$ | $97.43 \pm 0.25$ / $96.68 \pm 0.54$ |
| `vit` (ViT-Tiny) | `same_real_global` | $65.95 \pm 0.54$ / $34.57 \pm 1.27$ | $75.43 \pm 0.65$ / $53.75 \pm 0.62$ | $81.35 \pm 0.83$ / $62.32 \pm 1.13$ | $84.28 \pm 0.59$ / $68.60 \pm 0.68$ | $85.75 \pm 1.08$ / $70.89 \pm 2.01$ |
| `swin` (Swin-Tiny) | `same_real_spatial` | $65.72 \pm 0.34$ / $33.03 \pm 0.82$ | $78.85 \pm 0.44$ / $60.45 \pm 1.92$ | $91.18 \pm 1.00$ / $83.11 \pm 1.32$ | $94.10 \pm 0.88$ / $89.22 \pm 1.04$ | $95.69 \pm 0.32$ / $93.96 \pm 0.27$ |
| `swin` (Swin-Tiny) | `same_real_global` | $65.72 \pm 0.34$ / $33.03 \pm 0.82$ | $76.88 \pm 0.21$ / $55.03 \pm 1.00$ | $83.11 \pm 0.30$ / $64.58 \pm 0.88$ | $85.73 \pm 0.32$ / $70.30 \pm 0.63$ | $87.52 \pm 0.35$ / $73.69 \pm 0.46$ |
| `funnel_vit` (Funnel-ViT) | `same_real_spatial` | $66.61 \pm 0.54$ / $34.64 \pm 0.70$ | $77.79 \pm 0.73$ / $58.88 \pm 1.17$ | $91.68 \pm 0.33$ / $84.52 \pm 0.58$ | $94.64 \pm 0.32$ / $90.56 \pm 0.45$ | $97.35 \pm 0.37$ / $96.46 \pm 0.36$ |
| `funnel_vit` (Funnel-ViT) | `same_real_global` | $66.61 \pm 0.54$ / $34.64 \pm 0.70$ | $74.11 \pm 0.68$ / $51.77 \pm 0.97$ | $80.44 \pm 0.58$ / $61.63 \pm 1.26$ | $83.47 \pm 0.65$ / $67.81 \pm 1.45$ | $85.00 \pm 0.91$ / $70.39 \pm 1.48$ |
| `vmamba` (VMamba) | `same_real_spatial` | $65.44 \pm 0.67$ / $35.15 \pm 1.01$ | $78.71 \pm 0.45$ / $61.25 \pm 0.81$ | $91.03 \pm 0.43$ / $82.39 \pm 0.75$ | $94.79 \pm 0.23$ / $89.99 \pm 0.40$ | $96.48 \pm 0.34$ / $94.91 \pm 0.20$ |
| `vmamba` (VMamba) | `same_real_global` | $65.44 \pm 0.67$ / $35.15 \pm 1.01$ | $74.97 \pm 0.57$ / $54.21 \pm 1.02$ | $80.62 \pm 0.81$ / $62.27 \pm 0.65$ | $83.02 \pm 0.39$ / $66.87 \pm 0.31$ | $85.05 \pm 0.67$ / $70.25 \pm 1.21$ |

### 13.2 Variable-$K$ Models Evaluated at $K \in \{0, 1, 2, 3, 4\}$ (`k_train=uniform`, 10k steps, $N=5$ seeds, val-selected LR)

| Backbone | Arm | $K=0$ (All-Masked, Overall / Strong) | $K=1$ (Overall / Strong) | $K=2$ (Overall / Strong) | $K=3$ (Overall / Strong) | $K=4$ (Overall / Strong) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `cnn` (CNN-3) | `same_real_spatial` | $8.00 \pm 1.73$ / $6.67 \pm 0.00$ | $83.32 \pm 0.47$ / $66.78 \pm 1.00$ | $94.86 \pm 0.43$ / $88.76 \pm 0.91$ | $97.50 \pm 0.24$ / $94.57 \pm 0.50$ | $98.12 \pm 0.16$ / $95.61 \pm 0.57$ |
| `cnn` (CNN-3) | `same_real_global` | $10.63 \pm 3.17$ / $10.43 \pm 3.40$ | $76.34 \pm 0.91$ / $55.94 \pm 0.93$ | $81.78 \pm 1.08$ / $64.13 \pm 1.33$ | $83.98 \pm 1.09$ / $68.70 \pm 1.51$ | $85.07 \pm 1.43$ / $70.93 \pm 1.75$ |
| `resnet` (ResNet-18 (GN)) | `same_real_spatial` | $6.88 \pm 0.48$ / $6.68 \pm 0.03$ | $86.08 \pm 0.55$ / $71.07 \pm 1.10$ | $96.40 \pm 0.17$ / $91.47 \pm 0.56$ | $98.35 \pm 0.19$ / $96.02 \pm 0.53$ | $98.81 \pm 0.16$ / $97.03 \pm 0.46$ |
| `resnet` (ResNet-18 (GN)) | `same_real_global` | $18.38 \pm 3.06$ / $11.89 \pm 2.89$ | $78.55 \pm 0.39$ / $58.17 \pm 0.46$ | $83.86 \pm 0.47$ / $66.19 \pm 0.90$ | $86.02 \pm 0.77$ / $71.50 \pm 1.64$ | $87.32 \pm 0.72$ / $73.93 \pm 1.42$ |
| `convnext` (ConvNeXt-F) | `same_real_spatial` | $8.89 \pm 1.96$ / $6.87 \pm 0.25$ | $77.51 \pm 1.29$ / $59.26 \pm 1.30$ | $92.57 \pm 0.64$ / $83.99 \pm 0.79$ | $95.08 \pm 0.64$ / $88.89 \pm 1.53$ | $96.22 \pm 0.85$ / $90.99 \pm 1.96$ |
| `convnext` (ConvNeXt-F) | `same_real_global` | $24.53 \pm 8.40$ / $31.47 \pm 9.07$ | $76.82 \pm 0.47$ / $56.01 \pm 1.00$ | $81.64 \pm 0.31$ / $62.99 \pm 0.61$ | $83.14 \pm 0.43$ / $67.44 \pm 0.81$ | $83.98 \pm 0.42$ / $69.05 \pm 0.82$ |
| `shufflenet` (ShuffleNet-V2) | `same_real_spatial` | $7.12 \pm 3.75$ / $5.86 \pm 1.88$ | $82.05 \pm 1.08$ / $64.24 \pm 2.09$ | $94.20 \pm 0.65$ / $87.03 \pm 1.03$ | $97.05 \pm 0.24$ / $93.36 \pm 0.45$ | $97.56 \pm 0.13$ / $94.49 \pm 0.14$ |
| `shufflenet` (ShuffleNet-V2) | `same_real_global` | $38.41 \pm 6.55$ / $20.33 \pm 1.74$ | $79.19 \pm 0.43$ / $58.51 \pm 1.52$ | $84.03 \pm 0.70$ / $66.09 \pm 1.17$ | $85.92 \pm 0.71$ / $70.81 \pm 1.57$ | $86.95 \pm 0.88$ / $73.07 \pm 1.63$ |
| `fno` (FNO-2D) | `same_real_spatial` | $16.47 \pm 0.81$ / $12.53 \pm 1.87$ | $85.19 \pm 0.51$ / $67.06 \pm 1.35$ | $95.48 \pm 0.16$ / $88.57 \pm 0.28$ | $97.25 \pm 0.24$ / $93.03 \pm 0.59$ | $97.72 \pm 0.31$ / $94.11 \pm 0.66$ |
| `fno` (FNO-2D) | `same_real_global` | $12.11 \pm 4.49$ / $9.92 \pm 2.83$ | $77.85 \pm 0.21$ / $52.97 \pm 0.72$ | $80.95 \pm 0.15$ / $58.40 \pm 0.70$ | $82.25 \pm 0.27$ / $61.65 \pm 0.73$ | $83.05 \pm 0.27$ / $63.29 \pm 0.62$ |
| `mixer` (MLP-Mixer) | `same_real_spatial` | $14.03 \pm 5.42$ / $11.81 \pm 2.06$ | $77.69 \pm 0.99$ / $57.33 \pm 1.46$ | $91.98 \pm 0.33$ / $82.88 \pm 0.64$ | $96.24 \pm 0.43$ / $92.06 \pm 1.15$ | $97.57 \pm 0.25$ / $94.67 \pm 0.66$ |
| `mixer` (MLP-Mixer) | `same_real_global` | $45.72 \pm 4.65$ / $19.82 \pm 1.21$ | $78.44 \pm 0.43$ / $57.13 \pm 0.95$ | $83.07 \pm 0.52$ / $64.87 \pm 0.97$ | $85.14 \pm 0.60$ / $69.47 \pm 1.13$ | $86.16 \pm 0.63$ / $71.67 \pm 1.04$ |
| `vit` (ViT-Tiny) | `same_real_spatial` | $9.25 \pm 2.07$ / $6.91 \pm 0.30$ | $69.34 \pm 2.65$ / $52.58 \pm 1.20$ | $89.11 \pm 1.23$ / $81.60 \pm 1.49$ | $92.97 \pm 1.45$ / $88.78 \pm 1.31$ | $95.93 \pm 0.86$ / $93.97 \pm 1.11$ |
| `vit` (ViT-Tiny) | `same_real_global` | $28.87 \pm 2.51$ / $25.47 \pm 2.77$ | $76.39 \pm 0.27$ / $55.75 \pm 1.30$ | $81.43 \pm 0.36$ / $61.97 \pm 0.99$ | $83.53 \pm 0.37$ / $67.83 \pm 0.67$ | $84.50 \pm 0.28$ / $69.12 \pm 0.99$ |
| `swin` (Swin-Tiny) | `same_real_spatial` | $6.69 \pm 0.99$ / $5.94 \pm 1.64$ | $69.09 \pm 0.91$ / $49.59 \pm 0.60$ | $88.31 \pm 0.73$ / $79.23 \pm 1.29$ | $92.62 \pm 0.47$ / $86.42 \pm 0.78$ | $94.14 \pm 0.22$ / $89.17 \pm 0.40$ |
| `swin` (Swin-Tiny) | `same_real_global` | $21.67 \pm 2.00$ / $32.62 \pm 2.95$ | $77.41 \pm 0.40$ / $55.90 \pm 0.47$ | $82.34 \pm 0.46$ / $63.65 \pm 1.12$ | $84.27 \pm 0.64$ / $68.52 \pm 1.12$ | $85.29 \pm 0.60$ / $70.20 \pm 1.33$ |
| `funnel_vit` (Funnel-ViT) | `same_real_spatial` | $9.90 \pm 3.12$ / $7.23 \pm 1.16$ | $70.44 \pm 1.68$ / $52.93 \pm 0.78$ | $89.14 \pm 0.86$ / $81.19 \pm 0.73$ | $92.96 \pm 0.61$ / $88.37 \pm 0.32$ | $95.85 \pm 0.50$ / $93.83 \pm 0.40$ |
| `funnel_vit` (Funnel-ViT) | `same_real_global` | $25.54 \pm 4.09$ / $26.99 \pm 5.08$ | $74.24 \pm 0.39$ / $53.99 \pm 0.80$ | $79.79 \pm 0.89$ / $60.54 \pm 1.76$ | $82.37 \pm 0.97$ / $65.53 \pm 1.82$ | $83.61 \pm 1.09$ / $68.15 \pm 2.15$ |
| `vmamba` (VMamba) | `same_real_spatial` | $6.97 \pm 2.56$ / $6.36 \pm 1.14$ | $67.49 \pm 0.60$ / $48.92 \pm 0.95$ | $87.74 \pm 1.04$ / $78.73 \pm 1.08$ | $91.09 \pm 1.07$ / $84.33 \pm 0.89$ | $92.38 \pm 0.70$ / $85.87 \pm 0.79$ |
| `vmamba` (VMamba) | `same_real_global` | $40.35 \pm 6.07$ / $19.02 \pm 1.78$ | $75.84 \pm 0.15$ / $55.48 \pm 0.89$ | $80.48 \pm 0.43$ / $62.29 \pm 0.75$ | $82.05 \pm 0.62$ / $65.91 \pm 1.35$ | $82.90 \pm 0.84$ / $67.43 \pm 1.73$ |

### 13.3 Single-Pilot Mode Identity ($K=1$ Fixed to Each Basis Mode $p \in \{0, 1, 2, 3\}$, 10k steps, $N=5$ seeds)

| Backbone | Arm | Pilot 0: $\text{LG}_{0,1}$ (Overall / Strong) | Pilot 1: $\text{LG}_{1,4}$ (Overall / Strong) | Pilot 2: $\text{LG}_{0,-6}$ (Overall / Strong) | Pilot 3: $\text{LG}_{1,9}$ (Overall / Strong) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `resnet` (ResNet-18 (GN)) | `same_real_spatial` | $90.06 \pm 0.36$ / $79.51 \pm 0.95$ | $96.08 \pm 0.31$ / $90.87 \pm 0.83$ | $94.99 \pm 0.16$ / $90.03 \pm 0.48$ | $93.82 \pm 0.40$ / $86.28 \pm 0.94$ |
| `resnet` (ResNet-18 (GN)) | `same_real_global` | $73.78 \pm 0.82$ / $48.32 \pm 1.03$ | $82.64 \pm 0.59$ / $65.56 \pm 1.29$ | $82.74 \pm 0.72$ / $65.39 \pm 1.40$ | $75.89 \pm 1.24$ / $53.67 \pm 1.68$ |
| `fno` (FNO-2D) | `same_real_spatial` | $85.90 \pm 0.49$ / $68.11 \pm 1.31$ | $94.08 \pm 0.09$ / $85.13 \pm 0.25$ | $92.67 \pm 0.33$ / $82.40 \pm 0.68$ | $91.49 \pm 0.37$ / $79.72 \pm 0.92$ |
| `fno` (FNO-2D) | `same_real_global` | $75.43 \pm 0.32$ / $46.27 \pm 0.82$ | $81.92 \pm 0.57$ / $60.66 \pm 1.36$ | $81.28 \pm 0.27$ / $58.31 \pm 0.30$ | $78.42 \pm 0.25$ / $53.45 \pm 0.67$ |
| `vit` (ViT-Tiny) | `same_real_spatial` | $77.81 \pm 0.23$ / $58.87 \pm 0.96$ | $90.32 \pm 0.49$ / $81.57 \pm 0.77$ | $90.59 \pm 0.33$ / $81.53 \pm 0.74$ | $88.05 \pm 0.49$ / $76.31 \pm 0.80$ |
| `vit` (ViT-Tiny) | `same_real_global` | $71.58 \pm 0.62$ / $44.78 \pm 0.76$ | $79.31 \pm 1.11$ / $61.10 \pm 3.04$ | $79.30 \pm 0.50$ / $62.63 \pm 0.66$ | $73.29 \pm 0.78$ / $49.56 \pm 2.45$ |
| `vmamba` (VMamba) | `same_real_spatial` | $79.07 \pm 0.76$ / $61.27 \pm 1.05$ | $89.64 \pm 0.90$ / $80.17 \pm 1.13$ | $90.05 \pm 0.90$ / $81.18 \pm 1.50$ | $87.49 \pm 0.37$ / $75.38 \pm 0.94$ |
| `vmamba` (VMamba) | `same_real_global` | $71.77 \pm 0.73$ / $46.83 \pm 0.57$ | $80.99 \pm 0.48$ / $64.73 \pm 0.94$ | $80.28 \pm 0.44$ / $63.51 \pm 0.61$ | $74.57 \pm 0.74$ / $52.34 \pm 1.95$ |
---

## 14. Out-of-Distribution Extrapolation to Unseen Strong Turbulence (Experiment E3, 10k, N=5, val-selected)

Models in this section are trained exclusively on the **first 10 turbulence levels** ($C_n^2 \in [4.4\times 10^{-10}, 6.0\times 10^{-8}]\text{ m}^{-2/3}$, `train/seen_extrap`) and evaluated on both the seen range (10 levels, 7,500 test samples) and the **3 held-out strongest levels** defined in [`csc/cn2.py::HELDOUT_EXTRAP`](file:///home/lzepedanunez_google_com/conditional_signal_classification/csc/cn2.py#L57) ($C_n^2 \in \{7.0, 7.5, 8.0\}\times 10^{-8}\text{ m}^{-2/3}$, 2,250 test samples). Learning rates are selected on `val/seen_extrap` (`summary.json["best_value"]`). Generated by [`scripts/paper/plot_extrap.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/plot_extrap.py).

| Backbone | `plain` (Seen 10 / Held-Out OOD 3) | `same_cn2_spatial` (Seen 10 / Held-Out OOD 3) | `same_real_global` (Seen 10 / Held-Out OOD 3) | `same_real_spatial` (Seen 10 / Held-Out OOD 3) |
| :--- | :---: | :---: | :---: | :---: |
| `cnn` (CNN-3) | $79.73 \pm 0.62$ / **$32.19 \pm 1.00$** | $80.12 \pm 0.15$ / **$40.05 \pm 0.85$** | $91.67 \pm 0.55$ / **$68.44 \pm 1.41$** | $99.38 \pm 0.11$ / **$97.40 \pm 0.47$** |
| `resnet` (ResNet-18 (GN)) | $81.11 \pm 0.27$ / **$35.46 \pm 1.49$** | $81.27 \pm 0.81$ / **$42.65 \pm 0.60$** | $93.39 \pm 0.19$ / **$70.47 \pm 1.63$** | $99.66 \pm 0.08$ / **$98.24 \pm 0.21$** |
| `convnext` (ConvNeXt-F) | $78.89 \pm 0.27$ / **$34.64 \pm 1.14$** | $78.03 \pm 0.45$ / **$39.65 \pm 1.11$** | $85.38 \pm 0.57$ / **$62.42 \pm 0.74$** | $98.99 \pm 0.13$ / **$94.74 \pm 0.95$** |
| `shufflenet` (ShuffleNet-V2) | $80.15 \pm 0.58$ / **$32.40 \pm 0.29$** | $78.88 \pm 0.73$ / **$40.20 \pm 0.68$** | $92.37 \pm 0.46$ / **$68.08 \pm 1.15$** | $99.40 \pm 0.11$ / **$97.37 \pm 0.29$** |
| `fno` (FNO-2D) | $80.96 \pm 0.27$ / **$32.34 \pm 1.15$** | $82.70 \pm 0.23$ / **$38.57 \pm 0.80$** | $89.97 \pm 0.28$ / **$52.88 \pm 1.52$** | $99.45 \pm 0.09$ / **$97.02 \pm 0.42$** |
| `mixer` (MLP-Mixer) | $78.66 \pm 0.46$ / **$31.17 \pm 0.67$** | $80.09 \pm 0.59$ / **$39.70 \pm 0.42$** | $92.17 \pm 0.39$ / **$66.54 \pm 1.67$** | $98.39 \pm 0.28$ / **$93.78 \pm 0.62$** |
| `vit` (ViT-Tiny) | $76.61 \pm 0.35$ / **$30.12 \pm 1.15$** | $77.28 \pm 0.90$ / **$40.44 \pm 0.65$** | $90.62 \pm 0.64$ / **$64.95 \pm 2.14$** | $97.66 \pm 0.42$ / **$95.46 \pm 0.57$** |
| `swin` (Swin-Tiny) | $77.13 \pm 0.32$ / **$28.95 \pm 1.19$** | $78.49 \pm 0.17$ / **$40.11 \pm 0.73$** | $92.28 \pm 0.18$ / **$68.21 \pm 0.72$** | $96.49 \pm 0.69$ / **$92.59 \pm 0.78$** |
| `funnel_vit` (Funnel-ViT) | $76.86 \pm 0.28$ / **$29.80 \pm 0.92$** | $77.72 \pm 0.57$ / **$40.73 \pm 0.72$** | $91.09 \pm 0.59$ / **$64.45 \pm 2.16$** | $97.58 \pm 0.30$ / **$95.39 \pm 0.71$** |
| `vmamba` (VMamba) | $76.36 \pm 0.70$ / **$30.24 \pm 1.14$** | $76.84 \pm 0.56$ / **$39.23 \pm 0.39$** | $88.07 \pm 0.63$ / **$61.48 \pm 1.59$** | $97.18 \pm 0.48$ / **$93.48 \pm 0.82$** |
---

## 15. Compute-Matched 20,000-Step Plain Control vs. Warm-Start & From-Scratch Conditioning (Experiment E4, `study50_pilots_hrmix`, N=5)

Because `warm_finetune` trains for $10,000$ `plain` pretraining steps followed by $10,000$ conditional fine-tuning steps (`lr=1e-3`, $20,000$ total gradient steps), we compare against a compute-matched **20,000-step `plain` baseline** (`warmup_steps=1000`, $N=5$ seeds) at each backbone's validation-selected best `plain` learning rate on `study50_pilots_hrmix`. Generated by [`scripts/paper/table_warmstart.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/table_warmstart.py) (`optics_letters/figures/tables/table_warmstart.tex`). Each cell reports Overall / Strong test accuracy (\%, mean $\pm$ sample std, `ddof=1`).

| Backbone | `plain` 10k (Best LR) | `plain` 20k (Best LR) | `warm_frozen` Concat (10k+10k) | `warm_finetune` Concat (10k+10k) | From-Scratch Concat 10k | `warm_frozen` Global (10k+10k) | `warm_finetune` Global (10k+10k) | From-Scratch Global 10k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cnn` (CNN-3) | $68.84 \pm 0.54$ / $36.67 \pm 0.99$ | $70.43 \pm 0.38$ / $38.41 \pm 1.31$ | $82.63 \pm 1.17$ / $60.74 \pm 2.20$ | $94.86 \pm 0.46$ / $87.95 \pm 1.11$ | $99.33 \pm 0.15$ / $98.47 \pm 0.26$ | $82.27 \pm 0.71$ / $62.27 \pm 1.12$ | $86.35 \pm 0.65$ / $70.27 \pm 0.99$ | $87.33 \pm 0.52$ / $73.39 \pm 1.05$ |
| `resnet` (ResNet-18 (GN)) | $69.28 \pm 1.06$ / $38.55 \pm 1.16$ | $69.91 \pm 0.98$ / $38.33 \pm 1.26$ | $85.42 \pm 1.58$ / $67.80 \pm 3.80$ | $94.80 \pm 1.33$ / $87.76 \pm 3.41$ | $99.64 \pm 0.03$ / $99.22 \pm 0.12$ | $83.87 \pm 1.26$ / $65.67 \pm 1.92$ | $78.45 \pm 2.79$ / $55.15 \pm 5.01$ | $89.20 \pm 0.53$ / $76.31 \pm 1.24$ |
| `convnext` (ConvNeXt-F) | $67.98 \pm 0.60$ / $37.89 \pm 0.91$ | $70.21 \pm 0.57$ / $39.37 \pm 0.33$ | $76.92 \pm 0.34$ / $53.11 \pm 0.97$ | $93.36 \pm 0.32$ / $84.48 \pm 0.68$ | $98.88 \pm 0.11$ / $97.43 \pm 0.28$ | $82.11 \pm 0.44$ / $64.55 \pm 1.20$ | $86.15 \pm 0.33$ / $71.35 \pm 0.78$ | $86.00 \pm 1.18$ / $72.21 \pm 1.60$ |
| `shufflenet` (ShuffleNet-V2) | $69.36 \pm 0.77$ / $37.39 \pm 1.75$ | $68.78 \pm 0.89$ / $38.61 \pm 2.23$ | $82.71 \pm 1.52$ / $60.77 \pm 3.43$ | $95.53 \pm 0.96$ / $88.94 \pm 2.77$ | $99.30 \pm 0.05$ / $98.35 \pm 0.17$ | $85.62 \pm 0.48$ / $68.31 \pm 1.37$ | $85.78 \pm 3.63$ / $68.85 \pm 7.07$ | $89.20 \pm 0.65$ / $76.45 \pm 1.00$ |
| `fno` (FNO-2D) | $71.19 \pm 0.34$ / $39.01 \pm 0.89$ | $70.88 \pm 0.28$ / $38.59 \pm 0.88$ | $77.29 \pm 1.42$ / $48.66 \pm 3.02$ | $95.05 \pm 0.37$ / $87.21 \pm 0.88$ | $99.34 \pm 0.05$ / $98.41 \pm 0.12$ | $82.21 \pm 2.52$ / $60.19 \pm 5.11$ | $82.26 \pm 1.66$ / $59.32 \pm 3.06$ | $86.31 \pm 0.26$ / $68.17 \pm 0.86$ |
| `mixer` (MLP-Mixer) | $68.70 \pm 0.46$ / $37.04 \pm 0.34$ | $69.82 \pm 0.37$ / $36.77 \pm 0.81$ | $81.63 \pm 0.72$ / $62.08 \pm 1.78$ | $95.71 \pm 0.30$ / $90.41 \pm 0.77$ | $98.21 \pm 0.35$ / $96.51 \pm 0.64$ | $84.35 \pm 0.66$ / $66.52 \pm 1.29$ | $87.55 \pm 0.49$ / $72.53 \pm 1.22$ | $87.76 \pm 0.65$ / $73.36 \pm 1.37$ |
| `vit` (ViT-Tiny) | $65.95 \pm 0.54$ / $34.57 \pm 1.27$ | $67.83 \pm 0.38$ / $34.81 \pm 0.64$ | $88.04 \pm 0.74$ / $78.49 \pm 0.80$ | $97.80 \pm 0.13$ / $96.44 \pm 0.33$ | $97.43 \pm 0.25$ / $96.68 \pm 0.54$ | $84.85 \pm 0.67$ / $69.23 \pm 0.85$ | $87.25 \pm 0.43$ / $72.69 \pm 1.16$ | $85.75 \pm 1.08$ / $70.89 \pm 2.01$ |
| `swin` (Swin-Tiny) | $65.72 \pm 0.34$ / $33.03 \pm 0.82$ | $67.54 \pm 0.24$ / $33.29 \pm 0.47$ | $79.71 \pm 0.74$ / $57.55 \pm 2.00$ | $98.00 \pm 0.09$ / $96.30 \pm 0.12$ | $95.69 \pm 0.32$ / $93.96 \pm 0.27$ | $84.54 \pm 0.74$ / $67.90 \pm 1.09$ | $87.49 \pm 0.31$ / $73.56 \pm 0.73$ | $87.52 \pm 0.35$ / $73.69 \pm 0.46$ |
| `funnel_vit` (Funnel-ViT) | $66.61 \pm 0.54$ / $34.64 \pm 0.70$ | $68.26 \pm 0.35$ / $34.70 \pm 0.57$ | $87.07 \pm 0.52$ / $76.08 \pm 1.73$ | $97.59 \pm 0.23$ / $96.12 \pm 0.34$ | $97.35 \pm 0.37$ / $96.46 \pm 0.36$ | $85.37 \pm 0.43$ / $69.63 \pm 0.90$ | $87.44 \pm 0.69$ / $72.49 \pm 1.66$ | $85.00 \pm 0.91$ / $70.39 \pm 1.48$ |
| `vmamba` (VMamba) | $65.44 \pm 0.67$ / $35.15 \pm 1.01$ | $67.54 \pm 0.18$ / $36.31 \pm 0.84$ | $76.65 \pm 0.59$ / $56.25 \pm 2.25$ | $96.69 \pm 0.26$ / $93.89 \pm 0.27$ | $96.48 \pm 0.34$ / $94.91 \pm 0.20$ | $79.99 \pm 1.75$ / $61.01 \pm 3.48$ | $85.69 \pm 0.62$ / $70.74 \pm 1.57$ | $85.05 \pm 0.67$ / $70.25 \pm 1.21$ |
---

## 16. Two-Grid Dataset Strong-Turbulence Benchmark (`study50_pilots_hrmix`, Experiment E10, 10k, N=5)

All 18 shards (train/val/test) for $C_n^2 \in \{2.5, 4.4, 6.0, 7.0, 7.5, 8.0\}\times 10^{-8}\text{ m}^{-2/3}$ use **$\Delta x = 0.05\text{ mm}$ ($1000^2$ grid, PML $80$, `sensor_pool = 20`, preserving the exact $1\text{ mm}$ detector pixel)** in `data/v2/study50_pilots_hrmix/manifest.json`. Below are the 10,000-step 5-seed core arms (`plain`, `same_real_global`, `same_real_spatial`) on `study50_pilots_hrmix`. Generated by [`scripts/paper/table_hrmix.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/table_hrmix.py).

| Backbone | `plain` (Overall / Strong) | `same_real_global` (Overall / Strong) | `same_real_spatial` (Overall / Strong) |
| :--- | :---: | :---: | :---: |
| `cnn` (CNN-3) | $68.84 \pm 0.54$ / **$36.67 \pm 0.99$** | $87.33 \pm 0.52$ / **$73.39 \pm 1.05$** | $99.33 \pm 0.15$ / **$98.47 \pm 0.26$** |
| `resnet` (ResNet-18 (GN)) | $69.28 \pm 1.06$ / **$38.55 \pm 1.16$** | $89.20 \pm 0.53$ / **$76.31 \pm 1.24$** | $99.64 \pm 0.03$ / **$99.22 \pm 0.12$** |
| `convnext` (ConvNeXt-F) | $67.98 \pm 0.60$ / **$37.89 \pm 0.91$** | $86.00 \pm 1.18$ / **$72.21 \pm 1.60$** | $98.88 \pm 0.11$ / **$97.43 \pm 0.28$** |
| `shufflenet` (ShuffleNet-V2) | $69.36 \pm 0.77$ / **$37.39 \pm 1.75$** | $89.20 \pm 0.65$ / **$76.45 \pm 1.00$** | $99.30 \pm 0.05$ / **$98.35 \pm 0.17$** |
| `fno` (FNO-2D) | $71.19 \pm 0.34$ / **$39.01 \pm 0.89$** | $86.31 \pm 0.26$ / **$68.17 \pm 0.86$** | $99.34 \pm 0.05$ / **$98.41 \pm 0.12$** |
| `mixer` (MLP-Mixer) | $68.70 \pm 0.46$ / **$37.04 \pm 0.34$** | $87.76 \pm 0.65$ / **$73.36 \pm 1.37$** | $98.21 \pm 0.35$ / **$96.51 \pm 0.64$** |
| `vit` (ViT-Tiny) | $65.95 \pm 0.54$ / **$34.57 \pm 1.27$** | $85.75 \pm 1.08$ / **$70.89 \pm 2.01$** | $97.43 \pm 0.25$ / **$96.68 \pm 0.54$** |
| `swin` (Swin-Tiny) | $65.72 \pm 0.34$ / **$33.03 \pm 0.82$** | $87.52 \pm 0.35$ / **$73.69 \pm 0.46$** | $95.69 \pm 0.32$ / **$93.96 \pm 0.27$** |
| `funnel_vit` (Funnel-ViT) | $66.61 \pm 0.54$ / **$34.64 \pm 0.70$** | $85.00 \pm 0.91$ / **$70.39 \pm 1.48$** | $97.35 \pm 0.37$ / **$96.46 \pm 0.36$** |
| `vmamba` (VMamba) | $65.44 \pm 0.67$ / **$35.15 \pm 1.01$** | $85.05 \pm 0.67$ / **$70.25 \pm 1.21$** | $96.48 \pm 0.34$ / **$94.91 \pm 0.20$** |
---

## 17. Partial Channel Decorrelation $\rho \in [0, 1]$ (Experiment E7, 10k, N=5, val-selected)

To quantify the temporal/spatial channel coherence required between the pilot beacon and the transmitted data symbol, pilots are propagated through a partially decorrelated refractive-index perturbation volume:
$$\delta n_p(\mathbf{x}) = \rho\,\delta n(\mathbf{x}) + \sqrt{1 - \rho^2}\,\delta n'(\mathbf{x})$$
where $\delta n$ is the symbol's medium realization and $\delta n'$ is an independent Von Kármán medium realization at the **same** $C_n^2$ (`seed ^ 0x9E3779B9`) on the two-grid dataset `study50_pilots_hrmix` ($500^2, \Delta x=0.1\text{ mm}$ for $C_n^2 < 2.5\times 10^{-8}$; $1000^2, \Delta x=0.05\text{ mm}$ for $C_n^2 \ge 2.5\times 10^{-8}$). Generated by [`scripts/paper/gen_e7_rho_data.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/gen_e7_rho_data.py) and [`scripts/paper/plot_e7_rho.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/plot_e7_rho.py).

### 17.1 Zero-Shot Evaluation Across $\rho \in \{0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0\}$ (Overall / Strong Test Accuracy, %)

| Backbone | Arm | `plain` (No Pilots) | $\rho = 0.0$ | $\rho = 0.25$ | $\rho = 0.50$ | $\rho = 0.75$ | $\rho = 0.90$ | $\rho = 0.95$ | $\rho = 1.00$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cnn` (CNN-3) | `same_real_spatial` | $68.84 \pm 0.54$ / $36.67 \pm 0.99$ | $33.94 \pm 2.95$ / $17.33 \pm 2.33$ | $38.38 \pm 2.42$ / $20.54 \pm 2.31$ | $44.89 \pm 2.09$ / $25.37 \pm 2.75$ | $55.12 \pm 1.74$ / $33.91 \pm 2.98$ | $67.42 \pm 1.04$ / $44.80 \pm 1.80$ | $75.84 \pm 1.07$ / $53.35 \pm 2.04$ | $99.33 \pm 0.15$ / $98.47 \pm 0.26$ |
| `cnn` (CNN-3) | `same_real_global` | $68.84 \pm 0.54$ / $36.67 \pm 0.99$ | $63.94 \pm 0.68$ / $34.00 \pm 0.79$ | $66.17 \pm 0.62$ / $36.55 \pm 0.83$ | $69.25 \pm 0.63$ / $40.75 \pm 0.88$ | $74.31 \pm 0.40$ / $48.49 \pm 0.86$ | $79.94 \pm 0.33$ / $58.45 \pm 0.76$ | $82.85 \pm 0.53$ / $63.58 \pm 1.17$ | $87.33 \pm 0.52$ / $73.39 \pm 1.05$ |
| `resnet` (ResNet-18 (GN)) | `same_real_spatial` | $69.28 \pm 1.06$ / $38.55 \pm 1.16$ | $32.84 \pm 3.53$ / $15.38 \pm 3.30$ | $36.97 \pm 3.51$ / $18.27 \pm 3.18$ | $42.84 \pm 3.27$ / $22.71 \pm 3.19$ | $52.22 \pm 3.20$ / $29.90 \pm 3.84$ | $63.30 \pm 2.06$ / $38.22 \pm 3.22$ | $71.72 \pm 1.21$ / $45.63 \pm 2.02$ | $99.64 \pm 0.03$ / $99.22 \pm 0.12$ |
| `resnet` (ResNet-18 (GN)) | `same_real_global` | $69.28 \pm 1.06$ / $38.55 \pm 1.16$ | $64.06 \pm 0.54$ / $34.17 \pm 0.92$ | $66.53 \pm 0.55$ / $37.38 \pm 0.93$ | $70.19 \pm 0.49$ / $42.33 \pm 0.72$ | $75.69 \pm 0.34$ / $50.29 \pm 0.86$ | $81.57 \pm 0.43$ / $60.76 \pm 1.04$ | $84.70 \pm 0.46$ / $66.57 \pm 1.01$ | $89.20 \pm 0.53$ / $76.31 \pm 1.24$ |
| `convnext` (ConvNeXt-F) | `same_real_spatial` | $67.98 \pm 0.60$ / $37.89 \pm 0.91$ | $44.06 \pm 1.44$ / $20.89 \pm 1.91$ | $47.67 \pm 1.23$ / $22.99 \pm 1.77$ | $53.04 \pm 1.41$ / $26.83 \pm 2.00$ | $61.73 \pm 1.10$ / $35.25 \pm 1.67$ | $72.37 \pm 1.27$ / $47.51 \pm 1.99$ | $80.72 \pm 1.31$ / $59.16 \pm 2.41$ | $98.88 \pm 0.11$ / $97.43 \pm 0.28$ |
| `convnext` (ConvNeXt-F) | `same_real_global` | $67.98 \pm 0.60$ / $37.89 \pm 0.91$ | $62.73 \pm 0.51$ / $32.99 \pm 0.72$ | $65.25 \pm 0.50$ / $35.86 \pm 0.87$ | $68.59 \pm 0.42$ / $40.25 \pm 0.85$ | $73.53 \pm 0.49$ / $47.79 \pm 0.40$ | $78.95 \pm 0.69$ / $57.14 \pm 0.75$ | $81.86 \pm 0.80$ / $62.85 \pm 1.08$ | $86.00 \pm 1.18$ / $72.21 \pm 1.60$ |
| `shufflenet` (ShuffleNet-V2) | `same_real_spatial` | $69.36 \pm 0.77$ / $37.39 \pm 1.75$ | $35.34 \pm 5.41$ / $14.94 \pm 3.94$ | $39.28 \pm 5.28$ / $17.21 \pm 4.43$ | $45.06 \pm 4.70$ / $21.66 \pm 4.56$ | $54.50 \pm 3.21$ / $29.93 \pm 3.92$ | $65.95 \pm 2.17$ / $40.77 \pm 1.94$ | $73.99 \pm 1.91$ / $49.12 \pm 1.97$ | $99.30 \pm 0.05$ / $98.35 \pm 0.17$ |
| `shufflenet` (ShuffleNet-V2) | `same_real_global` | $69.36 \pm 0.77$ / $37.39 \pm 1.75$ | $63.92 \pm 0.33$ / $34.19 \pm 0.35$ | $66.56 \pm 0.14$ / $37.35 \pm 0.15$ | $69.90 \pm 0.29$ / $41.71 \pm 0.15$ | $75.69 \pm 0.28$ / $50.62 \pm 0.22$ | $81.39 \pm 0.45$ / $60.14 \pm 0.53$ | $84.51 \pm 0.44$ / $65.90 \pm 0.22$ | $89.20 \pm 0.65$ / $76.45 \pm 1.00$ |
| `fno` (FNO-2D) | `same_real_spatial` | $71.19 \pm 0.34$ / $39.01 \pm 0.89$ | $32.78 \pm 2.88$ / $12.97 \pm 2.66$ | $36.16 \pm 2.69$ / $14.53 \pm 3.02$ | $41.45 \pm 2.57$ / $17.57 \pm 2.90$ | $51.05 \pm 2.00$ / $25.25 \pm 2.24$ | $63.23 \pm 1.65$ / $36.99 \pm 1.61$ | $71.20 \pm 1.49$ / $45.04 \pm 1.54$ | $99.34 \pm 0.05$ / $98.41 \pm 0.12$ |
| `fno` (FNO-2D) | `same_real_global` | $71.19 \pm 0.34$ / $39.01 \pm 0.89$ | $67.67 \pm 0.39$ / $32.86 \pm 0.39$ | $69.49 \pm 0.40$ / $35.46 \pm 0.60$ | $72.23 \pm 0.38$ / $39.69 \pm 0.82$ | $76.29 \pm 0.26$ / $47.38 \pm 0.88$ | $80.73 \pm 0.16$ / $55.79 \pm 0.40$ | $83.03 \pm 0.27$ / $60.74 \pm 0.63$ | $86.31 \pm 0.26$ / $68.17 \pm 0.86$ |
| `mixer` (MLP-Mixer) | `same_real_spatial` | $68.70 \pm 0.46$ / $37.04 \pm 0.34$ | $38.52 \pm 3.20$ / $13.59 \pm 3.17$ | $42.95 \pm 3.39$ / $16.49 \pm 3.79$ | $49.00 \pm 3.19$ / $21.61 \pm 3.80$ | $59.16 \pm 2.58$ / $32.75 \pm 2.82$ | $70.47 \pm 1.93$ / $45.23 \pm 2.01$ | $78.20 \pm 1.56$ / $54.94 \pm 1.72$ | $98.21 \pm 0.35$ / $96.51 \pm 0.64$ |
| `mixer` (MLP-Mixer) | `same_real_global` | $68.70 \pm 0.46$ / $37.04 \pm 0.34$ | $62.45 \pm 0.53$ / $31.58 \pm 0.37$ | $64.93 \pm 0.40$ / $33.90 \pm 0.45$ | $68.55 \pm 0.36$ / $38.59 \pm 0.70$ | $74.22 \pm 0.26$ / $47.18 \pm 0.59$ | $80.19 \pm 0.32$ / $57.53 \pm 0.67$ | $83.42 \pm 0.45$ / $63.63 \pm 0.96$ | $87.76 \pm 0.65$ / $73.36 \pm 1.37$ |
| `vit` (ViT-Tiny) | `same_real_spatial` | $65.95 \pm 0.54$ / $34.57 \pm 1.27$ | $31.89 \pm 0.77$ / $14.47 \pm 0.93$ | $35.15 \pm 0.86$ / $16.25 \pm 1.23$ | $40.16 \pm 0.64$ / $19.93 \pm 0.82$ | $49.68 \pm 0.72$ / $29.55 \pm 0.64$ | $61.39 \pm 1.29$ / $40.13 \pm 1.51$ | $69.75 \pm 0.93$ / $47.79 \pm 1.02$ | $97.43 \pm 0.25$ / $96.68 \pm 0.54$ |
| `vit` (ViT-Tiny) | `same_real_global` | $65.95 \pm 0.54$ / $34.57 \pm 1.27$ | $62.47 \pm 0.82$ / $31.90 \pm 0.75$ | $64.89 \pm 0.64$ / $34.62 \pm 0.67$ | $67.83 \pm 0.76$ / $38.75 \pm 1.05$ | $72.93 \pm 0.74$ / $46.82 \pm 1.38$ | $78.56 \pm 0.65$ / $56.31 \pm 1.64$ | $81.42 \pm 0.81$ / $61.95 \pm 1.99$ | $85.75 \pm 1.08$ / $70.89 \pm 2.01$ |
| `swin` (Swin-Tiny) | `same_real_spatial` | $65.72 \pm 0.34$ / $33.03 \pm 0.82$ | $34.77 \pm 1.22$ / $15.65 \pm 1.26$ | $38.32 \pm 0.90$ / $18.08 \pm 1.33$ | $43.69 \pm 0.72$ / $22.17 \pm 1.28$ | $53.10 \pm 0.66$ / $31.43 \pm 0.93$ | $64.61 \pm 0.58$ / $42.91 \pm 0.62$ | $72.34 \pm 0.50$ / $50.91 \pm 0.52$ | $95.69 \pm 0.32$ / $93.96 \pm 0.27$ |
| `swin` (Swin-Tiny) | `same_real_global` | $65.72 \pm 0.34$ / $33.03 \pm 0.82$ | $63.57 \pm 0.44$ / $33.17 \pm 0.33$ | $65.94 \pm 0.38$ / $35.93 \pm 0.29$ | $69.39 \pm 0.33$ / $40.23 \pm 0.45$ | $74.94 \pm 0.46$ / $48.77 \pm 0.59$ | $80.37 \pm 0.23$ / $58.50 \pm 0.60$ | $83.32 \pm 0.21$ / $64.25 \pm 0.38$ | $87.52 \pm 0.35$ / $73.69 \pm 0.46$ |
| `funnel_vit` (Funnel-ViT) | `same_real_spatial` | $66.61 \pm 0.54$ / $34.64 \pm 0.70$ | $30.47 \pm 1.31$ / $13.39 \pm 1.45$ | $33.68 \pm 1.33$ / $14.79 \pm 1.72$ | $38.79 \pm 1.42$ / $18.23 \pm 2.40$ | $48.66 \pm 1.28$ / $28.19 \pm 3.11$ | $61.48 \pm 0.62$ / $41.35 \pm 0.89$ | $70.06 \pm 0.62$ / $48.80 \pm 0.96$ | $97.35 \pm 0.37$ / $96.46 \pm 0.36$ |
| `funnel_vit` (Funnel-ViT) | `same_real_global` | $66.61 \pm 0.54$ / $34.64 \pm 0.70$ | $62.00 \pm 0.81$ / $32.13 \pm 0.45$ | $64.28 \pm 0.70$ / $34.69 \pm 0.26$ | $67.33 \pm 0.63$ / $38.58 \pm 0.38$ | $72.64 \pm 0.56$ / $47.07 \pm 0.76$ | $77.96 \pm 0.62$ / $55.79 \pm 1.16$ | $80.91 \pm 0.66$ / $61.61 \pm 1.12$ | $85.00 \pm 0.91$ / $70.39 \pm 1.48$ |
| `vmamba` (VMamba) | `same_real_spatial` | $65.44 \pm 0.67$ / $35.15 \pm 1.01$ | $38.50 \pm 1.61$ / $17.69 \pm 2.23$ | $42.30 \pm 1.71$ / $20.49 \pm 2.67$ | $47.81 \pm 1.76$ / $25.16 \pm 1.92$ | $56.83 \pm 1.32$ / $34.52 \pm 1.07$ | $67.24 \pm 1.33$ / $45.40 \pm 1.06$ | $74.64 \pm 1.24$ / $54.03 \pm 1.15$ | $96.48 \pm 0.34$ / $94.91 \pm 0.20$ |
| `vmamba` (VMamba) | `same_real_global` | $65.44 \pm 0.67$ / $35.15 \pm 1.01$ | $62.63 \pm 0.40$ / $33.17 \pm 0.48$ | $65.02 \pm 0.33$ / $35.78 \pm 0.45$ | $68.25 \pm 0.28$ / $40.03 \pm 0.62$ | $73.13 \pm 0.48$ / $47.43 \pm 1.06$ | $78.64 \pm 0.41$ / $56.78 \pm 0.82$ | $81.26 \pm 0.57$ / $61.74 \pm 0.93$ | $85.05 \pm 0.67$ / $70.25 \pm 1.21$ |

### 17.2 Retrained Models at $\rho \in \{0.5, 0.9\}$ vs. Zero-Shot Evaluation (`resnet, vit, fno, vmamba`, 10k steps, $N=5$ seeds)

| Backbone | Arm | $\rho = 0.5$ Zero-Shot (Overall / Strong) | $\rho = 0.5$ Retrained (Overall / Strong) | $\rho = 0.9$ Zero-Shot (Overall / Strong) | $\rho = 0.9$ Retrained (Overall / Strong) | $\rho = 1.0$ Baseline (Overall / Strong) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `resnet` (ResNet-18 (GN)) | `same_real_spatial` | $42.84 \pm 3.27$ / $22.71 \pm 3.19$ | **$75.05 \pm 1.00$ / $50.75 \pm 1.94$** | $63.30 \pm 2.06$ / $38.22 \pm 3.22$ | **$92.23 \pm 0.26$ / $81.89 \pm 0.65$** | $99.64 \pm 0.03$ / $99.22 \pm 0.12$ |
| `resnet` (ResNet-18 (GN)) | `same_real_global` | $70.19 \pm 0.49$ / $42.33 \pm 0.72$ | **$71.09 \pm 0.73$ / $46.82 \pm 1.42$** | $81.57 \pm 0.43$ / $60.76 \pm 1.04$ | **$80.06 \pm 1.06$ / $59.73 \pm 0.59$** | $89.20 \pm 0.53$ / $76.31 \pm 1.24$ |
| `vit` (ViT-Tiny) | `same_real_spatial` | $40.16 \pm 0.64$ / $19.93 \pm 0.82$ | **$72.48 \pm 0.66$ / $48.35 \pm 0.54$** | $61.39 \pm 1.29$ / $40.13 \pm 1.51$ | **$86.28 \pm 1.05$ / $72.50 \pm 1.49$** | $97.43 \pm 0.25$ / $96.68 \pm 0.54$ |
| `vit` (ViT-Tiny) | `same_real_global` | $67.83 \pm 0.76$ / $38.75 \pm 1.05$ | **$71.50 \pm 0.38$ / $45.50 \pm 0.55$** | $78.56 \pm 0.65$ / $56.31 \pm 1.64$ | **$79.34 \pm 0.80$ / $57.91 \pm 1.11$** | $85.75 \pm 1.08$ / $70.89 \pm 2.01$ |
| `fno` (FNO-2D) | `same_real_spatial` | $41.45 \pm 2.57$ / $17.57 \pm 2.90$ | **$74.07 \pm 0.43$ / $44.01 \pm 1.34$** | $63.23 \pm 1.65$ / $36.99 \pm 1.61$ | **$89.31 \pm 0.13$ / $74.53 \pm 0.68$** | $99.34 \pm 0.05$ / $98.41 \pm 0.12$ |
| `fno` (FNO-2D) | `same_real_global` | $72.23 \pm 0.38$ / $39.69 \pm 0.82$ | **$73.88 \pm 0.56$ / $44.87 \pm 0.91$** | $80.73 \pm 0.16$ / $55.79 \pm 0.40$ | **$79.68 \pm 0.34$ / $54.67 \pm 1.15$** | $86.31 \pm 0.26$ / $68.17 \pm 0.86$ |
| `vmamba` (VMamba) | `same_real_spatial` | $47.81 \pm 1.76$ / $25.16 \pm 1.92$ | **$72.13 \pm 0.49$ / $46.78 \pm 0.64$** | $67.24 \pm 1.33$ / $45.40 \pm 1.06$ | **$86.64 \pm 0.44$ / $72.06 \pm 0.79$** | $96.48 \pm 0.34$ / $94.91 \pm 0.20$ |
| `vmamba` (VMamba) | `same_real_global` | $68.25 \pm 0.28$ / $40.03 \pm 0.62$ | **$71.10 \pm 0.24$ / $46.09 \pm 1.07$** | $78.64 \pm 0.41$ / $56.78 \pm 0.82$ | **$78.20 \pm 1.20$ / $57.65 \pm 1.04$** | $85.05 \pm 0.67$ / $70.25 \pm 1.21$ |
---

## 18. Photon Budget & Detector Noise (Experiment E8, 10k, N=5, val-selected)

Evaluates and trains models on `study50_pilots_hrmix` under Poisson shot noise at $N_{\text{phot}} \in \{10^2, 3\times 10^2, 10^3, 3\times 10^3, 10^4, 10^6\}$ photons (pure shot-noise limit, $\sigma_{\text{read}} = 0$, roll/shift disabled, `eval_detector_noise=True` across all $N_{\text{phot}}$ including $10^6$; VMamba $\eta=10^{-3}$). Two photon-budget regimes are compared:
1. **Equal-per-frame photon budget (`per_frame`):** The target symbol and each of the $K=4$ pilots receive $N_{\text{phot}}$ photons per frame.
2. **Equal-total-photon budget (`equal_total`):** The $K=4$ pilots take an equal share of the total photon budget $N_{\text{phot}}$, so each of the $1+K=5$ frames (symbol and 4 pilots) receives $N_{\text{phot}} / 5$ photons, matching the total photon budget of `plain` ($K=0$).

Generated by [`scripts/paper/eval_e7_e8.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/eval_e7_e8.py) and [`scripts/paper/plot_e8_photons.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/plot_e8_photons.py).

### 18.1 Zero-Shot Evaluation Across 4 Representative Backbones (`resnet, vit, fno, vmamba`) (Trained at $10^6$ Photons, Evaluated at $N_{\text{phot}}$, Overall / Strong %)

| Backbone | Arm | Budget Mode | $10^2$ ph | $3\times 10^2$ ph | $10^3$ ph | $3\times 10^3$ ph | $10^4$ ph | $10^6$ ph |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `resnet` (ResNet-18 (GN)) | `plain` | Total=Frame | $17.89 \pm 5.59$ / $13.61 \pm 2.08$ | $30.53 \pm 5.50$ / $17.57 \pm 2.54$ | $49.97 \pm 4.49$ / $21.01 \pm 0.98$ | $61.63 \pm 1.38$ / $22.80 \pm 1.43$ | $69.05 \pm 1.21$ / $34.80 \pm 2.32$ | $75.09 \pm 0.49$ / $49.21 \pm 1.11$ |
| `resnet` (ResNet-18 (GN)) | `same_real_spatial` | Per-Frame | $18.11 \pm 4.24$ / $12.10 \pm 3.19$ | $31.85 \pm 3.98$ / $21.40 \pm 4.11$ | $55.92 \pm 3.57$ / $36.73 \pm 2.80$ | $80.06 \pm 2.15$ / $55.67 \pm 2.90$ | $96.04 \pm 0.83$ / $89.31 \pm 2.19$ | $99.62 \pm 0.06$ / $99.06 \pm 0.16$ |
| `resnet` (ResNet-18 (GN)) | `same_real_spatial` | Equal-Total ($P/5$) | $9.17 \pm 2.26$ / $7.87 \pm 1.51$ | $13.68 \pm 3.95$ / $9.95 \pm 2.53$ | $26.26 \pm 4.00$ / $17.22 \pm 4.72$ | $44.01 \pm 3.53$ / $30.53 \pm 3.88$ | $71.54 \pm 2.99$ / $46.13 \pm 2.82$ | $99.62 \pm 0.05$ / $99.07 \pm 0.13$ |
| `resnet` (ResNet-18 (GN)) | `same_real_global` | Per-Frame | $15.14 \pm 3.25$ / $10.45 \pm 3.16$ | $35.02 \pm 5.54$ / $18.04 \pm 4.18$ | $66.80 \pm 1.79$ / $34.27 \pm 3.17$ | $78.56 \pm 2.28$ / $49.64 \pm 5.32$ | $87.34 \pm 1.42$ / $69.69 \pm 3.59$ | $90.66 \pm 0.35$ / $78.12 \pm 0.76$ |
| `resnet` (ResNet-18 (GN)) | `same_real_global` | Equal-Total ($P/5$) | $7.54 \pm 3.14$ / $7.22 \pm 2.36$ | $10.70 \pm 0.90$ / $8.39 \pm 1.45$ | $26.67 \pm 8.31$ / $14.80 \pm 5.94$ | $55.62 \pm 1.98$ / $27.90 \pm 2.96$ | $74.98 \pm 2.14$ / $43.33 \pm 4.44$ | $90.61 \pm 0.38$ / $78.07 \pm 0.91$ |
| `vit` (ViT-Tiny) | `plain` | Total=Frame | $27.63 \pm 3.05$ / $15.39 \pm 0.80$ | $49.12 \pm 1.70$ / $19.46 \pm 0.83$ | $62.70 \pm 1.02$ / $25.55 \pm 2.05$ | $67.93 \pm 0.44$ / $34.64 \pm 0.98$ | $70.12 \pm 0.38$ / $38.57 \pm 0.80$ | $70.62 \pm 0.30$ / $39.35 \pm 0.68$ |
| `vit` (ViT-Tiny) | `same_real_spatial` | Per-Frame | $26.37 \pm 1.80$ / $16.99 \pm 2.05$ | $44.01 \pm 1.89$ / $30.51 \pm 1.90$ | $67.65 \pm 2.93$ / $48.67 \pm 2.00$ | $85.22 \pm 2.07$ / $69.28 \pm 3.34$ | $95.32 \pm 0.32$ / $89.46 \pm 0.71$ | $97.78 \pm 0.12$ / $94.97 \pm 0.25$ |
| `vit` (ViT-Tiny) | `same_real_spatial` | Equal-Total ($P/5$) | $11.89 \pm 1.13$ / $9.52 \pm 1.59$ | $20.54 \pm 1.34$ / $13.99 \pm 1.61$ | $37.25 \pm 1.67$ / $25.13 \pm 1.82$ | $57.48 \pm 2.64$ / $39.65 \pm 1.72$ | $78.94 \pm 2.37$ / $60.15 \pm 2.88$ | $97.79 \pm 0.11$ / $95.00 \pm 0.26$ |
| `vit` (ViT-Tiny) | `same_real_global` | Per-Frame | $26.44 \pm 2.61$ / $13.09 \pm 0.85$ | $56.78 \pm 1.15$ / $23.79 \pm 2.53$ | $76.45 \pm 2.18$ / $47.37 \pm 4.77$ | $83.20 \pm 0.88$ / $61.35 \pm 1.99$ | $85.54 \pm 0.43$ / $66.37 \pm 0.64$ | $86.51 \pm 0.38$ / $68.48 \pm 0.65$ |
| `vit` (ViT-Tiny) | `same_real_global` | Equal-Total ($P/5$) | $9.62 \pm 1.57$ / $8.40 \pm 1.52$ | $17.11 \pm 1.87$ / $10.81 \pm 0.71$ | $46.51 \pm 1.23$ / $19.09 \pm 1.66$ | $70.13 \pm 2.36$ / $37.95 \pm 4.92$ | $81.34 \pm 1.31$ / $57.49 \pm 3.16$ | $86.56 \pm 0.41$ / $68.44 \pm 0.69$ |
| `fno` (FNO-2D) | `plain` | Total=Frame | $27.85 \pm 3.90$ / $15.29 \pm 1.12$ | $39.54 \pm 2.62$ / $19.08 \pm 0.81$ | $61.24 \pm 0.45$ / $25.38 \pm 0.69$ | $68.86 \pm 0.20$ / $34.84 \pm 0.58$ | $71.59 \pm 0.17$ / $40.02 \pm 0.41$ | $72.52 \pm 0.06$ / $41.82 \pm 0.12$ |
| `fno` (FNO-2D) | `same_real_spatial` | Per-Frame | $10.89 \pm 1.21$ / $7.97 \pm 1.50$ | $19.61 \pm 0.66$ / $10.31 \pm 1.66$ | $46.29 \pm 2.46$ / $20.27 \pm 1.61$ | $75.74 \pm 2.26$ / $44.51 \pm 3.40$ | $95.33 \pm 1.00$ / $87.27 \pm 2.53$ | $99.48 \pm 0.06$ / $98.68 \pm 0.07$ |
| `fno` (FNO-2D) | `same_real_spatial` | Equal-Total ($P/5$) | $7.73 \pm 1.10$ / $7.30 \pm 0.92$ | $9.34 \pm 1.52$ / $7.51 \pm 1.12$ | $15.19 \pm 0.78$ / $9.09 \pm 1.96$ | $31.68 \pm 1.66$ / $14.19 \pm 1.85$ | $65.95 \pm 2.69$ / $32.79 \pm 2.27$ | $99.47 \pm 0.07$ / $98.63 \pm 0.18$ |
| `fno` (FNO-2D) | `same_real_global` | Per-Frame | $21.17 \pm 2.72$ / $7.99 \pm 0.87$ | $36.96 \pm 2.37$ / $11.18 \pm 2.55$ | $62.99 \pm 1.60$ / $23.57 \pm 2.96$ | $79.58 \pm 0.77$ / $52.19 \pm 1.87$ | $85.59 \pm 0.43$ / $65.82 \pm 0.82$ | $87.04 \pm 0.14$ / $69.33 \pm 0.48$ |
| `fno` (FNO-2D) | `same_real_global` | Equal-Total ($P/5$) | $10.79 \pm 1.45$ / $8.51 \pm 0.78$ | $16.78 \pm 2.69$ / $7.81 \pm 0.70$ | $29.92 \pm 2.87$ / $9.41 \pm 1.83$ | $52.17 \pm 1.68$ / $16.91 \pm 2.21$ | $74.59 \pm 1.10$ / $40.95 \pm 2.77$ | $87.01 \pm 0.17$ / $69.19 \pm 0.37$ |
| `vmamba` (VMamba) | `plain` | Total=Frame | $24.38 \pm 2.67$ / $16.31 \pm 1.19$ | $45.18 \pm 2.15$ / $21.21 \pm 0.35$ | $60.24 \pm 0.83$ / $25.83 \pm 0.66$ | $65.76 \pm 0.36$ / $31.91 \pm 0.82$ | $68.25 \pm 0.36$ / $36.26 \pm 1.17$ | $69.08 \pm 0.38$ / $37.38 \pm 0.90$ |
| `vmamba` (VMamba) | `same_real_spatial` | Per-Frame | $26.92 \pm 2.01$ / $16.77 \pm 1.59$ | $48.95 \pm 2.41$ / $32.02 \pm 2.49$ | $72.42 \pm 2.04$ / $52.91 \pm 2.44$ | $85.93 \pm 1.20$ / $70.69 \pm 1.92$ | $93.17 \pm 0.37$ / $84.92 \pm 0.77$ | $96.23 \pm 0.51$ / $91.59 \pm 1.10$ |
| `vmamba` (VMamba) | `same_real_spatial` | Equal-Total ($P/5$) | $9.46 \pm 0.99$ / $8.12 \pm 0.78$ | $19.40 \pm 1.97$ / $12.93 \pm 1.79$ | $40.79 \pm 2.56$ / $26.35 \pm 2.43$ | $63.52 \pm 2.28$ / $43.32 \pm 2.10$ | $81.45 \pm 1.66$ / $63.54 \pm 2.73$ | $96.20 \pm 0.50$ / $91.59 \pm 1.30$ |
| `vmamba` (VMamba) | `same_real_global` | Per-Frame | $13.37 \pm 2.65$ / $10.75 \pm 2.57$ | $48.41 \pm 3.68$ / $24.93 \pm 5.72$ | $74.44 \pm 1.84$ / $47.98 \pm 3.16$ | $82.12 \pm 0.43$ / $61.23 \pm 0.77$ | $85.00 \pm 0.40$ / $66.85 \pm 0.75$ | $85.96 \pm 0.23$ / $68.96 \pm 0.12$ |
| `vmamba` (VMamba) | `same_real_global` | Equal-Total ($P/5$) | $6.60 \pm 0.20$ / $6.74 \pm 0.26$ | $7.18 \pm 1.04$ / $8.37 \pm 1.45$ | $33.40 \pm 3.41$ / $18.09 \pm 5.69$ | $67.38 \pm 3.02$ / $39.29 \pm 5.30$ | $79.80 \pm 0.96$ / $56.67 \pm 2.13$ | $85.87 \pm 0.25$ / $68.65 \pm 0.34$ |

### 18.2 Retrained Models at Each Photon Budget & Allocation Regime (`resnet, vit, fno, vmamba`, 10k steps, $N=5$ seeds, Overall / Strong %)

| Backbone | Arm | Budget Mode | $10^2$ ph | $3\times 10^2$ ph | $10^3$ ph | $3\times 10^3$ ph | $10^4$ ph | $10^6$ ph |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `resnet` (ResNet-18 (GN)) | `plain` | Total=Frame | $61.05 \pm 0.07$ / $28.55 \pm 0.32$ | $68.49 \pm 0.26$ / $36.27 \pm 0.28$ | $72.38 \pm 0.15$ / $41.41 \pm 0.40$ | $74.08 \pm 0.29$ / $46.14 \pm 0.31$ | $74.60 \pm 0.26$ / $47.35 \pm 0.38$ | $75.09 \pm 0.49$ / $49.21 \pm 1.11$ |
| `resnet` (ResNet-18 (GN)) | `same_real_spatial` | Per-Frame | $70.62 \pm 0.21$ / $44.64 \pm 0.47$ | $83.90 \pm 0.09$ / $64.40 \pm 0.48$ | $93.98 \pm 0.20$ / $86.23 \pm 0.38$ | $98.19 \pm 0.10$ / $94.77 \pm 0.47$ | $99.17 \pm 0.06$ / $98.01 \pm 0.24$ | $99.62 \pm 0.06$ / $99.06 \pm 0.16$ |
| `resnet` (ResNet-18 (GN)) | `same_real_spatial` | Equal-Total ($P/5$) | $43.64 \pm 0.47$ / $24.58 \pm 0.25$ | $61.77 \pm 0.24$ / $35.55 \pm 0.39$ | $79.48 \pm 0.27$ / $56.12 \pm 0.35$ | $90.76 \pm 0.09$ / $77.83 \pm 0.27$ | $96.93 \pm 0.12$ / $92.73 \pm 0.42$ | $99.61 \pm 0.02$ / $99.00 \pm 0.11$ |
| `resnet` (ResNet-18 (GN)) | `same_real_global` | Per-Frame | — | — | — | — | — | $90.66 \pm 0.35$ / $78.12 \pm 0.76$ |
| `resnet` (ResNet-18 (GN)) | `same_real_global` | Equal-Total ($P/5$) | — | — | — | — | — | — |
| `vit` (ViT-Tiny) | `plain` | Total=Frame | $60.19 \pm 0.15$ / $26.11 \pm 0.26$ | $66.54 \pm 0.26$ / $33.93 \pm 0.65$ | $70.34 \pm 0.31$ / $38.11 \pm 0.61$ | $71.31 \pm 0.14$ / $40.07 \pm 0.77$ | $71.02 \pm 0.16$ / $39.39 \pm 0.49$ | $70.62 \pm 0.30$ / $39.35 \pm 0.68$ |
| `vit` (ViT-Tiny) | `same_real_spatial` | Per-Frame | $68.47 \pm 0.33$ / $40.55 \pm 0.72$ | $80.75 \pm 0.28$ / $58.31 \pm 0.51$ | $90.87 \pm 0.34$ / $78.87 \pm 0.99$ | $95.34 \pm 0.27$ / $88.55 \pm 0.61$ | $96.99 \pm 0.12$ / $92.91 \pm 0.24$ | $97.78 \pm 0.12$ / $94.97 \pm 0.25$ |
| `vit` (ViT-Tiny) | `same_real_spatial` | Equal-Total ($P/5$) | $43.06 \pm 0.44$ / $23.55 \pm 0.38$ | $60.44 \pm 0.31$ / $34.70 \pm 0.64$ | $76.75 \pm 0.32$ / $50.63 \pm 0.87$ | $87.55 \pm 0.33$ / $71.25 \pm 1.13$ | $93.86 \pm 0.31$ / $86.13 \pm 0.28$ | $97.82 \pm 0.14$ / $94.96 \pm 0.47$ |
| `vit` (ViT-Tiny) | `same_real_global` | Per-Frame | — | — | — | — | — | $86.51 \pm 0.38$ / $68.48 \pm 0.65$ |
| `vit` (ViT-Tiny) | `same_real_global` | Equal-Total ($P/5$) | — | — | — | — | — | — |
| `fno` (FNO-2D) | `plain` | Total=Frame | $58.94 \pm 0.18$ / $27.12 \pm 0.19$ | $67.17 \pm 0.30$ / $34.65 \pm 0.40$ | $71.14 \pm 0.23$ / $38.67 \pm 0.34$ | $72.00 \pm 0.31$ / $41.21 \pm 0.93$ | $72.47 \pm 0.13$ / $41.43 \pm 0.47$ | $72.52 \pm 0.06$ / $41.82 \pm 0.12$ |
| `fno` (FNO-2D) | `same_real_spatial` | Per-Frame | $69.93 \pm 0.25$ / $42.87 \pm 0.25$ | $83.54 \pm 0.22$ / $62.91 \pm 0.47$ | $93.79 \pm 0.15$ / $85.95 \pm 0.24$ | $98.12 \pm 0.05$ / $94.37 \pm 0.18$ | $99.07 \pm 0.09$ / $97.67 \pm 0.23$ | $99.48 \pm 0.06$ / $98.68 \pm 0.07$ |
| `fno` (FNO-2D) | `same_real_spatial` | Equal-Total ($P/5$) | $43.15 \pm 0.14$ / $23.53 \pm 0.43$ | $60.89 \pm 0.18$ / $35.29 \pm 0.49$ | $79.13 \pm 0.23$ / $54.88 \pm 0.71$ | $90.60 \pm 0.15$ / $77.19 \pm 0.48$ | $96.85 \pm 0.02$ / $91.25 \pm 0.37$ | $99.49 \pm 0.06$ / $98.71 \pm 0.13$ |
| `fno` (FNO-2D) | `same_real_global` | Per-Frame | — | — | — | — | — | $87.04 \pm 0.14$ / $69.33 \pm 0.48$ |
| `fno` (FNO-2D) | `same_real_global` | Equal-Total ($P/5$) | — | — | — | — | — | — |
| `vmamba` (VMamba) | `plain` | Total=Frame | $56.83 \pm 0.50$ / $24.57 \pm 0.80$ | $65.14 \pm 0.41$ / $32.40 \pm 0.38$ | $69.04 \pm 0.34$ / $36.81 \pm 0.67$ | $70.35 \pm 0.26$ / $38.89 \pm 0.67$ | $70.00 \pm 0.66$ / $38.57 \pm 1.43$ | $69.08 \pm 0.38$ / $37.38 \pm 0.90$ |
| `vmamba` (VMamba) | `same_real_spatial` | Per-Frame | $65.61 \pm 0.81$ / $39.42 \pm 0.61$ | $78.91 \pm 0.26$ / $56.37 \pm 0.34$ | $88.55 \pm 0.41$ / $73.54 \pm 0.42$ | $93.29 \pm 0.23$ / $84.00 \pm 1.03$ | $95.64 \pm 0.16$ / $89.45 \pm 0.69$ | $96.23 \pm 0.51$ / $91.59 \pm 1.10$ |
| `vmamba` (VMamba) | `same_real_spatial` | Equal-Total ($P/5$) | $6.67 \pm 0.00$ / $6.67 \pm 0.00$ | $55.30 \pm 0.41$ / $32.21 \pm 0.80$ | $74.77 \pm 0.26$ / $48.87 \pm 0.51$ | $85.50 \pm 0.14$ / $67.23 \pm 0.89$ | $91.62 \pm 0.19$ / $81.18 \pm 0.76$ | $96.37 \pm 0.37$ / $91.80 \pm 0.79$ |
| `vmamba` (VMamba) | `same_real_global` | Per-Frame | — | — | — | — | — | $85.96 \pm 0.23$ / $68.96 \pm 0.12$ |
| `vmamba` (VMamba) | `same_real_global` | Equal-Total ($P/5$) | — | — | — | — | — | — |
---

## 7. Complete Codebase Catalog: All 11 Backbones & Conditioning Options [Codebase Reference]

A full scan of `csc/models/backbones/`, `csc/models/conditioning/`, `csc/models/layers/modulation.py`, and `csc/configs/model.py` reveals **11 registered model backbones** and a multi-axis conditioning taxonomy controlled by `ConditioningConfig`.

### 7.1 All 11 Registered Backbones & Their Supported Conditioning Mechanisms

| Registry Name & Config Class | Source File | Architectural Family | Supported Conditioning Mechanisms (`config.supports`) | Stage-Selective Modulation (`ConditioningConfig.stages`) |
| :--- | :--- | :--- | :--- | :--- |
| **`cnn`** (`CNNConfig`) | `csc/models/backbones/cnn.py` | Multi-stage 2D ConvNet with GroupNorm & $2\times 2$ max-pooling | `none`, `film`, `oracle_cn2`, `bn_adapt`, `hypernet_lora`, `channel_concat` | **Yes (`len(channels)` sites):** Applies `FiLM` between GroupNorm and ReLU inside each selected `ConvBlock` (`0..S-1`). |
| **`resnet18_gn`** (`ResNetConfig`) | `csc/models/backbones/resnet.py` | Residual network with $3\times 3$ stem, GroupNorm, and zero-init residual blocks | `none`, `film`, `oracle_cn2`, `bn_adapt`, `hypernet_lora`, `channel_concat` | **Yes (`len(channels)` sites):** Applies `FiLM` on the final `BasicBlock` residual branch of each selected stage (`0..S-1`). |
| **`convnext`** (`ConvNeXtConfig`) | `csc/models/backbones/convnext.py` | Modern ConvNet with $7\times 7$ depthwise convs, inverted bottlenecks, and LayerScale | `none`, `film`, `oracle_cn2`, `bn_adapt`, `hypernet_lora`, `channel_concat` | **Yes (`len(channels)` sites):** Applies `FiLM` on the output of the last `ConvNeXtBlock` of each selected stage (`0..S-1`). |
| **`shufflenet`** (`ShuffleNetV2Config`) | `csc/models/backbones/shufflenet.py` | Lightweight depthwise-separable ConvNet with channel split & channel shuffle | `none`, `film`, `oracle_cn2`, `bn_adapt`, `hypernet_lora`, `channel_concat` | **Yes (`1 + len(stage_features)` sites):** Site `0` modulates after the stem; sites `1..S` modulate after each ShuffleNet stage. |
| **`fno`** (`FNO2DConfig`) | `csc/models/backbones/fno.py` | 2D Fourier Neural Operator with truncated spectral convolutions (`SpectralConv2d`) | `none`, `film`, `oracle_cn2`, `bn_adapt`, `hypernet_lora`, `channel_concat` | **Yes (`depth` sites):** Applies `FiLM` between GroupNorm and GELU inside each selected `FNOBlock2d` (`0..depth-1`). |
| **`mixer`** (`MixerConfig`) | `csc/models/backbones/mixer.py` | All-MLP architecture alternating token-mixing and channel-mixing MLPs | `none`, `film`, `oracle_cn2`, `bn_adapt`, `hypernet_lora`, `channel_concat` | **Yes (`depth` sites):** Applies `FiLM` after the channel-mixing MLP residual in each selected `MixerBlock` (`0..depth-1`). |
| **`vit`** (`ViTConfig`) | `csc/models/backbones/vit.py` | Vision Transformer with `cartesian` or `logpolar` patches, register tokens, and 4 positional encodings | **All 11 transformer mechanisms:** `none`, `adaln`, `adaln_zero`, `xattn`, `xattn_rope`, `token_concat`, `token_concat_resampled`, `oracle_cn2`, `bn_adapt`, `hypernet_lora`, `channel_concat` | **Yes (`depth` sites):** Applies `AdaLN` or `AdaLN-Zero` inside each selected `TransformerBlock` (`0..depth-1`); `xattn` / `xattn_rope` applies every `xattn_every` blocks. |
| **`swin`** (`SwinConfig`) | `csc/models/backbones/swin.py` | Hierarchical Vision Transformer with shifted local window attention & `PatchMerging` | `none`, `adaln`, `adaln_zero`, `oracle_cn2`, `bn_adapt`, `hypernet_lora`, `channel_concat` | **Yes (`len(blocks_per_stage)` sites):** Applies `AdaLN` or `AdaLN-Zero` across all `SwinBlock`s within each selected hierarchical stage (`0..S-1`). |
| **`funnel_vit`** (`FunnelViTConfig`) | `csc/models/backbones/funnel_vit.py` | Hierarchical Transformer that progressively pools query token grids (`PooledQueryBlock`) | `none`, `adaln`, `adaln_zero`, `oracle_cn2`, `bn_adapt`, `hypernet_lora`, `channel_concat` | **Yes (`len(blocks_per_stage)` sites):** Applies `AdaLN` or `AdaLN-Zero` to selected funnel stages and transitions (`0..S-1`). |
| **`vmamba`** (`VMambaConfig`) | `csc/models/backbones/vmamba.py` | 2D Vision Mamba (S6) with 4-way cross-scan parallel associative scan (`SelectiveScan2d`) | `none`, `adaln_zero`, `film`, `oracle_cn2`, `bn_adapt`, `hypernet_lora`, `channel_concat` | **Yes (`depth` sites):** Applies `AdaLN-Zero` or `FiLM` inside each selected `VMambaBlock` (`0..depth-1`). |
| **`modal_projection`** (`ModalProjectionConfig`) | `csc/models/backbones/modal_projection.py` | Physics-informed analytic Laguerre-Gaussian mode intensity basis projection with Gram-matrix whitening | `none`, `film`, `oracle_cn2`, `bn_adapt`, `hypernet_lora` | Single modulation site (`FiLM` / `ConditionalLoRA` on the $2M$-dimensional whitened modal overlap vector before the MLP trunk). |

### 7.2 Complete Taxonomy of Conditioning Options (`ConditioningConfig` in `csc/configs/model.py`)

1. **Conditioning Mechanisms (`mechanism`, 12 options):**
   - **`"none"`**: Unconditional baseline (`plain`).
   - **`"film"`**: Feature-wise Linear Modulation $(1 + \gamma(z)) \odot h + \beta(z)$ generated from a pooled reference code $z \in \mathbb{R}^D$, zero-initialized (`init_scale=0.0`) or near-zero initialized (`init_scale=0.02`) so step 0 is the identity.
   - **`"adaln"`**: Adaptive LayerNorm $\text{LN}(h) \odot (1 + \gamma(z)) + \beta(z)$ without residual gating.
   - **`"adaln_zero"`**: DiT-style Adaptive LayerNorm-Zero producing 6 modulation vectors $(\gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2)$ with zero-initialized residual gates $\alpha_1, \alpha_2$.
   - **`"xattn"`**: Cross-attention sublayers inserted every `xattn_every` blocks in `ViT`, where target image tokens query the unpooled reference patch tokens.
   - **`"xattn_rope"`**: Cross-attention equipped with **2D Axial Rotary Position Embeddings (`csc/models/layers/rope2d.py`)**, rotating query and key tokens by their $(y, x)$ grid coordinates so cross-attention is explicitly biased toward matching spatial locations.
   - **`"token_concat"`**: Prepends all $K \times N_{\text{patches}}$ reference tokens (with learned modality + pilot character embeddings) directly to the target token sequence for joint self-attention.
   - **`"token_concat_resampled"`**: Compresses the $K \times N_{\text{patches}}$ reference tokens into $M=16$ fixed latent summaries via a permutation-invariant **`PerceiverResampler`** (`csc/models/conditioning/resampler.py`) before concatenation, decoupling backbone attention cost from $K$.
   - **`"channel_concat"`**: Stacks the $K$ reference images directly onto the input image along the channel axis $(B, H, W, 1 + K \cdot C)$, preserving exact pixel-to-pixel $(x, y)$ alignment from the very first layer.
   - **`"hypernet_lora"`**: **`ConditionalLoRA`** (`csc/models/conditioning/hypernet.py`), applying a low-rank off-diagonal update $h + \frac{1}{r} B((1 + g(z)) \odot (A h))$ to the pooled feature vector immediately prior to the classification head.
   - **`"oracle_cn2"`**: Scalar MLP (`OracleCn2Encoder`) encoding the ground-truth $\log_{10} C_n^2$ turbulence strength into $z \in \mathbb{R}^D$ to drive `FiLM` / `AdaLN-Zero` (statistical channel ceiling control).
   - **`"bn_adapt"`**: Parameter-free renormalization of the input image using the mean and standard deviation computed over its $K$ reference pilot images.

2. **Stage-Selective Modulation (`ConditioningConfig.stages`):**
   - `stages: tuple[int, ...] | None = None` controls **which stages or blocks** receive `FiLM`, `AdaLN`, or `AdaLN-Zero` modulation via `ConditioningConfig.resolve_stages(num_stages)`:
     - `stages=None`: Injects modulation at **all** stages/blocks (`0, 1, ..., S-1`).
     - `stages=(0,)`: Injects modulation at the **first / earliest** stage only.
     - `stages=(mid,)`: Injects modulation at the **middle** stage only.
     - `stages=(-1,)`: Injects modulation at the **final / deepest** stage only (negative indices count backward from `num_stages`).

3. **Reference Set Encoders (`ConditioningConfig.encoder`):**
   - **`"cnn_deepsets"`**: `CNNSetEncoder(..., pooling="deepsets")` — 3-stage ConvNet per pilot followed by permutation-invariant masked `[mean, max, std]` moment concatenation and linear projection to `embed_dim`.
   - **`"cnn_mean"`**: `CNNSetEncoder(..., pooling="mean")` — 3-stage ConvNet per pilot followed by masked mean pooling over $K$.
   - **`"lct"`**: **`LightweightConditioningTransformer`** (`csc/models/conditioning/lct.py`) — shallow Pre-LN Transformer (`patch_size=10, dim=32, depth=2, num_heads=4`) that prepends a learned pilot character token to each pilot's patch sequence before DeepSets moment pooling across $K$.
   - **`"fct"`**: **`FunnelConditioningTransformer`** (`csc/models/conditioning/fct.py`) — hierarchical multi-scale Transformer (`patch_size=5` $\to$ 100 fine tokens $\to$ $2\times 2$ funnel query pooling $\to$ 25 meso-scale tokens) with DeepSets pooling across $K$.

4. **Reference Scopes (`ConditioningConfig.scope`) & Pilot Identity Fusion (`ConditioningConfig.pilot_char_type`):**
   - **`scope`**: `"same_realization"` (pilots from the exact same atmospheric phase screen), `"same_cn2"` (pilots from a different random realization at the same $C_n^2$), `"global"` (any realization), `"shuffled"` (permuted control).
   - **`pilot_char_type`**: `"index"` (learned `nnx.Embed` of the transmitted pilot mode/symbol index fused before set pooling), `"coeffs"` (`nnx.Linear` projection of the continuous modal coefficient vector), or `"none"` (unlabeled pilot intensities).

---

## Legacy (Aliased Data — Uniform 500x500 `study50_pilots`)

> [!WARNING]
> **Legacy Aliased Results (`data/v2/study50_pilots/manifest.json`):** Every section below (Sections 1–6, 8, 9, and 12) was computed on the original uniform $500 \times 500$ ($\Delta x = 0.10\text{ mm}$) dataset prior to the two-grid dealiasing fix (`study50_pilots_hrmix`). At $C_n^2 \ge 2.5 \times 10^{-8}\text{ m}^{-2/3}$, transverse-grid aliasing creates a non-monotonic speckle-averaging rebound (unconditioned `plain` strong-turbulence accuracy $\approx 68\text{--}74\%$ instead of $32\text{--}39\%$). Do **not** cite these numbers for the dealiased manuscript; they are retained solely for historical traceability (including Section 8's 6-LR sweep behind `configs/sweeps/best_lrs.json`).

---

## 1. Executive Summary & Answers to Core Questions [Legacy — Aliased 500×500]

### Q1: Does pilot conditioning improve performance over an unconditioned (`plain`) model, even when tuning the learning rate and training to 10,000 steps?
**Yes — decisively across all 10 evaluated neural architectures (`cnn`, `resnet`, `fno`, `convnext`, `shufflenet`, `mixer`, `vit`, `swin`, `funnel_vit`, `vmamba`), all 5 random seeds (`seed = 0, 1, 2, 3, 4`), all 6 learning rates (`1e-4` to `1e-2`), and at full 10,000-step convergence (`warmup_steps = 500` + cosine decay).**
- Training for **10,000 steps** (`warmup_steps = 500` + cosine decay, $N=5$ seeds, selecting the best learning rate $\eta \in \{10^{-4}, 3\times 10^{-4}, 10^{-3}, 3\times 10^{-3}, 5\times 10^{-3}, 10^{-2}\}$ per backbone and arm) brings every unconditioned (`plain`) architecture into a tight, well-converged band of **$\mathbf{78.42\%\text{--}84.59\%}$** (up from $50.8\%\text{--}82.5\%$ at 2k steps), **and simultaneously boosts both global (`FiLM`/`AdaLN-Zero`, $\mathbf{91.10\%\text{--}95.06\%}$ from scratch; $\mathbf{93.14\%\text{--}95.58\%}$ with 10k `warm_finetune`) and spatial (`channel_concat`, $\mathbf{97.09\%\text{--}99.81\%}$ from scratch; $\mathbf{98.66\%\text{--}99.81\%}$ with 10k `warm_finetune`) pilot conditioning**:
  - **`resnet` (`resnet18_gn`, 10k steps, $N=5$)**: `plain` $82.15 \pm 1.73\%$ (`lr=1e-2`) $\to$ `FiLM` $95.06 \pm 0.76\%$ (`lr=3e-3`) $\to$ `Spatial` **$99.81 \pm 0.03\%$** (`lr=1e-2` / `3e-3`; **$+17.66\text{ pp}$** overall; **$+28.36\text{ pp}$** in strong turbulence, reaching **$99.59 \pm 0.05\%$** at `1e-2` and **$99.61 \pm 0.09\%$** at `3e-3`)
  - **`fno` (`FNO-2D`, 10k steps, $N=5$)**: `plain` $84.59 \pm 0.21\%$ (`lr=3e-4`) $\to$ `FiLM` $93.98 \pm 0.17\%$ (`lr=3e-4`) $\to$ `Spatial` **$99.61 \pm 0.07\%$** (`lr=5e-3`; **$+15.03\text{ pp}$** overall; **$+25.40\text{ pp}$** in strong turbulence, reaching **$99.22 \pm 0.16\%$**)
  - **`shufflenet` (`ShuffleNet-V2`, 10k steps, $N=5$)**: `plain` $82.31 \pm 0.57\%$ (`lr=3e-3`) $\to$ `FiLM` $94.97 \pm 0.31\%$ (`lr=3e-3` from scratch; **$95.58 \pm 0.06\%$** `warm_finetune`) $\to$ `Spatial` **$99.57 \pm 0.03\%$** (`lr=5e-3`; **$+17.26\text{ pp}$** overall; **$+27.88\text{ pp}$** in strong turbulence, reaching **$99.33 \pm 0.06\%$**)
  - **`cnn` (`CNN-3`, 10k steps, $N=5$)**: `plain` $82.45 \pm 0.35\%$ (`lr=1e-2`) $\to$ `FiLM` $93.68 \pm 0.33\%$ (`lr=1e-3` from scratch; **$94.51 \pm 0.33\%$** `warm_finetune`) $\to$ `Spatial` **$99.50 \pm 0.08\%$** (`lr=5e-3`; **$+17.05\text{ pp}$** overall; **$+26.90\text{ pp}$** in strong turbulence, reaching **$99.07 \pm 0.25\%$**)
  - **`convnext` (`ConvNeXt-Femto`, 10k steps, $N=5$)**: `plain` $81.30 \pm 0.33\%$ (`lr=1e-2`) $\to$ `FiLM` $93.01 \pm 0.50\%$ (`lr=5e-3`) $\to$ `Spatial` **$99.46 \pm 0.07\%$** (`lr=5e-3`; **$+18.16\text{ pp}$** overall; **$+27.23\text{ pp}$** in strong turbulence, reaching **$99.09 \pm 0.12\%$**)
  - **`mixer` (`MLP-Mixer`, 10k steps, $N=5$)**: `plain` $81.23 \pm 0.43\%$ (`lr=5e-3`) $\to$ `FiLM` $94.25 \pm 0.29\%$ (`lr=3e-3`) $\to$ `Spatial` **$98.61 \pm 0.17\%$** (`lr=1e-3` from scratch; **$99.05 \pm 0.06\%$** `warm_finetune`, **$+17.82\text{ pp}$** overall; **$+28.20\text{ pp}$** in strong turbulence, reaching **$98.59 \pm 0.16\%$**)
  - **`swin` (`Swin-Tiny`, 10k steps, $N=5$)**: `plain` $79.19 \pm 0.29\%$ (`lr=1e-3`) $\to$ `AdaLN-Zero` $93.86 \pm 0.47\%$ (`lr=1e-3` from scratch; **$94.53 \pm 0.15\%$** `warm_finetune`) $\to$ `Spatial` **$97.09 \pm 0.56\%$** (`lr=3e-4` from scratch; **$98.94 \pm 0.08\%$** `warm_finetune`, **$+19.75\text{ pp}$** overall; **$+28.79\text{ pp}$** in strong turbulence, reaching **$98.45 \pm 0.13\%$**)
  - **`funnel_vit` (`Funnel-ViT`, 10k steps, $N=5$)**: `plain` $79.86 \pm 0.27\%$ (`lr=1e-3`) $\to$ `AdaLN-Zero` $92.77 \pm 0.52\%$ (`lr=1e-3` from scratch; **$94.32 \pm 0.08\%$** `warm_finetune`) $\to$ `Spatial` **$98.02 \pm 0.34\%$** (`lr=3e-4` from scratch; **$98.78 \pm 0.13\%$** `warm_finetune`, **$+18.93\text{ pp}$** overall; **$+27.87\text{ pp}$** in strong turbulence, reaching **$97.98 \pm 0.22\%$**)
  - **`vit` (`ViT-Tiny`, 10k steps, $N=5$)**: `plain` $79.37 \pm 0.29\%$ (`lr=3e-4`) $\to$ `AdaLN-Zero` $92.72 \pm 0.56\%$ (`lr=1e-3` from scratch; **$93.99 \pm 0.36\%$** `warm_finetune`) $\to$ `Spatial` **$98.05 \pm 0.22\%$** (`lr=3e-4` from scratch; **$98.66 \pm 0.17\%$** `warm_finetune`, **$+19.29\text{ pp}$** overall; **$+27.80\text{ pp}$** in strong turbulence, reaching **$97.99 \pm 0.19\%$**)
  - **`vmamba` (`VMamba 2D-S6`, 10k steps, $N=5$)**: `plain` $78.42 \pm 0.78\%$ (`lr=5e-3`) $\to$ `AdaLN-Zero` $91.10 \pm 1.02\%$ (`lr=3e-3` from scratch; **$93.14 \pm 0.33\%$** `warm_finetune`) $\to$ `Spatial` **$97.89 \pm 0.42\%$** (`lr=5e-3` from scratch; **$98.66 \pm 0.06\%$** `warm_finetune`, **$+20.24\text{ pp}$** overall; **$+30.67\text{ pp}$** in strong turbulence, reaching **$98.23 \pm 0.06\%$**)

#### Hero Summary Figures: Best Unconditioned (`plain`) vs. Best Pilot Conditioning Across All 10 Backbones (10,000-Step Converged, $N = 5$ Seeds)
- **2-Curve Master Grid (`2x5`, Best Plain vs. Best Conditioning):** [`figures/pilot_study/hero_best_plain_vs_best_cond_2x5.png`](file:///home/lzepedanunez_google_com/conditional_signal_classification/figures/pilot_study/hero_best_plain_vs_best_cond_2x5.png) ([PDF](file:///home/lzepedanunez_google_com/conditional_signal_classification/figures/pilot_study/hero_best_plain_vs_best_cond_2x5.pdf))
- **3-Curve Master Grid (`2x5`, Best Plain vs. Best Global `FiLM`/`AdaLN-Zero` vs. Best Spatial Conditioning):** [`figures/pilot_study/hero_best_plain_vs_cond_3curves_2x5.png`](file:///home/lzepedanunez_google_com/conditional_signal_classification/figures/pilot_study/hero_best_plain_vs_cond_3curves_2x5.png) ([PDF](file:///home/lzepedanunez_google_com/conditional_signal_classification/figures/pilot_study/hero_best_plain_vs_cond_3curves_2x5.pdf))
- **Tall Paper Format (`5x2`) & 8-Backbone Grid (`2x4`):** [`figures/pilot_study/hero_best_plain_vs_best_cond_5x2.png`](file:///home/lzepedanunez_google_com/conditional_signal_classification/figures/pilot_study/hero_best_plain_vs_best_cond_5x2.png) | [`figures/pilot_study/hero_best_plain_vs_best_cond_2x4.png`](file:///home/lzepedanunez_google_com/conditional_signal_classification/figures/pilot_study/hero_best_plain_vs_best_cond_2x4.png)
- **Generator Script:** [`scripts/plot_hero_master_grid.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/plot_hero_master_grid.py)

| Backbone | Best `plain` (10k Steps, Optimal $\eta$, $N=5$) | Best Global Modulation (`FiLM` / `AdaLN-Zero`, 10k Steps, $K=4$, $N=5$) | Best Pilot Conditioning (`Spatial Concat`, 10k Steps, $K=4$, $N=5$) | Net Gain ($\Delta$ All $C_n^2$) | Net Gain ($\Delta$ Strong $C_n^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`resnet` (ResNet-18)** | $82.15 \pm 1.73\%$ (`lr=1e-2`, 10k, $N=5$) | **$95.06 \pm 0.76\%$** (`lr=3e-3`, 10k, $N=5$) | **$99.81 \pm 0.03\%$** (`lr=1e-2` / `3e-3`, 10k, $N=5$) | **$+17.66\text{ pp}$** | **$+28.36\text{ pp}$** ($71.23\% \to 99.59\%$) |
| **`fno` (FNO-2D)** | $84.59 \pm 0.21\%$ (`lr=3e-4`, 10k, $N=5$) | **$93.98 \pm 0.17\%$** (`lr=3e-4`, 10k, $N=5$) | **$99.61 \pm 0.07\%$** (`lr=5e-3`, 10k, $N=5$) | **$+15.03\text{ pp}$** | **$+25.40\text{ pp}$** ($73.82\% \to 99.22\%$) |
| **`shufflenet` (ShuffleNet-V2)** | $82.31 \pm 0.57\%$ (`lr=3e-3`, 10k, $N=5$) | **$95.58 \pm 0.06\%$** (`Warm-FT` / $94.97\%$ `3e-3`, $N=5$) | **$99.57 \pm 0.03\%$** (`lr=5e-3`, 10k, $N=5$) | **$+17.26\text{ pp}$** | **$+27.88\text{ pp}$** ($71.45\% \to 99.33\%$) |
| **`cnn` (CNN-3)** | $82.45 \pm 0.35\%$ (`lr=1e-2`, 10k, $N=5$) | **$94.51 \pm 0.33\%$** (`Warm-FT` / $93.68\%$ `1e-3`, $N=5$) | **$99.50 \pm 0.08\%$** (`lr=5e-3`, 10k, $N=5$) | **$+17.05\text{ pp}$** | **$+26.90\text{ pp}$** ($72.17\% \to 99.07\%$) |
| **`convnext` (ConvNeXt-Femto)** | $81.30 \pm 0.33\%$ (`lr=1e-2`, 10k, $N=5$) | **$93.01 \pm 0.50\%$** (`lr=5e-3`, 10k, $N=5$) | **$99.46 \pm 0.07\%$** (`lr=5e-3`, 10k, $N=5$) | **$+18.16\text{ pp}$** | **$+27.23\text{ pp}$** ($71.86\% \to 99.09\%$) |
| **`mixer` (MLP-Mixer)** | $81.23 \pm 0.43\%$ (`lr=5e-3`, 10k, $N=5$) | **$94.25 \pm 0.29\%$** (`lr=3e-3`, 10k, $N=5$) | **$99.05 \pm 0.06\%$** (`Warm-FT` / $98.61\%$ `1e-3`, $N=5$) | **$+17.82\text{ pp}$** | **$+28.20\text{ pp}$** ($70.39\% \to 98.59\%$) |
| **`swin` (Swin-Tiny)** | $79.19 \pm 0.29\%$ (`lr=1e-3`, 10k, $N=5$) | **$94.53 \pm 0.15\%$** (`Warm-FT` / $93.86\%$ `1e-3`, $N=5$) | **$98.94 \pm 0.08\%$** (`Warm-FT` / $97.09\%$ `3e-4`, $N=5$) | **$+19.75\text{ pp}$** | **$+28.79\text{ pp}$** ($69.66\% \to 98.45\%$) |
| **`funnel_vit` (Funnel-ViT)** | $79.86 \pm 0.27\%$ (`lr=1e-3`, 10k, $N=5$) | **$94.32 \pm 0.08\%$** (`Warm-FT` / $92.77\%$ `1e-3`, $N=5$) | **$98.78 \pm 0.13\%$** (`Warm-FT` / $98.02\%$ `3e-4`, $N=5$) | **$+18.93\text{ pp}$** | **$+27.87\text{ pp}$** ($70.11\% \to 97.98\%$) |
| **`vit` (ViT-Tiny)** | $79.37 \pm 0.29\%$ (`lr=3e-4`, 10k, $N=5$) | **$93.99 \pm 0.36\%$** (`Warm-FT` / $92.72\%$ `1e-3`, $N=5$) | **$98.66 \pm 0.17\%$** (`Warm-FT` / $98.05\%$ `3e-4`, $N=5$) | **$+19.29\text{ pp}$** | **$+27.80\text{ pp}$** ($70.19\% \to 97.99\%$) |
| **`vmamba` (VMamba 2D-S6)** | $78.42 \pm 0.78\%$ (`lr=5e-3`, 10k, $N=5$) | **$93.14 \pm 0.33\%$** (`Warm-FT` / $91.10\%$ `3e-3`, $N=5$) | **$98.66 \pm 0.06\%$** (`Warm-FT` / $97.89\%$ `5e-3`, $N=5$) | **$+20.24\text{ pp}$** | **$+30.67\text{ pp}$** ($67.56\% \to 98.23\%$) |

### Q2: Which conditioning mechanism is best?
Across all 10 backbones (`seed = 0, 1, 2, 3, 4`), there is a strict, physically consistent ordering among `scope="same_realization"` mechanisms:
1. **`same_real_spatial` (`channel_concat`, spatially aligned pilots concatenated at the input stem)** is the **best mechanism on every single backbone** ($82.73\%\text{ to }99.13\%$ at 2k steps; **$97.09\%\text{ to }99.81\%$** from scratch at 10k steps; **$98.66\%\text{ to }99.81\%$** when including 10k `warm_finetune`; and **$15\text{ to }18\text{ pp}$ above classical non-learned pilot template/least-squares decoders**, see Section 9). Because the target symbol and the $K$ pilots traverse the **exact same instantaneous phase screen $\delta n(x, y, z)$**, preserving pixel-for-pixel $(x, y)$ alignment allows the network to jointly compare local distorted target and basis-pilot intensity patterns and resolve coherent multi-mode interference cross-terms.
2. **`same_real_global` (`FiLM` on CNN/ResNet/FNO/ConvNeXt/ShuffleNet/Mixer; `AdaLN-Zero` on ViT/Swin/FunnelViT/VMamba)** is the **second-best mechanism** ($66.54\%\text{ to }91.09\%$ at 2k steps; **$91.10\%\text{ to }95.06\%$** from scratch at 10k steps; **$93.01\%\text{ to }95.58\%$** with 10k `warm_finetune`), beating `plain` by **$+9.4\text{ to }+15.3\text{ pp}$** overall at 10k steps and also outperforming classical non-learned spatial template matching ($78.80\%$ z-scored / $89.49\%$ raw intensity). It injects a learned 128-D `CNNDeepSets` summary vector into every stage/block, though global spatial pooling inside the pilot encoder discards explicit pixel-level $(x,y)$ coordinates.
3. **`same_real_xattn_rope` ($77.20 \pm 1.28\%$ at 2k steps; **$86.76 \pm 0.59\%$** at 10k `warm_finetune` across $N=5$ seeds) & `same_real_token_concat` ($72.35 \pm 4.99\%$ at 2k steps) on `ViT`** rank third and fourth. Adding 2D Rotary Position Embeddings (`xattn_rope`) outperforms unconstrained token concatenation (`token_concat`) by **$+4.85\text{ pp}$** with **$3.9\times$ lower seed variance**, consistent with the hypothesis that explicit 2D spatial correspondence is beneficial when attending over reference tokens.
4. **`same_real_lora` (`hypernet_lora`, low-rank feature modulation before the classifier head)** ranks fifth ($62.53\%\text{ to }86.38\%$ from scratch at 2k steps; **$84.20\%\text{ to }90.00\%$** at 10k `warm_frozen` / `warm_finetune`). While it consistently improves over `plain`, applying a low-rank update only *after* global average pooling is less expressive than modulating intermediate spatial stages (`FiLM` / `AdaLN-Zero`).
5. **`same_real_bn_adapt` (0-parameter pilot mean/std input renormalization)** fails ($43.54\%\text{ to }82.21\%$, matching or underperforming `plain`), proving that the pilot advantage comes from spatial/modal channel estimation rather than scalar intensity normalization.

### Q3: What happens when we attach conditioning on top of a pre-trained `plain` model (`warm_frozen` vs. `warm_finetune` vs. `from_scratch`) at both 2,000 and 10,000 steps?
- **Regime A — Freeze Pre-Trained `plain` Backbone & Train Only Conditioning (`warm_frozen`, `freeze_backbone=True`, $N=5$ seeds across all 10 backbones at 10,000 steps, Table 3B):**
  - Even when starting from the fully converged **10,000-step `plain` (`lr=1e-3`) checkpoints** ($74.25\%\text{--}84.26\%$) with **100% of the `plain` backbone and classifier head frozen**, training **only** the `FiLM` / `AdaLN-Zero` modulation parameters (`same_real_global`) for 10,000 steps boosts test accuracy to **$\mathbf{86.62\%\text{--}93.33\%}$** across all 10 backbones (**$+7.33\text{ to }+13.86\text{ pp}$** overall and **$+13.90\text{ to }+22.66\text{ pp}$** in strong turbulence: `funnel_vit` $79.86\% \to \mathbf{93.33 \pm 0.30\%}$ [actually **beating** 10k `from_scratch` $92.77\%$!], `mixer` $80.88\% \to \mathbf{92.91 \pm 0.22\%}$, `swin` $79.19\% \to \mathbf{92.58 \pm 0.21\%}$, `shufflenet` $78.40\% \to \mathbf{92.26 \pm 0.22\%}$, `vit` $79.17\% \to \mathbf{92.08 \pm 0.38\%}$, `fno` $84.26\% \to \mathbf{91.59 \pm 0.96\%}$, `resnet` $80.29\% \to \mathbf{91.35 \pm 0.54\%}$, `cnn` $77.03\% \to \mathbf{89.97 \pm 0.94\%}$, `vmamba` $76.70\% \to \mathbf{87.83 \pm 0.63\%}$, `convnext` $74.25\% \to \mathbf{86.62 \pm 0.16\%}$).
  - For **`same_real_lora` (`hypernet_lora`)** at 10,000 steps, `warm_frozen` reaches **$\mathbf{84.20\%\text{--}90.00\%}$** across all 10 backbones and **matches or outperforms `warm_finetune` on 5 of 10 backbones** (`mixer`: **$90.00 \pm 0.71\%$** vs. $89.98 \pm 1.58\%$; `fno`: **$89.85 \pm 0.93\%$** vs. $84.19 \pm 0.94\%$; `cnn`: **$88.67 \pm 0.77\%$** vs. $86.55 \pm 7.74\%$; `resnet`: **$88.27 \pm 1.48\%$** vs. $82.38 \pm 5.87\%$; `vit`: **$87.65 \pm 1.92\%$** vs. $87.06 \pm 3.29\%$), demonstrating that freezing the pre-trained backbone acts as a strong regularizer for late hypernetwork LoRA modulation.
- **Regime B — Warm-Start from Pre-Trained `plain` & Fine-Tune All Parameters (`warm_finetune`, `freeze_backbone=False`, $N=5$ seeds across all 10 backbones at 10,000 steps, Table 3B):**
  - Warm-starting from the 10k-step `plain` (`lr=1e-3`) checkpoints and fine-tuning all weights jointly for 10,000 steps (`all_per_image_zscore_10k_warm_finetune`) **beats 10k `from_scratch` (`lr=1e-3`) on 8 of 10 backbones for `same_real_spatial` and 7 of 10 backbones for `same_real_global`**, pushing every single sequence/patch/token architecture above **$98.65\%$**:
    - **`same_real_spatial` (`10k_warm_finetune`)**: `mixer` **$99.05 \pm 0.06\%$** (vs. $98.61\%$ from scratch), `swin` **$98.94 \pm 0.08\%$** (vs. $97.08\%$ at `1e-3` / $97.09\%$ at `3e-4`, **$+1.85\text{ pp}$**), `funnel_vit` **$98.78 \pm 0.13\%$** (vs. $97.33\%$ at `1e-3` / $98.02\%$ at `3e-4`), `vit` **$98.66 \pm 0.17\%$** (vs. $97.26\%$ at `1e-3` / $98.05\%$ at `3e-4`), `vmamba` **$98.66 \pm 0.06\%$** (vs. $97.50\%$ at `1e-3` / $97.89\%$ at `5e-3`), `cnn` **$99.14 \pm 0.13\%$** (vs. $99.00\%$ at `1e-3`), `shufflenet` **$99.09 \pm 0.06\%$** (vs. $98.42\%$ at `1e-3`), `resnet` **$99.66 \pm 0.05\%$**.
    - **`same_real_global` (`10k_warm_finetune`)**: `shufflenet` **$95.58 \pm 0.06\%$** (new all-time high across all 10 backbones!), `swin` **$94.53 \pm 0.15\%$**, `cnn` **$94.51 \pm 0.33\%$**, `funnel_vit` **$94.32 \pm 0.08\%$**, `mixer` **$94.18 \pm 0.57\%$**, `vit` **$93.99 \pm 0.36\%$**, `vmamba` **$93.14 \pm 0.33\%$**, `convnext` **$92.66 \pm 0.36\%$** (**$+4.67\text{ pp}$** over `1e-3` from-scratch $87.99\%$).

### Q4: How does performance scale with the number of pilots $K \in \{1, 2, 3, 4\}$?
- Across $N=5$ seeds (`k_train="uniform"`), even **$K=1$ pilot** yields a solid improvement over `plain` (`fno`: $82.49\% \to 88.26\%$; `resnet`: $64.07\% \to 74.71\%$; `cnn`: $64.36\% \to 71.22\%$; `vit`: $68.61\% \to 74.70\%$).
- The **largest marginal jump occurs between $K=1$ and $K=2$ pilots** (`same_real_spatial`: **$+8.15\text{ pp}$** on `fno` to $96.41\%$, **$+15.44\text{ pp}$** on `resnet` to $90.15\%$, **$+14.74\text{ pp}$** on `cnn` to $81.70\%$, and **$+19.09\text{ pp}$** on `vit` to $84.66\%$). A plausible physical explanation is that a single Laguerre-Gaussian OAM ring mode has a central vortex null and an azimuthal symmetry that leaves local phase-gradient sign ambiguities, whereas two distinct basis modes ($\ell_1 \ne \ell_2$) provide complementary radial profiles and azimuthal phase gradients across the aperture.
- Performance continues to improve smoothly at **$K=3$ and $K=4$**, reaching **$98.06 \pm 0.11\%$** on `fno` with a single variable-$K$ model.

---

## 2. Multi-Seed Sweep Across All 10 Neural Backbones & Conditioning Mechanisms (2,000-Step Baseline Sweep) [Legacy — Aliased 500×500]

All runs below (`runs/pilot_study/all_per_image_zscore`, $N=5$ seeds `seed = 0, 1, 2, 3, 4` per cell, deduplicated by latest run per seed) use `peak_lr = 1e-3`, `batch_size = 64`, `num_steps = 2000`, `per_image_zscore` normalization, and $K=4$ basis pilots. *(See Section 8 for the full 10,000-step 5-seed sweeps.)*

### Table 2A: Overall Test Accuracy Across All 13 $C_n^2$ Levels (`test/all_cn2`, 9,750 Samples, Mean $\pm$ Std, $N = 5$ Seeds)

| Backbone | `plain` (`none`) | `same_real_bn_adapt` | `same_cn2_global` | `same_cn2_spatial` | `same_real_lora` (`hypernet_lora`) | `same_real_token_concat` | `same_real_xattn_rope` | `same_real_global` (`FiLM` / `AdaLN-Zero`) | `same_real_spatial` (`channel_concat`) | Gain (`spatial` vs. `plain`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cnn`** | $64.36 \pm 1.16\%$ | $58.05 \pm 1.26\%$ | $67.52 \pm 1.15\%$ | $70.97 \pm 0.46\%$ | $67.29 \pm 2.46\%$ | — | — | $79.02 \pm 1.30\%$ | **$90.50 \pm 0.78\%$** | **$+26.14\text{ pp}$** |
| **`resnet`** | $64.07 \pm 1.67\%$ | $53.89 \pm 2.23\%$ | $65.74 \pm 0.97\%$ | $74.54 \pm 0.31\%$ | $66.95 \pm 1.20\%$ | — | — | $77.63 \pm 2.87\%$ | **$97.49 \pm 0.45\%$** | **$+33.42\text{ pp}$** |
| **`fno`** | $82.49 \pm 0.22\%$ | $82.21 \pm 0.29\%$ | $83.37 \pm 0.47\%$ | $83.70 \pm 0.12\%$ | $86.38 \pm 1.74\%$ | — | — | $91.09 \pm 0.46\%$ | **$99.13 \pm 0.12\%$** | **$+16.64\text{ pp}$** |
| **`convnext`** | $50.77 \pm 1.04\%$ | — | $60.24 \pm 1.25\%$ | $71.12 \pm 0.80\%$ | $62.53 \pm 6.20\%$ | — | — | $66.54 \pm 2.29\%$ | **$88.60 \pm 0.94\%$** | **$+37.83\text{ pp}$** |
| **`shufflenet`** | $62.57 \pm 2.73\%$ | $62.45 \pm 2.41\%$ | $66.86 \pm 1.52\%$ | $67.84 \pm 1.05\%$ | $63.55 \pm 2.59\%$ | — | — | $80.55 \pm 0.87\%$ | **$85.13 \pm 1.39\%$** | **$+22.56\text{ pp}$** |
| **`mixer`** | $73.23 \pm 1.35\%$ | $68.81 \pm 1.00\%$ | $73.21 \pm 1.72\%$ | $72.75 \pm 0.87\%$ | $78.91 \pm 2.03\%$ | — | — | $83.15 \pm 1.82\%$ | **$94.53 \pm 0.48\%$** | **$+21.30\text{ pp}$** |
| **`swin`** | $66.97 \pm 0.82\%$ | — | $71.51 \pm 0.57\%$ | $69.81 \pm 1.31\%$ | $67.70 \pm 1.62\%$ | — | — | $82.33 \pm 0.59\%$ | **$90.00 \pm 1.43\%$** | **$+23.03\text{ pp}$** |
| **`vit`** | $68.61 \pm 1.59\%$ | $47.60 \pm 4.54\%$ | $72.59 \pm 1.33\%$ | $72.23 \pm 1.41\%$ | $73.90 \pm 4.45\%$ | $72.35 \pm 4.99\%$ | $77.20 \pm 1.28\%$ | $82.79 \pm 1.06\%$ | **$94.79 \pm 0.78\%$** | **$+26.18\text{ pp}$** |
| **`funnel_vit`** | $67.12 \pm 1.07\%$ | $43.54 \pm 4.73\%$ | $71.00 \pm 0.90\%$ | $71.32 \pm 0.97\%$ | $68.09 \pm 1.59\%$ | — | — | $82.38 \pm 1.14\%$ | **$93.81 \pm 1.03\%$** | **$+26.69\text{ pp}$** |
| **`vmamba`** | $55.32 \pm 5.02\%$ | $51.68 \pm 5.17\%$ | $60.74 \pm 1.66\%$ | $64.20 \pm 1.32\%$ | $63.35 \pm 2.43\%$ | — | — | $67.47 \pm 3.07\%$ | **$82.73 \pm 1.00\%$** | **$+27.41\text{ pp}$** |

*(Note: On `vit`, `same_cn2_xattn_rope` achieves $72.96 \pm 1.56\%$ overall and $65.67 \pm 1.51\%$ in strong turbulence across $N=5$ deduplicated seeds [$72.87 \pm 1.37\%$ / $65.64 \pm 1.39\%$ across all 8 run dirs], vs. $77.20 \pm 1.28\%$ overall and $74.82 \pm 0.78\%$ in strong turbulence for `same_real_xattn_rope` [$76.85 \pm 1.21\%$ / $74.45 \pm 1.32\%$ across all 8 run dirs].)*

### Table 2B: Strong-Turbulence Test Accuracy (Top 4 $C_n^2 \in \{6.0, 7.0, 7.5, 8.0\} \times 10^{-8}\text{ m}^{-2/3}$, 3,000 Samples, Mean $\pm$ Std, $N = 5$ Seeds)

| Backbone | `plain` (`none`) | `same_real_bn_adapt` | `same_cn2_global` | `same_cn2_spatial` | `same_real_lora` (`hypernet_lora`) | `same_real_token_concat` | `same_real_xattn_rope` | `same_real_global` (`FiLM` / `AdaLN-Zero`) | `same_real_spatial` (`channel_concat`) | Strong-Turb Gain (`spatial` vs. `plain`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cnn`** | $54.48 \pm 1.83\%$ | $45.85 \pm 2.21\%$ | $59.99 \pm 1.41\%$ | $61.35 \pm 0.35\%$ | $58.30 \pm 2.89\%$ | — | — | $75.21 \pm 1.98\%$ | **$89.09 \pm 1.02\%$** | **$+34.61\text{ pp}$** |
| **`resnet`** | $54.99 \pm 2.40\%$ | $48.21 \pm 1.81\%$ | $57.49 \pm 2.01\%$ | $65.90 \pm 0.43\%$ | $59.87 \pm 1.09\%$ | — | — | $76.89 \pm 4.95\%$ | **$96.14 \pm 0.84\%$** | **$+41.15\text{ pp}$** |
| **`fno`** | $70.97 \pm 0.24\%$ | $70.53 \pm 0.38\%$ | $71.39 \pm 1.35\%$ | $72.71 \pm 0.29\%$ | $78.85 \pm 2.48\%$ | — | — | $85.48 \pm 0.64\%$ | **$98.33 \pm 0.26\%$** | **$+27.36\text{ pp}$** |
| **`convnext`** | $54.39 \pm 1.33\%$ | — | $54.73 \pm 1.52\%$ | $64.23 \pm 0.74\%$ | $61.17 \pm 3.67\%$ | — | — | $66.67 \pm 3.08\%$ | **$88.28 \pm 1.10\%$** | **$+33.89\text{ pp}$** |
| **`shufflenet`** | $51.94 \pm 2.14\%$ | $51.92 \pm 2.44\%$ | $58.63 \pm 2.55\%$ | $61.45 \pm 1.30\%$ | $52.01 \pm 3.22\%$ | — | — | $79.67 \pm 0.80\%$ | **$85.74 \pm 1.82\%$** | **$+33.80\text{ pp}$** |
| **`mixer`** | $64.08 \pm 1.60\%$ | $62.63 \pm 0.37\%$ | $65.44 \pm 0.79\%$ | $65.65 \pm 0.60\%$ | $73.72 \pm 3.42\%$ | — | — | $82.03 \pm 0.56\%$ | **$94.41 \pm 0.43\%$** | **$+30.33\text{ pp}$** |
| **`swin`** | $59.93 \pm 0.88\%$ | — | $64.05 \pm 1.12\%$ | $63.03 \pm 0.77\%$ | $60.43 \pm 1.63\%$ | — | — | $81.33 \pm 1.36\%$ | **$89.93 \pm 1.03\%$** | **$+30.00\text{ pp}$** |
| **`vit`** | $60.05 \pm 0.57\%$ | $46.85 \pm 2.27\%$ | $63.23 \pm 1.84\%$ | $63.97 \pm 0.83\%$ | $68.45 \pm 6.25\%$ | $74.19 \pm 3.77\%$ | $74.82 \pm 0.78\%$ | $78.99 \pm 1.71\%$ | **$94.77 \pm 0.68\%$** | **$+34.72\text{ pp}$** |
| **`funnel_vit`** | $60.05 \pm 0.81\%$ | $45.89 \pm 4.20\%$ | $63.52 \pm 2.02\%$ | $64.56 \pm 0.85\%$ | $60.58 \pm 1.73\%$ | — | — | $79.93 \pm 1.10\%$ | **$93.51 \pm 0.77\%$** | **$+33.46\text{ pp}$** |
| **`vmamba`** | $50.17 \pm 2.42\%$ | $47.73 \pm 2.76\%$ | $55.11 \pm 2.17\%$ | $59.45 \pm 0.75\%$ | $60.73 \pm 3.74\%$ | — | — | $68.25 \pm 1.93\%$ | **$83.63 \pm 0.76\%$** | **$+33.46\text{ pp}$** |

---

## 3. Pre-Trained `plain` Warm-Start Experiment (`from_scratch` vs. `warm_frozen` vs. `warm_finetune`, $N = 5$ Seeds) [Legacy — Aliased 500×500]

To test whether conditioning can be added on top of an already-trained unconditional (`plain`) network, we took the 5 pre-trained `plain` `best` checkpoints (`seed = 0, 1, 2, 3, 4`) and trained conditional models on top under two regimes — both at **2,000 steps** (`runs/pilot_study/all_per_image_zscore_warm_frozen` and `runs/pilot_study/all_per_image_zscore_warm_finetune`, 130 runs across 4 backbones, **Table 3A**) and at **10,000 steps** (`runs/pilot_study/all_per_image_zscore_10k_warm_frozen` and `runs/pilot_study/all_per_image_zscore_10k_warm_finetune`, **310 / 310 runs across all 10 backbones**, **Table 3B**):
1. **`from_scratch`**: Standard joint training of backbone + conditioning from random initialization.
2. **`warm_frozen` (`pretrained_checkpoint=<plain_best>`, `freeze_backbone=True`)**: Load the pre-trained `plain` weights, **freeze all backbone stages and the classification head**, and train **only** the newly attached conditioning parameters (for `channel_concat`, only the multi-channel input stem/lift/patch projection is trained while all deeper stages and head remain frozen).
3. **`warm_finetune` (`pretrained_checkpoint=<plain_best>`, `freeze_backbone=False`)**: Load the pre-trained `plain` weights with identity/near-identity conditioning initialization (`CheckpointManager.restore_named`) and fine-tune **all** parameters jointly.

### Table 3A: 2,000-Step 5-Seed Comparison of `from_scratch` vs. `warm_frozen` vs. `warm_finetune` ($K = 4$, $N = 5$ Seeds, 130 Runs)

| Backbone (`plain` Test Acc) | Conditioning Mechanism | Total Params | Frozen-Mode Trainable Params (%) | `from_scratch` All $C_n^2$ | `warm_frozen` (`freeze=True`) All $C_n^2$ | `warm_finetune` (`freeze=False`) All $C_n^2$ | `from_scratch` Strong $C_n^2$ | `warm_frozen` (`freeze=True`) Strong $C_n^2$ | `warm_finetune` (`freeze=False`) Strong $C_n^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cnn`**<br>*(All: $64.36 \pm 1.16\%$)*<br>*(Strong: $54.48 \pm 1.83\%$)* | `same_real_lora` (`hypernet_lora`) | 309,215 | 190,352 ($61.6\%$) | $67.29 \pm 2.46\%$ | $73.31 \pm 1.15\%$ | **$75.44 \pm 3.75\%$** | $58.30 \pm 2.89\%$ | **$70.17 \pm 1.83\%$** | $68.89 \pm 5.10\%$ |
| **`cnn`** | `same_real_global` (`FiLM`) | 360,847 | 241,984 ($67.1\%$) | $79.02 \pm 1.30\%$ | $76.18 \pm 1.09\%$ | **$83.70 \pm 1.16\%$** | $75.21 \pm 1.98\%$ | $72.78 \pm 1.35\%$ | **$80.07 \pm 0.93\%$** |
| **`cnn`** | `same_real_spatial` (`channel_concat`) | 120,015 | 1,536 ($1.3\%$) | $90.50 \pm 0.78\%$ | $76.11 \pm 0.73\%$ | **$92.95 \pm 0.85\%$** | $89.09 \pm 1.02\%$ | $72.73 \pm 1.51\%$ | **$90.65 \pm 1.11\%$** |
| **`resnet`**<br>*(All: $64.07 \pm 1.67\%$)*<br>*(Strong: $54.99 \pm 2.40\%$)* | `same_real_lora` (`hypernet_lora`) | 2,973,343 | 194,448 ($6.5\%$) | $66.95 \pm 1.20\%$ | $69.38 \pm 3.16\%$ | **$69.97 \pm 1.06\%$** | $59.87 \pm 1.09\%$ | **$66.02 \pm 6.33\%$** | $63.05 \pm 0.98\%$ |
| **`resnet`** | `same_real_global` (`FiLM`) | 3,078,671 | 299,776 ($9.7\%$) | $77.63 \pm 2.87\%$ | $73.25 \pm 0.78\%$ | **$86.11 \pm 1.63\%$** | $76.89 \pm 4.95\%$ | $75.75 \pm 2.62\%$ | **$84.99 \pm 0.88\%$** |
| **`resnet`** | `same_real_spatial` (`channel_concat`) | 2,781,199 | 2,944 ($0.1\%$) | **$97.49 \pm 0.45\%$** | $77.11 \pm 1.43\%$ | $95.26 \pm 0.97\%$ | **$96.14 \pm 0.84\%$** | $77.97 \pm 2.57\%$ | $93.71 \pm 1.03\%$ |
| **`fno`**<br>*(All: $82.49 \pm 0.22\%$)*<br>*(Strong: $70.97 \pm 0.24\%$)* | `same_real_lora` (`hypernet_lora`) | 9,660,319 | 188,304 ($1.9\%$) | **$86.38 \pm 1.74\%$** | $86.18 \pm 1.88\%$ | $86.36 \pm 2.35\%$ | **$78.85 \pm 2.48\%$** | $77.52 \pm 3.48\%$ | $77.29 \pm 4.38\%$ |
| **`fno`** | `same_real_global` (`FiLM`) | 9,722,255 | 250,240 ($2.6\%$) | $91.09 \pm 0.46\%$ | $89.11 \pm 0.40\%$ | **$92.03 \pm 0.18\%$** | $85.48 \pm 0.64\%$ | $82.50 \pm 1.00\%$ | **$87.57 \pm 0.36\%$** |
| **`fno`** | `same_real_spatial` (`channel_concat`) | 9,472,271 | 2,363,968 ($25.0\%$) | **$99.13 \pm 0.12\%$** | $96.22 \pm 0.08\%$ | $97.52 \pm 0.10\%$ | **$98.33 \pm 0.26\%$** | $92.75 \pm 0.36\%$ | $95.91 \pm 0.28\%$ |
| **`vit`**<br>*(All: $68.61 \pm 1.59\%$)*<br>*(Strong: $60.05 \pm 0.57\%$)* | `same_real_lora` (`hypernet_lora`) | 2,870,623 | 192,400 ($6.7\%$) | $73.90 \pm 4.45\%$ | **$74.47 \pm 1.45\%$** | $74.07 \pm 2.02\%$ | $68.45 \pm 6.25\%$ | **$68.99 \pm 1.12\%$** | $64.25 \pm 3.31\%$ |
| **`vit`** | `same_real_xattn_rope` (`xattn_rope`) | 3,125,775 | 447,552 ($14.3\%$) | $77.03 \pm 1.37\%$ | $71.09 \pm 1.36\%$ | **$77.19 \pm 1.98\%$** | **$74.35 \pm 1.53\%$** | $64.85 \pm 2.53\%$ | $72.48 \pm 0.53\%$ |
| **`vit`** | `same_real_global` (`AdaLN-Zero`) | 3,749,455 | 1,075,840 ($28.7\%$) | $82.79 \pm 1.06\%$ | $81.01 \pm 0.47\%$ | **$84.59 \pm 0.64\%$** | $78.99 \pm 1.71\%$ | $78.09 \pm 0.59\%$ | **$80.93 \pm 1.63\%$** |
| **`vit`** | `same_real_spatial` (`channel_concat`) | 2,697,423 | 24,192 ($0.9\%$) | $94.79 \pm 0.78\%$ | $80.71 \pm 1.58\%$ | **$95.06 \pm 0.27\%$** | **$94.77 \pm 0.68\%$** | $80.05 \pm 0.41\%$ | $93.63 \pm 0.16\%$ |

### Table 3B: 10,000-Step 5-Seed Comparison of `from_scratch` vs. `warm_frozen` vs. `warm_finetune` Across All 10 Backbones (`peak_lr = 1e-3`, $K = 4$, $N = 5$ Seeds, 310/310 Warm-Start Runs)

| Backbone (`10k plain` at `1e-3`) | Conditioning Mechanism | `from_scratch` (10k `1e-3`) All $C_n^2$ | `warm_frozen` (`freeze=True`, 10k) All $C_n^2$ | `warm_finetune` (`freeze=False`, 10k) All $C_n^2$ | `from_scratch` (10k `1e-3`) Strong $C_n^2$ | `warm_frozen` (`freeze=True`, 10k) Strong $C_n^2$ | `warm_finetune` (`freeze=False`, 10k) Strong $C_n^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cnn`**<br>*(All: $77.03 \pm 0.58\%$)*<br>*(Strong: $63.56 \pm 0.60\%$)* | `same_real_lora` (`hypernet_lora`) | — | **$88.67 \pm 0.77\%$** | $86.55 \pm 7.74\%$ | — | **$83.24 \pm 1.60\%$** | $78.56 \pm 13.32\%$ |
| **`cnn`** | `same_real_global` (`FiLM`) | $93.68 \pm 0.33\%$ | $89.97 \pm 0.94\%$ | **$94.51 \pm 0.33\%$** | $90.81 \pm 0.59\%$ | $84.83 \pm 0.95\%$ | **$91.79 \pm 0.62\%$** |
| **`cnn`** | `same_real_spatial` (`channel_concat`) | $99.00 \pm 0.14\%$ | $92.25 \pm 0.20\%$ | **$99.14 \pm 0.13\%$** | $98.40 \pm 0.25\%$ | $88.35 \pm 0.48\%$ | **$98.65 \pm 0.16\%$** |
| **`resnet`**<br>*(All: $80.29 \pm 0.78\%$)*<br>*(Strong: $69.31 \pm 0.48\%$)* | `same_real_lora` (`hypernet_lora`) | — | **$88.27 \pm 1.48\%$** | $82.38 \pm 5.87\%$ | — | **$82.49 \pm 1.53\%$** | $72.49 \pm 9.40\%$ |
| **`resnet`** | `same_real_global` (`FiLM`) | **$94.85 \pm 0.33\%$** | $91.35 \pm 0.54\%$ | $92.17 \pm 2.97\%$ | **$91.73 \pm 0.47\%$** | $87.00 \pm 0.38\%$ | $87.65 \pm 4.25\%$ |
| **`resnet`** | `same_real_spatial` (`channel_concat`) | **$99.66 \pm 0.07\%$** | $96.11 \pm 0.46\%$ | **$99.66 \pm 0.05\%$** | **$99.45 \pm 0.20\%$** | $94.14 \pm 0.77\%$ | $99.43 \pm 0.10\%$ |
| **`fno`**<br>*(All: $84.26 \pm 0.42\%$)*<br>*(Strong: $73.17 \pm 1.00\%$)* | `same_real_lora` (`hypernet_lora`) | — | **$89.85 \pm 0.93\%$** | $84.19 \pm 0.94\%$ | — | **$83.91 \pm 1.83\%$** | $73.31 \pm 1.63\%$ |
| **`fno`** | `same_real_global` (`FiLM`) | **$93.60 \pm 0.32\%$** | $91.59 \pm 0.96\%$ | $91.37 \pm 0.29\%$ | **$89.69 \pm 0.54\%$** | $87.07 \pm 1.79\%$ | $86.19 \pm 0.67\%$ |
| **`fno`** | `same_real_spatial` (`channel_concat`) | **$99.59 \pm 0.04\%$** | $89.36 \pm 1.04\%$ | $98.63 \pm 0.08\%$ | **$99.17 \pm 0.07\%$** | $81.81 \pm 1.83\%$ | $97.52 \pm 0.23\%$ |
| **`convnext`**<br>*(All: $74.25 \pm 0.42\%$)*<br>*(Strong: $66.26 \pm 0.56\%$)* | `same_real_lora` (`hypernet_lora`) | — | $84.20 \pm 0.61\%$ | **$86.66 \pm 2.25\%$** | — | $81.54 \pm 1.01\%$ | **$83.01 \pm 3.39\%$** |
| **`convnext`** | `same_real_global` (`FiLM`) | $87.99 \pm 0.68\%$ | $86.62 \pm 0.16\%$ | **$92.66 \pm 0.36\%$** | $85.87 \pm 0.74\%$ | $83.60 \pm 0.92\%$ | **$90.95 \pm 0.50\%$** |
| **`convnext`** | `same_real_spatial` (`channel_concat`) | **$98.68 \pm 0.11\%$** | $83.66 \pm 0.90\%$ | $98.65 \pm 0.06\%$ | **$98.16 \pm 0.19\%$** | $81.16 \pm 1.03\%$ | **$98.16 \pm 0.17\%$** |
| **`shufflenet`**<br>*(All: $78.40 \pm 0.86\%$)*<br>*(Strong: $65.79 \pm 2.28\%$)* | `same_real_lora` (`hypernet_lora`) | — | $89.02 \pm 0.71\%$ | **$89.24 \pm 4.31\%$** | — | **$84.43 \pm 1.34\%$** | $83.18 \pm 7.35\%$ |
| **`shufflenet`** | `same_real_global` (`FiLM`) | $94.29 \pm 0.10\%$ | $92.26 \pm 0.22\%$ | **$95.58 \pm 0.06\%$** | $91.62 \pm 0.23\%$ | $88.45 \pm 0.57\%$ | **$93.19 \pm 0.22\%$** |
| **`shufflenet`** | `same_real_spatial` (`channel_concat`) | $98.42 \pm 0.19\%$ | $92.01 \pm 0.70\%$ | **$99.09 \pm 0.06\%$** | $97.86 \pm 0.33\%$ | $88.57 \pm 1.09\%$ | **$98.73 \pm 0.10\%$** |
| **`mixer`**<br>*(All: $80.88 \pm 0.31\%$)*<br>*(Strong: $69.74 \pm 0.78\%$)* | `same_real_lora` (`hypernet_lora`) | — | **$90.00 \pm 0.71\%$** | $89.98 \pm 1.58\%$ | — | **$85.68 \pm 1.39\%$** | $84.79 \pm 3.19\%$ |
| **`mixer`** | `same_real_global` (`FiLM`) | $94.10 \pm 0.25\%$ | $92.91 \pm 0.22\%$ | **$94.18 \pm 0.57\%$** | $91.09 \pm 0.36\%$ | $89.92 \pm 0.40\%$ | **$91.33 \pm 0.82\%$** |
| **`mixer`** | `same_real_spatial` (`channel_concat`) | $98.61 \pm 0.17\%$ | $92.53 \pm 0.39\%$ | **$99.05 \pm 0.06\%$** | $98.07 \pm 0.18\%$ | $88.51 \pm 0.54\%$ | **$98.59 \pm 0.16\%$** |
| **`vit`**<br>*(All: $79.17 \pm 0.17\%$)*<br>*(Strong: $69.10 \pm 0.35\%$)* | `same_real_lora` (`hypernet_lora`) | — | **$87.65 \pm 1.92\%$** | $87.06 \pm 3.29\%$ | — | **$83.15 \pm 3.08\%$** | $81.40 \pm 5.26\%$ |
| **`vit`** | `same_real_xattn_rope` (`xattn_rope`) | — | $83.27 \pm 0.80\%$ | **$86.76 \pm 0.59\%$** | — | $76.60 \pm 1.29\%$ | **$80.97 \pm 0.74\%$** |
| **`vit`** | `same_real_global` (`AdaLN-Zero`) | $92.72 \pm 0.56\%$ | $92.08 \pm 0.38\%$ | **$93.99 \pm 0.36\%$** | $90.30 \pm 0.73\%$ | $89.12 \pm 0.24\%$ | **$91.52 \pm 0.46\%$** |
| **`vit`** | `same_real_spatial` (`channel_concat`) | $97.26 \pm 0.49\%$ | $90.40 \pm 0.54\%$ | **$98.66 \pm 0.17\%$** | $97.22 \pm 0.46\%$ | $87.10 \pm 0.62\%$ | **$97.99 \pm 0.19\%$** |
| **`swin`**<br>*(All: $79.19 \pm 0.29\%$)*<br>*(Strong: $69.66 \pm 0.45\%$)* | `same_real_lora` (`hypernet_lora`) | — | $88.04 \pm 0.82\%$ | **$89.33 \pm 1.49\%$** | — | $84.65 \pm 1.20\%$ | **$84.94 \pm 2.73\%$** |
| **`swin`** | `same_real_global` (`AdaLN-Zero`) | $93.86 \pm 0.47\%$ | $92.58 \pm 0.21\%$ | **$94.53 \pm 0.15\%$** | $91.73 \pm 0.70\%$ | $90.75 \pm 0.18\%$ | **$92.73 \pm 0.27\%$** |
| **`swin`** | `same_real_spatial` (`channel_concat`) | $97.08 \pm 0.42\%$ | $89.31 \pm 0.41\%$ | **$98.94 \pm 0.08\%$** | $96.43 \pm 0.18\%$ | $84.97 \pm 0.83\%$ | **$98.45 \pm 0.13\%$** |
| **`funnel_vit`**<br>*(All: $79.86 \pm 0.27\%$)*<br>*(Strong: $70.11 \pm 0.60\%$)* | `same_real_lora` (`hypernet_lora`) | — | $88.46 \pm 2.42\%$ | **$89.54 \pm 1.87\%$** | — | $83.73 \pm 3.90\%$ | **$85.09 \pm 3.16\%$** |
| **`funnel_vit`** | `same_real_global` (`AdaLN-Zero`) | $92.77 \pm 0.52\%$ | $93.33 \pm 0.30\%$ | **$94.32 \pm 0.08\%$** | $90.45 \pm 0.94\%$ | $90.87 \pm 0.56\%$ | **$91.75 \pm 0.28\%$** |
| **`funnel_vit`** | `same_real_spatial` (`channel_concat`) | $97.33 \pm 0.16\%$ | $91.03 \pm 0.47\%$ | **$98.78 \pm 0.13\%$** | $97.27 \pm 0.21\%$ | $87.55 \pm 0.77\%$ | **$97.98 \pm 0.22\%$** |
| **`vmamba`**<br>*(All: $76.70 \pm 0.70\%$)*<br>*(Strong: $66.33 \pm 1.59\%$)* | `same_real_lora` (`hypernet_lora`) | — | $85.79 \pm 0.51\%$ | **$86.34 \pm 3.98\%$** | — | **$81.93 \pm 0.55\%$** | $81.25 \pm 6.41\%$ |
| **`vmamba`** | `same_real_global` (`AdaLN-Zero`) | $90.86 \pm 0.81\%$ | $87.83 \pm 0.63\%$ | **$93.14 \pm 0.33\%$** | $87.69 \pm 1.40\%$ | $84.00 \pm 0.46\%$ | **$90.50 \pm 0.71\%$** |
| **`vmamba`** | `same_real_spatial` (`channel_concat`) | $97.50 \pm 0.25\%$ | $86.81 \pm 0.60\%$ | **$98.66 \pm 0.06\%$** | $97.21 \pm 0.15\%$ | $81.91 \pm 0.63\%$ | **$98.23 \pm 0.06\%$** |

### Key Takeaways from the Warm-Start Experiment (2,000-Step Table 3A & 10,000-Step Table 3B):
1. **`warm_finetune` at 10,000 steps sets the overall state-of-the-art for all 5 patch/token-based and hybrid backbones (`mixer`, `swin`, `funnel_vit`, `vit`, `vmamba`) and boosts `FiLM` / `AdaLN-Zero` on 8 of 10 backbones:**
   - For patch/token-based architectures (`vit`, `swin`, `funnel_vit`, `mixer`, `vmamba`), `warm_finetune` at `lr=1e-3` outperforms `from_scratch` across **all 6 learning rates** (`1e-4` to `1e-2`), lifting `same_real_spatial` to **$99.05 \pm 0.06\%$** on `mixer`, **$98.94 \pm 0.08\%$** on `swin` (`+1.85 pp` over best from-scratch), **$98.78 \pm 0.13\%$** on `funnel_vit`, **$98.66 \pm 0.17\%$** on `vit`, and **$98.66 \pm 0.06\%$** on `vmamba`.
   - For `same_real_global` (`FiLM` / `AdaLN-Zero`), `warm_finetune` at 10,000 steps reaches **$95.58 \pm 0.06\%$** on `shufflenet` (the highest global-vector conditioning accuracy across the entire benchmark!), **$94.53 \pm 0.15\%$** on `swin`, **$94.51 \pm 0.33\%$** on `cnn`, **$94.32 \pm 0.08\%$** on `funnel_vit`, **$94.18 \pm 0.57\%$** on `mixer`, **$93.99 \pm 0.36\%$** on `vit`, and **$93.14 \pm 0.33\%$** on `vmamba`.
2. **`warm_frozen` at 10,000 steps proves that a converged, completely frozen `plain` backbone already computes spatial representations that can be unscrambled with lightweight adapters:**
   - Without modifying a single weight of the pre-trained `plain` backbone or head (`freeze_backbone=True`), training only `same_real_global` (`FiLM` / `AdaLN-Zero`) at 10k steps reaches **$93.33 \pm 0.30\%$** on `funnel_vit` (`+13.47 pp` over the frozen `plain` model!), **$92.91 \pm 0.22\%$** on `mixer` (`+12.03 pp`), **$92.58 \pm 0.21\%$** on `swin` (`+13.39 pp`), **$92.26 \pm 0.22\%$** on `shufflenet` (`+13.86 pp`), **$92.08 \pm 0.38\%$** on `vit` (`+12.91 pp`), **$91.59 \pm 0.96\%$** on `fno`, and **$91.35 \pm 0.54\%$** on `resnet`.
   - Even more remarkably, on `resnet` (`same_real_spatial`, `warm_frozen`), updating **only `2,944` parameters (`0.1%` of the network — the $3\times 3$ input conv stem)** while keeping all residual stages and the classifier head frozen boosts overall test accuracy from $80.29\%$ to **$96.11 \pm 0.46\%$** (and strong-turbulence accuracy from $69.31\%$ to **$94.14 \pm 0.77\%$**, a **$+24.83\text{ pp}$** gain from 2,944 parameters!).
   - Similarly, `same_real_lora` (`hypernet_lora`) in `warm_frozen` mode reaches **$90.00 \pm 0.71\%$** on `mixer`, **$89.85 \pm 0.93\%$** on `fno`, **$89.02 \pm 0.71\%$** on `shufflenet`, **$88.67 \pm 0.77\%$** on `cnn`, **$88.46 \pm 2.42\%$** on `funnel_vit`, **$88.27 \pm 1.48\%$** on `resnet`, **$88.04 \pm 0.82\%$** on `swin`, and **$87.65 \pm 1.92\%$** on `vit` — and on several backbones (`cnn`, `resnet`, `fno`, `vit`), `warm_frozen` is actually more stable for `hypernet_lora` than `warm_finetune` because freezing the base weights prevents rank-$r$ adapter colinearity drift during joint optimization.
3. **Why full co-adaptation (`from_scratch` or `warm_finetune`) unlocks the final `+3.5 to +15.0 pp` for `same_real_spatial`:** When only the first $3\times 3$ conv stem or $5\times 5$ patch projection is trainable (`warm_frozen`), `same_real_spatial` can only form a local linear combination of the target and pilot intensities at the input layer ($83.66\%\text{--}96.11\%$ at 10k steps). Unfreezing the deeper stages (`warm_finetune` / `from_scratch`) lets the network propagate pilot and target features jointly through non-linear multi-scale blocks, reaching **$98.65\%\text{--}99.66\%$** across all 10 backbones at `lr=1e-3` (and up to **$99.81\%$** at `lr=3e-3`/`1e-2`).

---

## 4. Scaling with the Number of Pilots ($K \in \{1, 2, 3, 4\}$, $N = 5$ Seeds) [Legacy — Aliased 500×500]

To evaluate how performance scales with the pilot budget $K \in \{1, 2, 3, 4\}$, we trained 65 models (`runs/pilot_study/all_per_image_zscore_k_uniform`, $N=5$ seeds per cell) with `k_train="uniform"` ($K \sim \text{Uniform}\{1, 2, 3, 4\}$ sampled per batch during training) and evaluated each checkpoint at $K = 1, 2, 3, 4$ (`260` evaluations).

### Table 4A: Overall Test Accuracy (`test/all_cn2`) vs. Number of Pilots $K \in \{1, 2, 3, 4\}$ ($N = 5$ Seeds)

| Backbone | Conditioning (`scope="same_realization"`) | $K = 0$ (`plain`) | $K = 1$ Pilot | $K = 2$ Pilots | $K = 3$ Pilots | $K = 4$ Pilots (`uniform` / `fixed`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`cnn`** | `same_real_lora` (`hypernet_lora`) | $64.36 \pm 1.16\%$ | $66.67 \pm 1.71\%$ | $66.59 \pm 1.75\%$ | $66.57 \pm 1.78\%$ | $66.56 \pm 1.79\%$ / $67.29 \pm 2.46\%$ |
| **`cnn`** | `same_real_global` (`FiLM`) | $64.36 \pm 1.16\%$ | $71.22 \pm 0.87\%$ | $74.28 \pm 1.30\%$ | $74.95 \pm 1.33\%$ | $75.66 \pm 1.36\%$ / $79.02 \pm 1.30\%$ |
| **`cnn`** | `same_real_spatial` (`channel_concat`) | $64.36 \pm 1.16\%$ | $66.96 \pm 2.92\%$ | $81.70 \pm 2.42\%$ | $85.09 \pm 2.14\%$ | **$84.62 \pm 1.51\%$ / $90.50 \pm 0.78\%$** |
| **`resnet`** | `same_real_lora` (`hypernet_lora`) | $64.07 \pm 1.67\%$ | $66.82 \pm 1.06\%$ | $66.82 \pm 1.07\%$ | $66.86 \pm 1.06\%$ | $66.89 \pm 1.06\%$ / $66.95 \pm 1.20\%$ |
| **`resnet`** | `same_real_global` (`FiLM`) | $64.07 \pm 1.67\%$ | $68.82 \pm 1.57\%$ | $72.48 \pm 1.73\%$ | $73.65 \pm 1.75\%$ | $74.44 \pm 1.69\%$ / $77.63 \pm 2.87\%$ |
| **`resnet`** | `same_real_spatial` (`channel_concat`) | $64.07 \pm 1.67\%$ | $74.71 \pm 0.97\%$ | $90.15 \pm 0.75\%$ | $91.79 \pm 1.10\%$ | **$91.48 \pm 1.39\%$ / $97.49 \pm 0.45\%$** |
| **`fno`** | `same_real_lora` (`hypernet_lora`) | $82.49 \pm 0.22\%$ | $82.21 \pm 0.29\%$ | $82.30 \pm 0.30\%$ | $82.32 \pm 0.34\%$ | $82.34 \pm 0.36\%$ / $86.38 \pm 1.74\%$ |
| **`fno`** | `same_real_global` (`FiLM`) | $82.49 \pm 0.22\%$ | $85.35 \pm 0.25\%$ | $87.75 \pm 0.33\%$ | $88.94 \pm 0.36\%$ | $89.61 \pm 0.33\%$ / $91.09 \pm 0.46\%$ |
| **`fno`** | `same_real_spatial` (`channel_concat`) | $82.49 \pm 0.22\%$ | $88.26 \pm 0.12\%$ | $96.41 \pm 0.14\%$ | $97.62 \pm 0.11\%$ | **$98.06 \pm 0.11\%$ / $99.13 \pm 0.12\%$** |
| **`vit`** | `same_real_lora` (`hypernet_lora`) | $68.61 \pm 1.59\%$ | $69.46 \pm 1.50\%$ | $69.50 \pm 1.45\%$ | $69.52 \pm 1.39\%$ | $69.52 \pm 1.41\%$ / $73.90 \pm 4.45\%$ |
| **`vit`** | `same_real_xattn_rope` (`xattn_rope`) | $68.61 \pm 1.59\%$ | $71.87 \pm 0.89\%$ | $74.07 \pm 0.55\%$ | $74.85 \pm 0.62\%$ | $74.81 \pm 0.76\%$ / $77.03 \pm 1.37\%$ |
| **`vit`** | `same_real_global` (`AdaLN-Zero`) | $68.61 \pm 1.59\%$ | $74.70 \pm 1.11\%$ | $78.36 \pm 1.51\%$ | $79.72 \pm 1.53\%$ | $80.53 \pm 1.46\%$ / $82.79 \pm 1.06\%$ |
| **`vit`** | `same_real_spatial` (`channel_concat`) | $68.61 \pm 1.59\%$ | $65.57 \pm 3.22\%$ | $84.66 \pm 1.37\%$ | $88.09 \pm 1.29\%$ | **$88.58 \pm 1.52\%$ / $94.79 \pm 0.78\%$** |

### Table 4B: Strong-Turbulence Test Accuracy (Top 4 $C_n^2$) vs. Number of Pilots $K \in \{1, 2, 3, 4\}$ ($N = 5$ Seeds)

| Backbone | Conditioning (`scope="same_realization"`) | $K = 0$ (`plain`) | $K = 1$ Pilot | $K = 2$ Pilots | $K = 3$ Pilots | $K = 4$ Pilots (`uniform` / `fixed`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`cnn`** | `same_real_global` (`FiLM`) | $54.48 \pm 1.83\%$ | $63.89 \pm 1.43\%$ | $68.09 \pm 2.62\%$ | $69.31 \pm 2.67\%$ | $70.09 \pm 2.74\%$ / $75.21 \pm 1.98\%$ |
| **`cnn`** | `same_real_spatial` (`channel_concat`) | $54.48 \pm 1.83\%$ | $58.02 \pm 2.79\%$ | $77.53 \pm 1.57\%$ | $82.71 \pm 1.85\%$ | **$83.29 \pm 1.38\%$ / $89.09 \pm 1.02\%$** |
| **`resnet`** | `same_real_global` (`FiLM`) | $54.99 \pm 2.40\%$ | $64.33 \pm 1.90\%$ | $69.25 \pm 2.16\%$ | $70.78 \pm 2.14\%$ | $72.01 \pm 2.30\%$ / $76.89 \pm 4.95\%$ |
| **`resnet`** | `same_real_spatial` (`channel_concat`) | $54.99 \pm 2.40\%$ | $67.03 \pm 0.80\%$ | $86.93 \pm 0.52\%$ | $89.71 \pm 0.84\%$ | **$89.91 \pm 0.81\%$ / $96.14 \pm 0.84\%$** |
| **`fno`** | `same_real_global` (`FiLM`) | $70.97 \pm 0.24\%$ | $75.95 \pm 0.62\%$ | $80.67 \pm 0.71\%$ | $82.55 \pm 0.69\%$ | $83.53 \pm 0.69\%$ / $85.48 \pm 0.64\%$ |
| **`fno`** | `same_real_spatial` (`channel_concat`) | $70.97 \pm 0.24\%$ | $79.83 \pm 0.32\%$ | $93.29 \pm 0.29\%$ | $95.21 \pm 0.19\%$ | **$95.94 \pm 0.23\%$ / $98.33 \pm 0.26\%$** |
| **`vit`** | `same_real_xattn_rope` (`xattn_rope`) | $60.05 \pm 0.57\%$ | $65.59 \pm 0.88\%$ | $68.09 \pm 0.92\%$ | $69.21 \pm 1.30\%$ | $69.66 \pm 1.62\%$ / $74.35 \pm 1.53\%$ |
| **`vit`** | `same_real_global` (`AdaLN-Zero`) | $60.05 \pm 0.57\%$ | $67.53 \pm 1.54\%$ | $73.11 \pm 1.58\%$ | $75.57 \pm 1.59\%$ | $76.67 \pm 1.62\%$ / $78.99 \pm 1.71\%$ |
| **`vit`** | `same_real_spatial` (`channel_concat`) | $60.05 \pm 0.57\%$ | $60.99 \pm 2.61\%$ | $82.52 \pm 2.12\%$ | $85.40 \pm 1.13\%$ | **$87.32 \pm 1.44\%$ / $94.77 \pm 0.68\%$** |

---

## 5. Learning-Rate Ablation (`peak_lr` $\in \{10^{-3}, 3 \times 10^{-3}, 5 \times 10^{-3}, 10^{-2}\}$ at 2,000 Steps) [Legacy — Aliased 500×500]

To test the hypothesis that increasing the learning rate improves the `plain` model and might close the gap with conditioning at 2,000 steps, we swept `peak_lr` $\in \{1\times 10^{-3}, 3\times 10^{-3}, 5\times 10^{-3}, 1\times 10^{-2}\}$ across `cnn`, `resnet`, `fno`, and `vit` (`runs/pilot_study/all_per_image_zscore_lr{3e-3,5e-3,1e-2}`, $N=2$ seeds `seed0, seed1` at `3e-3, 5e-3, 1e-2` vs. $N=5$ seeds at `1e-3`). *(See Section 8 for the full 5-seed 10,000-step learning-rate sweeps across all 10 backbones.)*

### Table 5A: 2,000-Step Overall (`test/all_cn2`) & Strong-Turbulence Test Accuracy Across Learning Rates (On-Disk `results.h5` Mean $\pm$ Std)

| Backbone | Arm | `lr = 1e-3` ($N=5$) All (Strong) | `lr = 3e-3` ($N=2$) All (Strong) | `lr = 5e-3` ($N=2$) All (Strong) | `lr = 1e-2` ($N=2$) All (Strong) | Best 2k-Step LR All (Strong) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`cnn`** | `plain` | $64.36 \pm 1.16\%$ ($54.48 \pm 1.83\%$) | $66.24 \pm 0.45\%$ ($57.83 \pm 2.03\%$) | $66.85 \pm 1.35\%$ ($57.52 \pm 0.62\%$) | **$67.24 \pm 1.79\%$ ($57.50 \pm 0.67\%$)** | $67.24\%$ ($57.83\%$) |
| **`cnn`** | `same_cn2_spatial` | $70.97 \pm 0.46\%$ ($61.35 \pm 0.35\%$) | $73.17 \pm 0.59\%$ ($63.58 \pm 0.68\%$) | $73.30 \pm 0.12\%$ ($63.55 \pm 0.72\%$) | **$73.73 \pm 0.13\%$ ($64.02 \pm 0.28\%$)** | $73.73\%$ ($64.02\%$) |
| **`cnn`** | `same_real_global` (`FiLM`) | $79.02 \pm 1.30\%$ ($75.21 \pm 1.98\%$) | **$81.21 \pm 1.30\%$ ($76.37 \pm 2.73\%$)** | $70.19 \pm 2.13\%$ ($61.62 \pm 3.05\%$) | $66.73 \pm 3.74\%$ ($56.17 \pm 2.67\%$) | $81.21\%$ ($76.37\%$) |
| **`cnn`** | `same_real_spatial` | $90.50 \pm 0.78\%$ ($89.09 \pm 1.02\%$) | $92.48 \pm 0.83\%$ ($90.45 \pm 0.48\%$) | $92.12 \pm 0.34\%$ ($90.53 \pm 0.37\%$) | **$92.90 \pm 0.86\%$ ($91.08 \pm 0.35\%$)** | **$92.90\%$ ($91.08\%$)** |
| **`resnet`** | `plain` | $64.07 \pm 1.67\%$ ($54.99 \pm 2.40\%$) | $66.96 \pm 0.14\%$ ($57.68 \pm 1.88\%$) | $68.98 \pm 0.62\%$ ($59.23 \pm 0.57\%$) | **$73.71 \pm 0.49\%$ ($60.62 \pm 0.75\%$)** | $73.71\%$ ($60.62\%$) |
| **`resnet`** | `same_cn2_spatial` | $74.54 \pm 0.31\%$ ($65.90 \pm 0.43\%$) | $76.41 \pm 0.22\%$ ($66.97 \pm 0.57\%$) | $77.52 \pm 0.25\%$ ($67.10 \pm 0.90\%$) | **$79.35 \pm 0.46\%$ ($69.03 \pm 0.23\%$)** | $79.35\%$ ($69.03\%$) |
| **`resnet`** | `same_real_global` (`FiLM`) | $77.63 \pm 2.87\%$ ($76.89 \pm 4.95\%$) | **$82.07 \pm 1.10\%$ ($81.87 \pm 0.67\%$)** | $74.33 \pm 1.51\%$ ($69.67 \pm 3.13\%$) | $73.91 \pm 0.24\%$ ($59.73 \pm 0.23\%$) | $82.07\%$ ($81.87\%$) |
| **`resnet`** | `same_real_spatial` | $97.49 \pm 0.45\%$ ($96.14 \pm 0.84\%$) | $98.86 \pm 0.00\%$ ($98.18 \pm 0.12\%$) | **$99.29 \pm 0.06\%$ ($98.83 \pm 0.10\%$)** | $99.25 \pm 0.01\%$ ($98.83 \pm 0.10\%$) | **$99.29\%$ ($98.83\%$)** |
| **`fno`** | `plain` | $82.49 \pm 0.22\%$ ($70.97 \pm 0.24\%$) | **$83.23 \pm 0.04\%$ ($71.57 \pm 0.10\%$)** | $83.10 \pm 0.08\%$ ($71.02 \pm 0.12\%$) | $82.88 \pm 0.12\%$ ($70.90 \pm 0.00\%$) | $83.23\%$ ($71.57\%$) |
| **`fno`** | `same_cn2_spatial` | $83.70 \pm 0.12\%$ ($72.71 \pm 0.29\%$) | **$84.33 \pm 0.05\%$ ($73.12 \pm 0.08\%$)** | $84.07 \pm 0.06\%$ ($72.92 \pm 0.05\%$) | $84.28 \pm 0.15\%$ ($73.13 \pm 0.27\%$) | $84.33\%$ ($73.13\%$) |
| **`fno`** | `same_real_global` (`FiLM`) | **$91.09 \pm 0.46\%$ ($85.48 \pm 0.64\%$)** | $87.00 \pm 3.30\%$ ($78.68 \pm 5.88\%$) | $83.23 \pm 0.06\%$ ($71.55 \pm 0.15\%$) | $82.79 \pm 0.19\%$ ($71.08 \pm 0.28\%$) | $91.09\%$ ($85.48\%$) |
| **`fno`** | `same_real_spatial` | **$99.13 \pm 0.12\%$ ($98.33 \pm 0.26\%$)** | $98.91 \pm 0.22\%$ ($97.92 \pm 0.52\%$) | $98.96 \pm 0.09\%$ ($98.17 \pm 0.20\%$) | $98.75 \pm 0.05\%$ ($97.68 \pm 0.05\%$) | **$99.13\%$ ($98.33\%$)** |
| **`vit`** | `plain` | **$68.61 \pm 1.59\%$ ($60.05 \pm 0.57\%$)** | $55.54 \pm 2.52\%$ ($53.73 \pm 0.87\%$) | $36.76 \pm 2.71\%$ ($39.62 \pm 6.05\%$) | $27.75 \pm 0.95\%$ ($38.25 \pm 1.18\%$) | $68.61\%$ ($60.05\%$) |
| **`vit`** | `same_cn2_spatial` | **$72.23 \pm 1.41\%$ ($63.97 \pm 0.83\%$)** | $63.02 \pm 2.39\%$ ($55.92 \pm 2.22\%$) | $47.37 \pm 4.83\%$ ($40.82 \pm 4.62\%$) | $43.35 \pm 0.56\%$ ($39.88 \pm 0.12\%$) | $72.23\%$ ($63.97\%$) |
| **`vit`** | `same_real_global` (`AdaLN-Zero`) | **$82.79 \pm 1.06\%$ ($78.99 \pm 1.71\%$)** | $70.60 \pm 5.82\%$ ($66.35 \pm 6.72\%$) | $59.37 \pm 0.23\%$ ($52.85 \pm 0.72\%$) | $27.83 \pm 0.79\%$ ($36.00 \pm 1.20\%$) | $82.79\%$ ($78.99\%$) |
| **`vit`** | `same_real_spatial` | **$94.79 \pm 0.78\%$ ($94.77 \pm 0.68\%$)** | $85.10 \pm 5.38\%$ ($83.68 \pm 6.38\%$) | $74.48 \pm 5.63\%$ ($72.17 \pm 6.23\%$) | $64.01 \pm 11.50\%$ ($60.10 \pm 11.17\%$) | **$94.79\%$ ($94.77\%$)** |

### Key Insights from the 2,000-Step Learning-Rate Sweep:
1. **Higher learning rates (`5e-3` to `1e-2`) improve 2,000-step `plain` on CNN ($+2.88\text{ pp}$) and ResNet ($+9.64\text{ pp}$)**, confirming that standard convnets are under-optimized after only 2,000 steps at `1e-3` (whereas `vit` requires $\eta \le 10^{-3}$ and `fno` peaks at $\eta \in [3\times 10^{-4}, 3\times 10^{-3}]$).
2. **Why `FiLM` (`same_real_global`) degrades at `5e-3`–`1e-2` while `channel_concat` (`same_real_spatial`) remains stable:** A plausible optimization explanation is that multiplicative `FiLM` modulation $(1 + \gamma(z)) \odot h + \beta(z)$ across every stage creates product terms between the conditioning generator and backbone features that become unstable at very large step sizes (`5e-3` to `1e-2`), causing `FiLM` on `cnn`, `resnet`, and `fno` to revert toward `plain` at `1e-2`. By contrast, `same_real_spatial` (`channel_concat`) enters linearly at the input stem and improves at higher learning rates on `cnn` ($92.90\%$ at `1e-2`) and `resnet` ($99.29\%$ at `5e-3`).
3. **Comparing optimal-LR vs. optimal-LR at 2,000 steps**, `same_real_spatial` still beats `plain` by **$+25.66\text{ pp}$ on `cnn`** ($92.90\%$ vs. $67.24\%$), **$+25.58\text{ pp}$ on `resnet`** ($99.29\%$ vs. $73.71\%$), **$+15.90\text{ pp}$ on `fno`** ($99.13\%$ vs. $83.23\%$), and **$+26.18\text{ pp}$ on `vit`** ($94.79\%$ vs. $68.61\%$).

---

## 6. Out-of-Distribution Strong-Turbulence Extrapolation (`extrap_per_image_zscore`, $N = 3$ Seeds) [Legacy — Aliased 500×500]

In `runs/pilot_study/extrap_per_image_zscore` (96 runs across 6 backbones, `num_steps = 2000`, $N=3$ seeds `seed0, seed1, seed2`), models are trained **only** on the 9 weak-to-moderate turbulence levels ($C_n^2 \le 4.4 \times 10^{-8}\text{ m}^{-2/3}$) and evaluated zero-shot on the 4 unseen strong-turbulence levels ($C_n^2 \in \{6.0, 7.0, 7.5, 8.0\} \times 10^{-8}\text{ m}^{-2/3}$, 3,000 samples).

| Backbone | `plain` Unseen Strong $C_n^2$ | `same_cn2_global` Unseen Strong $C_n^2$ | `same_cn2_spatial` Unseen Strong $C_n^2$ | `same_real_global` Unseen Strong $C_n^2$ | `same_real_spatial` Unseen Strong $C_n^2$ | OOD Gain (`spatial` vs. `plain`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cnn`** | $49.21 \pm 1.13\%$ | $54.01 \pm 2.16\%$ | $60.19 \pm 0.17\%$ | $73.97 \pm 0.96\%$ | **$88.93 \pm 1.04\%$** | **$+39.72\text{ pp}$** |
| **`resnet`** | $50.89 \pm 3.78\%$ | $53.16 \pm 0.28\%$ | $65.11 \pm 0.83\%$ | $72.69 \pm 4.21\%$ | **$96.17 \pm 0.45\%$** | **$+45.28\text{ pp}$** |
| **`fno`** | $68.09 \pm 0.10\%$ | $67.37 \pm 2.18\%$ | $71.17 \pm 0.37\%$ | $83.49 \pm 0.80\%$ | **$97.59 \pm 0.37\%$** | **$+29.50\text{ pp}$** |
| **`convnext`** | $50.21 \pm 0.90\%$ | $53.57 \pm 3.04\%$ | $63.63 \pm 0.55\%$ | $66.57 \pm 3.68\%$ | **$87.98 \pm 0.60\%$** | **$+37.77\text{ pp}$** |
| **`swin`** | $57.49 \pm 1.89\%$ | $62.08 \pm 1.46\%$ | $61.79 \pm 0.16\%$ | $78.80 \pm 0.87\%$ | **$89.21 \pm 0.15\%$** | **$+31.72\text{ pp}$** |
| **`vit`** | $57.57 \pm 0.41\%$ | $61.31 \pm 1.20\%$ | $63.00 \pm 0.76\%$ | $76.43 \pm 2.17\%$ | **$92.47 \pm 1.38\%$** | **$+34.90\text{ pp}$** |

*(Note: On `vit`, OOD strong-turbulence accuracy is $63.43 \pm 1.36\%$ for `same_cn2_xattn_rope` and $71.58 \pm 0.28\%$ for `same_real_xattn_rope`.)*

---

## 8. 10,000-Step Convergence & Performance Study (`num_steps = 10000`, `warmup_steps = 500`, Cosine Decay) [Legacy — Aliased 500×500]

To verify that every architecture and conditioning mechanism is trained to full asymptotic convergence (`num_steps = 10000`, `warmup_steps = 500` linear warmup + cosine decay, `grad_clip_norm = 1.0`), we ran the complete 10-backbone $\times$ 5-seed core sweeps across all 6 learning rates: **`peak_lr = 1e-3`** (`runs/pilot_study/all_per_image_zscore_10k_lr1e-3`, **150/150 runs completed**, $N=5$ seeds), **`peak_lr = 3e-4`** (`runs/pilot_study/all_per_image_zscore_10k_lr3e-4`, **200/200 runs completed**, $N=5$ seeds), **`peak_lr = 1e-4`** (`runs/pilot_study/all_per_image_zscore_10k_lr1e-4`, **150/150 runs completed**, $N=5$ seeds), **`peak_lr = 3e-3`** (`runs/pilot_study/all_per_image_zscore_10k_lr3e-3`, **200/200 runs completed**, $N=5$ seeds), **`peak_lr = 5e-3`** (`runs/pilot_study/all_per_image_zscore_10k_lr5e-3`, **200/200 runs completed**, $N=5$ seeds), and **`peak_lr = 1e-2`** (`runs/pilot_study/all_per_image_zscore_10k_lr1e-2`, **200/200 runs completed**, $N=5$ seeds — **1,100 / 1,100 completed 10k-step core runs**, with 10k warm-start and ablation sweeps actively running) and audited every run's training/validation trajectory via [`scripts/verify_10k_convergence.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/verify_10k_convergence.py).

### Table 8A: Verified 10k-Step Convergence Metrics & Test Accuracies Across All 10 Backbones (`peak_lr = 1e-3`, $N = 5$ Seeds, 150/150 Runs)

| Backbone | Arm | $N$ | Final Train Loss | Final Train Acc | Mean Best Step | Late Drift $\Delta\text{Val}(8.5\text{k}-7\text{k})$ | Late Plateau Stability $\text{ValStd}(8.5\text{k}\text{--}10\text{k})$ | Held-Out Test All $C_n^2$ | Held-Out Strong $C_n^2$ | Gain vs. 2k-Step (`lr=1e-3`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`resnet`** | `plain` | 5 | $0.4160$ | $83.69\%$ | $9,000$ | $+1.78\text{ pp}$ | **$0.40\%$** | **$80.29 \pm 0.78\%$** | **$69.31 \pm 0.48\%$** | **$+16.22\text{ pp}$** |
| **`resnet`** | `same_real_global` (`FiLM`) | 5 | $0.0936$ | $96.36\%$ | $9,200$ | $+2.90\text{ pp}$ | **$0.33\%$** | **$94.85 \pm 0.33\%$** | **$91.73 \pm 0.47\%$** | **$+17.22\text{ pp}$** |
| **`resnet`** | `same_real_spatial` | 5 | $0.0046$ | $99.85\%$ | $9,200$ | $+0.36\text{ pp}$ | **$0.06\%$** | **$99.66 \pm 0.07\%$** | **$99.45 \pm 0.20\%$** | **$+2.17\text{ pp}$** |
| **`fno`** | `plain` | 5 | $0.0715$ | $98.01\%$ | $5,500$ | $+0.21\text{ pp}$ | **$0.20\%$** | **$84.26 \pm 0.42\%$** | **$73.17 \pm 1.00\%$** | **$+1.77\text{ pp}$** |
| **`fno`** | `same_real_global` (`FiLM`) | 5 | $0.0024$ | $99.93\%$ | $8,800$ | $+0.99\text{ pp}$ | **$0.16\%$** | **$93.60 \pm 0.32\%$** | **$89.69 \pm 0.54\%$** | **$+2.51\text{ pp}$** |
| **`fno`** | `same_real_spatial` | 5 | $0.0002$ | $100.00\%$ | $9,100$ | $+0.15\text{ pp}$ | **$0.03\%$** | **$99.59 \pm 0.04\%$** | **$99.17 \pm 0.07\%$** | **$+0.46\text{ pp}$** |
| **`cnn`** | `plain` | 5 | $0.5040$ | $80.78\%$ | $7,600$ | $+1.39\text{ pp}$ | **$0.54\%$** | **$77.03 \pm 0.58\%$** | **$63.56 \pm 0.60\%$** | **$+12.67\text{ pp}$** |
| **`cnn`** | `same_real_global` (`FiLM`) | 5 | $0.1328$ | $95.03\%$ | $9,600$ | $+2.79\text{ pp}$ | **$0.40\%$** | **$93.68 \pm 0.33\%$** | **$90.81 \pm 0.59\%$** | **$+14.66\text{ pp}$** |
| **`cnn`** | `same_real_spatial` | 5 | $0.0280$ | $99.08\%$ | $9,600$ | $+0.70\text{ pp}$ | **$0.11\%$** | **$99.00 \pm 0.14\%$** | **$98.40 \pm 0.25\%$** | **$+8.50\text{ pp}$** |
| **`convnext`** | `plain` | 5 | $0.5421$ | $78.95\%$ | $9,200$ | $+2.53\text{ pp}$ | **$0.27\%$** | **$74.25 \pm 0.42\%$** | **$66.26 \pm 0.56\%$** | **$+23.48\text{ pp}$** |
| **`convnext`** | `same_real_global` (`FiLM`) | 5 | $0.2071$ | $91.88\%$ | $9,900$ | $+4.79\text{ pp}$ | **$0.59\%$** | **$87.99 \pm 0.68\%$** | **$85.87 \pm 0.74\%$** | **$+21.45\text{ pp}$** |
| **`convnext`** | `same_real_spatial` | 5 | $0.0310$ | $98.94\%$ | $10,000$ | $+0.94\text{ pp}$ | **$0.11\%$** | **$98.68 \pm 0.11\%$** | **$98.16 \pm 0.19\%$** | **$+10.08\text{ pp}$** |
| **`mixer`** | `plain` | 5 | $0.4462$ | $82.62\%$ | $8,800$ | $+1.38\text{ pp}$ | **$0.27\%$** | **$80.88 \pm 0.31\%$** | **$69.74 \pm 0.78\%$** | **$+7.65\text{ pp}$** |
| **`mixer`** | `same_real_global` (`FiLM`) | 5 | $0.1317$ | $94.92\%$ | $9,600$ | $+3.03\text{ pp}$ | **$0.21\%$** | **$94.10 \pm 0.25\%$** | **$91.09 \pm 0.36\%$** | **$+10.21\text{ pp}$** |
| **`mixer`** | `same_real_spatial` | 5 | $0.0403$ | $98.58\%$ | $10,000$ | $+1.06\text{ pp}$ | **$0.06\%$** | **$98.61 \pm 0.17\%$** | **$98.07 \pm 0.18\%$** | **$+3.94\text{ pp}$** |
| **`shufflenet`** | `plain` | 5 | $0.4858$ | $81.10\%$ | $9,100$ | $+2.23\text{ pp}$ | **$0.31\%$** | **$78.40 \pm 0.86\%$** | **$65.79 \pm 2.28\%$** | **$+15.83\text{ pp}$** |
| **`shufflenet`** | `same_real_global` (`FiLM`) | 5 | $0.1128$ | $95.75\%$ | $9,800$ | $+3.06\text{ pp}$ | **$0.29\%$** | **$94.29 \pm 0.10\%$** | **$91.62 \pm 0.23\%$** | **$+13.88\text{ pp}$** |
| **`shufflenet`** | `same_real_spatial` | 5 | $0.0344$ | $98.85\%$ | $9,600$ | $+1.35\text{ pp}$ | **$0.09\%$** | **$98.42 \pm 0.19\%$** | **$97.86 \pm 0.33\%$** | **$+13.02\text{ pp}$** |
| **`vmamba`** | `plain` | 5 | $0.5176$ | $80.13\%$ | $8,700$ | $+2.16\text{ pp}$ | **$0.19\%$** | **$76.70 \pm 0.70\%$** | **$66.33 \pm 1.59\%$** | **$+21.38\text{ pp}$** |
| **`vmamba`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.1596$ | $93.91\%$ | $9,400$ | $+4.58\text{ pp}$ | **$0.47\%$** | **$90.86 \pm 0.81\%$** | **$87.69 \pm 1.40\%$** | **$+23.39\text{ pp}$** |
| **`vmamba`** | `same_real_spatial` | 5 | $0.0405$ | $98.64\%$ | $9,800$ | $+1.47\text{ pp}$ | **$0.12\%$** | **$97.50 \pm 0.25\%$** | **$97.21 \pm 0.15\%$** | **$+14.77\text{ pp}$** |
| **`funnel_vit`** | `plain` | 5 | $0.4717$ | $81.61\%$ | $9,700$ | $+2.71\text{ pp}$ | **$0.30\%$** | **$79.86 \pm 0.27\%$** | **$70.11 \pm 0.60\%$** | **$+12.74\text{ pp}$** |
| **`funnel_vit`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.1532$ | $94.04\%$ | $9,700$ | $+4.40\text{ pp}$ | **$0.46\%$** | **$92.77 \pm 0.52\%$** | **$90.45 \pm 0.94\%$** | **$+10.39\text{ pp}$** |
| **`funnel_vit`** | `same_real_spatial` | 5 | $0.0392$ | $98.57\%$ | $9,800$ | $+1.86\text{ pp}$ | **$0.18\%$** | **$97.33 \pm 0.16\%$** | **$97.27 \pm 0.21\%$** | **$+3.52\text{ pp}$** |
| **`vit`** | `plain` | 5 | $0.4891$ | $80.87\%$ | $9,900$ | $+2.32\text{ pp}$ | **$0.22\%$** | **$79.17 \pm 0.17\%$** | **$69.10 \pm 0.35\%$** | **$+10.56\text{ pp}$** |
| **`vit`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.1406$ | $94.59\%$ | $9,800$ | $+3.79\text{ pp}$ | **$0.48\%$** | **$92.72 \pm 0.56\%$** | **$90.30 \pm 0.73\%$** | **$+9.93\text{ pp}$** |
| **`vit`** | `same_real_spatial` | 5 | $0.0384$ | $98.61\%$ | $9,200$ | $+1.55\text{ pp}$ | **$0.16\%$** | **$97.26 \pm 0.49\%$** | **$97.22 \pm 0.46\%$** | **$+2.47\text{ pp}$** |
| **`swin`** | `plain` | 5 | $0.4887$ | $81.18\%$ | $8,800$ | $+2.40\text{ pp}$ | **$0.36\%$** | **$79.19 \pm 0.29\%$** | **$69.66 \pm 0.45\%$** | **$+12.22\text{ pp}$** |
| **`swin`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.1431$ | $94.46\%$ | $9,600$ | $+3.59\text{ pp}$ | **$0.30\%$** | **$93.86 \pm 0.47\%$** | **$91.73 \pm 0.70\%$** | **$+11.53\text{ pp}$** |
| **`swin`** | `same_real_spatial` | 5 | $0.0470$ | $98.33\%$ | $9,900$ | $+2.17\text{ pp}$ | **$0.12\%$** | **$97.08 \pm 0.42\%$** | **$96.43 \pm 0.18\%$** | **$+7.08\text{ pp}$** |

### Table 8B: Verified 10k-Step Convergence Metrics & Test Accuracies Across All 10 Backbones (`peak_lr = 1e-4`, $N = 5$ Seeds, 150/150 Runs)

| Backbone | Arm | $N$ | Final Train Loss | Final Train Acc | Mean Best Step | Late Drift $\Delta\text{Val}(8.5\text{k}-7\text{k})$ | Late Plateau Stability $\text{ValStd}(8.5\text{k}\text{--}10\text{k})$ | Held-Out Test All $C_n^2$ | Held-Out Strong $C_n^2$ | Gain vs. 2k-Step (`lr=1e-3`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fno`** | `plain` | 5 | $0.4294$ | $84.50\%$ | $8,700$ | $+0.64\text{ pp}$ | **$0.08\%$** | $82.94 \pm 0.48\%$ | $71.67 \pm 0.83\%$ | $+0.45\text{ pp}$ |
| **`fno`** | `same_real_global` (`FiLM`) | 5 | $0.1054$ | $96.32\%$ | $8,700$ | $+1.15\text{ pp}$ | **$0.15\%$** | **$93.13 \pm 0.42\%$** | **$89.21 \pm 0.38\%$** | **$+2.04\text{ pp}$** |
| **`fno`** | `same_real_spatial` | 5 | $0.0081$ | $99.85\%$ | $9,100$ | $+0.15\text{ pp}$ | **$0.03\%$** | **$99.36 \pm 0.10\%$** | **$98.71 \pm 0.20\%$** | **$+0.23\text{ pp}$** |
| **`resnet`** | `plain` | 5 | $0.6193$ | $76.14\%$ | $9,400$ | $+2.24\text{ pp}$ | **$0.29\%$** | $68.74 \pm 3.10\%$ | $61.45 \pm 1.45\%$ | $+4.67\text{ pp}$ |
| **`resnet`** | `same_real_global` (`FiLM`) | 5 | $0.2484$ | $90.46\%$ | $9,800$ | $+4.05\text{ pp}$ | **$0.80\%$** | **$87.54 \pm 1.17\%$** | **$84.33 \pm 1.16\%$** | **$+9.91\text{ pp}$** |
| **`resnet`** | `same_real_spatial` | 5 | $0.0661$ | $98.00\%$ | $8,900$ | $+2.23\text{ pp}$ | **$0.25\%$** | **$96.79 \pm 0.15\%$** | **$96.06 \pm 0.38\%$** | (`99.81%` at `3e-3`) |
| **`vit`** | `plain` | 5 | $0.5739$ | $78.11\%$ | $9,000$ | $+1.87\text{ pp}$ | **$0.30\%$** | **$75.03 \pm 0.96\%$** | **$65.87 \pm 1.28\%$** | **$+6.42\text{ pp}$** |
| **`vit`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.2499$ | $90.34\%$ | $9,300$ | $+3.81\text{ pp}$ | **$0.34\%$** | **$87.92 \pm 0.43\%$** | **$84.63 \pm 0.44\%$** | **$+5.13\text{ pp}$** |
| **`vit`** | `same_real_spatial` | 5 | $0.0469$ | $98.37\%$ | $9,500$ | $+1.60\text{ pp}$ | **$0.19\%$** | **$96.75 \pm 0.18\%$** | **$96.95 \pm 0.32\%$** | **$+1.96\text{ pp}$** |
| **`funnel_vit`** | `plain` | 5 | $0.5568$ | $78.50\%$ | $9,700$ | $+1.80\text{ pp}$ | **$0.30\%$** | **$76.34 \pm 0.62\%$** | **$66.16 \pm 1.21\%$** | **$+9.22\text{ pp}$** |
| **`funnel_vit`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.2560$ | $90.03\%$ | $9,200$ | $+3.50\text{ pp}$ | **$0.28\%$** | **$88.25 \pm 0.70\%$** | **$84.78 \pm 1.70\%$** | **$+5.87\text{ pp}$** |
| **`funnel_vit`** | `same_real_spatial` | 5 | $0.0485$ | $98.25\%$ | $9,300$ | $+1.34\text{ pp}$ | **$0.17\%$** | **$96.72 \pm 0.52\%$** | **$96.82 \pm 0.28\%$** | **$+2.91\text{ pp}$** |
| **`mixer`** | `plain` | 5 | $0.6602$ | $75.54\%$ | $9,100$ | $+1.04\text{ pp}$ | **$0.22\%$** | **$75.17 \pm 0.86\%$** | **$65.96 \pm 0.95\%$** | **$+1.94\text{ pp}$** |
| **`mixer`** | `same_real_global` (`FiLM`) | 5 | $0.2978$ | $88.77\%$ | $8,400$ | $+1.72\text{ pp}$ | **$0.49\%$** | **$86.97 \pm 0.62\%$** | **$83.49 \pm 1.43\%$** | **$+3.82\text{ pp}$** |
| **`mixer`** | `same_real_spatial` | 5 | $0.0976$ | $96.50\%$ | $9,500$ | $+1.04\text{ pp}$ | **$0.10\%$** | **$95.18 \pm 0.31\%$** | **$95.22 \pm 0.37\%$** | **$+0.65\text{ pp}$** |
| **`swin`** | `plain` | 5 | $0.5982$ | $77.29\%$ | $9,800$ | $+1.31\text{ pp}$ | **$0.27\%$** | **$74.66 \pm 0.56\%$** | **$63.07 \pm 1.18\%$** | **$+7.69\text{ pp}$** |
| **`swin`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.2804$ | $89.27\%$ | $9,700$ | $+2.47\text{ pp}$ | **$0.25\%$** | **$88.31 \pm 0.46\%$** | **$84.57 \pm 0.53\%$** | **$+5.98\text{ pp}$** |
| **`swin`** | `same_real_spatial` | 5 | $0.0969$ | $96.41\%$ | $9,200$ | $+1.48\text{ pp}$ | **$0.17\%$** | **$93.78 \pm 0.58\%$** | **$93.67 \pm 0.50\%$** | **$+3.78\text{ pp}$** |
| **`cnn`** | `plain` | 5 | $0.8649$ | $67.01\%$ | $8,300$ | $+0.91\text{ pp}$ | **$0.30\%$** | $66.40 \pm 1.30\%$ | $54.85 \pm 2.91\%$ | $+2.04\text{ pp}$ |
| **`cnn`** | `same_real_global` (`FiLM`) | 5 | $0.4464$ | $82.98\%$ | $9,100$ | $+2.21\text{ pp}$ | **$0.38\%$** | **$80.92 \pm 1.40\%$** | **$78.22 \pm 1.45\%$** | **$+1.90\text{ pp}$** |
| **`cnn`** | `same_real_spatial` | 5 | $0.2419$ | $91.07\%$ | $9,500$ | $+0.96\text{ pp}$ | **$0.10\%$** | **$90.87 \pm 1.81\%$** | **$88.96 \pm 1.38\%$** | **$+0.37\text{ pp}$** |
| **`convnext`** | `plain` | 5 | $0.9984$ | $59.90\%$ | $8,300$ | $+0.46\text{ pp}$ | **$0.38\%$** | $52.64 \pm 1.77\%$ | $55.17 \pm 1.33\%$ | $+1.87\text{ pp}$ |
| **`convnext`** | `same_real_global` (`FiLM`) | 5 | $0.7573$ | $70.98\%$ | $9,400$ | $+3.15\text{ pp}$ | **$0.57\%$** | $65.35 \pm 1.60\%$ | $67.77 \pm 0.89\%$ | (`92.41%` at `3e-3`) |
| **`convnext`** | `same_real_spatial` | 5 | $0.3085$ | $88.02\%$ | $9,100$ | $+1.92\text{ pp}$ | **$0.28\%$** | $86.20 \pm 1.14\%$ | $86.34 \pm 0.82\%$ | (`99.34%` at `3e-3`) |
| **`shufflenet`** | `plain` | 5 | $0.8386$ | $67.10\%$ | $8,500$ | $+1.05\text{ pp}$ | **$0.29\%$** | $60.67 \pm 3.35\%$ | $51.31 \pm 3.28\%$ | (`82.31%` at `3e-3`) |
| **`shufflenet`** | `same_real_global` (`FiLM`) | 5 | $0.4723$ | $80.97\%$ | $9,800$ | $+3.09\text{ pp}$ | **$0.95\%$** | $75.90 \pm 2.58\%$ | $76.91 \pm 3.34\%$ | (`94.97%` at `3e-3`) |
| **`shufflenet`** | `same_real_spatial` | 5 | $0.3852$ | $84.59\%$ | $9,800$ | $+1.22\text{ pp}$ | **$0.21\%$** | $78.51 \pm 3.24\%$ | $79.69 \pm 3.49\%$ | (`99.46%` at `3e-3`) |
| **`vmamba`** | `plain` | 5 | $0.9014$ | $66.15\%$ | $5,600$ | $-0.10\text{ pp}$ | **$0.46\%$** | $28.01 \pm 11.47\%$ | $24.46 \pm 14.16\%$ | (`78.27%` at `3e-3`) |
| **`vmamba`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.6153$ | $76.58\%$ | $9,600$ | $+3.13\text{ pp}$ | **$0.56\%$** | **$68.80 \pm 2.65\%$** | **$69.87 \pm 2.31\%$** | **$+1.33\text{ pp}$** |
| **`vmamba`** | `same_real_spatial` | 5 | $0.4406$ | $82.67\%$ | $9,600$ | $+2.15\text{ pp}$ | **$0.23\%$** | $75.49 \pm 2.59\%$ | $78.07 \pm 1.93\%$ | (`97.84%` at `3e-3`) |

### Table 8C: Verified 10k-Step Convergence Metrics & Test Accuracies Across All 10 Backbones (`peak_lr = 3e-4`, $N = 5$ Seeds, 200/200 Runs)

| Backbone | Arm | $N$ | Final Train Loss | Final Train Acc | Mean Best Step | Late Drift $\Delta\text{Val}(8.5\text{k}-7\text{k})$ | Late Plateau Stability $\text{ValStd}(8.5\text{k}\text{--}10\text{k})$ | Held-Out Test All $C_n^2$ | Held-Out Strong $C_n^2$ | Gain vs. 2k-Step (`lr=1e-3`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fno`** | `plain` | 5 | $0.2453$ | $91.54\%$ | $9,200$ | $+0.56\text{ pp}$ | **$0.16\%$** | **$84.59 \pm 0.21\%$** | **$73.82 \pm 0.47\%$** | **$+2.10\text{ pp}$** |
| **`fno`** | `same_cn2_spatial` | 5 | $0.3020$ | $89.02\%$ | $9,400$ | $+0.83\text{ pp}$ | **$0.10\%$** | **$85.96 \pm 0.11\%$** | **$75.97 \pm 0.27\%$** | **$+2.26\text{ pp}$** |
| **`fno`** | `same_real_global` (`FiLM`) | 5 | $0.0231$ | $99.22\%$ | $9,600$ | $+0.95\text{ pp}$ | **$0.21\%$** | **$93.98 \pm 0.17\%$** | **$90.60 \pm 0.30\%$** | **$+2.89\text{ pp}$** |
| **`fno`** | `same_real_spatial` | 5 | $0.0006$ | $99.99\%$ | $9,000$ | $+0.12\text{ pp}$ | **$0.03\%$** | **$99.49 \pm 0.03\%$** | **$99.02 \pm 0.10\%$** | **$+0.36\text{ pp}$** |
| **`resnet`** | `plain` | 5 | $0.4942$ | $80.87\%$ | $9,000$ | $+2.34\text{ pp}$ | **$0.34\%$** | **$76.87 \pm 0.52\%$** | **$65.39 \pm 0.67\%$** | **$+12.80\text{ pp}$** |
| **`resnet`** | `same_cn2_spatial` | 5 | $0.5044$ | $80.02\%$ | $9,200$ | $+1.77\text{ pp}$ | **$0.22\%$** | **$79.91 \pm 0.14\%$** | **$69.96 \pm 0.49\%$** | **$+5.37\text{ pp}$** |
| **`resnet`** | `same_real_global` (`FiLM`) | 5 | $0.1387$ | $94.60\%$ | $9,700$ | $+2.58\text{ pp}$ | **$0.40\%$** | **$93.37 \pm 0.44\%$** | **$90.13 \pm 0.22\%$** | **$+15.74\text{ pp}$** |
| **`resnet`** | `same_real_spatial` | 5 | $0.0196$ | $99.41\%$ | $9,400$ | $+0.79\text{ pp}$ | **$0.09\%$** | **$99.03 \pm 0.12\%$** | **$98.55 \pm 0.36\%$** | **$+1.54\text{ pp}$** |
| **`vit`** | `plain` | 5 | $0.4872$ | $80.95\%$ | $9,000$ | $+2.11\text{ pp}$ | **$0.22\%$** | **$79.37 \pm 0.29\%$** | **$70.19 \pm 0.79\%$** | **$+10.76\text{ pp}$** |
| **`vit`** | `same_cn2_spatial` | 5 | $0.4901$ | $80.58\%$ | $9,600$ | $+2.12\text{ pp}$ | **$0.19\%$** | **$80.10 \pm 0.50\%$** | **$70.97 \pm 0.41\%$** | **$+7.87\text{ pp}$** |
| **`vit`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.1667$ | $93.56\%$ | $9,700$ | $+4.83\text{ pp}$ | **$0.23\%$** | **$91.59 \pm 0.31\%$** | **$89.06 \pm 0.51\%$** | **$+8.80\text{ pp}$** |
| **`vit`** | `same_real_spatial` | 5 | $0.0290$ | $98.94\%$ | $9,700$ | $+1.08\text{ pp}$ | **$0.13\%$** | **$98.05 \pm 0.22\%$** | **$97.94 \pm 0.25\%$** | **$+3.26\text{ pp}$** |
| **`funnel_vit`** | `plain` | 5 | $0.4885$ | $81.09\%$ | $9,400$ | $+2.35\text{ pp}$ | **$0.24\%$** | **$79.48 \pm 0.30\%$** | **$69.33 \pm 0.53\%$** | **$+12.36\text{ pp}$** |
| **`funnel_vit`** | `same_cn2_spatial` | 5 | $0.4923$ | $80.54\%$ | $9,700$ | $+1.92\text{ pp}$ | **$0.27\%$** | **$80.22 \pm 0.38\%$** | **$71.08 \pm 0.54\%$** | **$+8.90\text{ pp}$** |
| **`funnel_vit`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.1743$ | $93.26\%$ | $9,300$ | $+4.54\text{ pp}$ | **$0.25\%$** | **$91.85 \pm 0.58\%$** | **$88.94 \pm 0.97\%$** | **$+9.47\text{ pp}$** |
| **`funnel_vit`** | `same_real_spatial` | 5 | $0.0306$ | $98.92\%$ | $9,400$ | $+1.17\text{ pp}$ | **$0.14\%$** | **$98.02 \pm 0.34\%$** | **$97.85 \pm 0.21\%$** | **$+4.21\text{ pp}$** |
| **`mixer`** | `plain` | 5 | $0.5220$ | $80.07\%$ | $9,500$ | $+1.44\text{ pp}$ | **$0.23\%$** | **$79.34 \pm 0.43\%$** | **$68.29 \pm 0.95\%$** | **$+6.11\text{ pp}$** |
| **`mixer`** | `same_cn2_spatial` | 5 | $0.5243$ | $79.38\%$ | $9,500$ | $+1.24\text{ pp}$ | **$0.17\%$** | **$80.15 \pm 0.37\%$** | **$71.21 \pm 0.32\%$** | **$+7.40\text{ pp}$** |
| **`mixer`** | `same_real_global` (`FiLM`) | 5 | $0.1829$ | $93.07\%$ | $9,800$ | $+3.04\text{ pp}$ | **$0.19\%$** | **$92.70 \pm 0.38\%$** | **$89.67 \pm 0.53\%$** | **$+9.55\text{ pp}$** |
| **`mixer`** | `same_real_spatial` | 5 | $0.0560$ | $98.02\%$ | $9,300$ | $+1.06\text{ pp}$ | **$0.07\%$** | **$97.84 \pm 0.25\%$** | **$97.29 \pm 0.35\%$** | **$+3.31\text{ pp}$** |
| **`cnn`** | `plain` | 5 | $0.6677$ | $74.80\%$ | $8,500$ | $+1.72\text{ pp}$ | **$0.33\%$** | **$73.00 \pm 0.55\%$** | **$60.23 \pm 1.17\%$** | **$+8.64\text{ pp}$** |
| **`cnn`** | `same_cn2_spatial` | 5 | $0.6300$ | $76.14\%$ | $9,200$ | $+1.40\text{ pp}$ | **$0.16\%$** | **$76.95 \pm 0.19\%$** | **$65.91 \pm 0.32\%$** | **$+5.98\text{ pp}$** |
| **`cnn`** | `same_real_global` (`FiLM`) | 5 | $0.2345$ | $91.21\%$ | $9,800$ | $+3.00\text{ pp}$ | **$0.41\%$** | **$90.42 \pm 0.53\%$** | **$87.05 \pm 0.52\%$** | **$+11.40\text{ pp}$** |
| **`cnn`** | `same_real_spatial` | 5 | $0.0767$ | $97.54\%$ | $9,500$ | $+0.98\text{ pp}$ | **$0.13\%$** | **$97.20 \pm 0.28\%$** | **$95.90 \pm 0.41\%$** | **$+6.70\text{ pp}$** |
| **`swin`** | `plain` | 5 | $0.5058$ | $80.55\%$ | $9,100$ | $+1.64\text{ pp}$ | **$0.25\%$** | **$78.62 \pm 0.23\%$** | **$68.41 \pm 0.47\%$** | **$+11.65\text{ pp}$** |
| **`swin`** | `same_cn2_spatial` | 5 | $0.5236$ | $79.18\%$ | $9,700$ | $+1.67\text{ pp}$ | **$0.13\%$** | **$80.17 \pm 0.31\%$** | **$70.57 \pm 0.50\%$** | **$+10.36\text{ pp}$** |
| **`swin`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.1817$ | $92.91\%$ | $9,900$ | $+2.41\text{ pp}$ | **$0.31\%$** | **$92.61 \pm 0.18\%$** | **$90.12 \pm 0.42\%$** | **$+10.28\text{ pp}$** |
| **`swin`** | `same_real_spatial` | 5 | $0.0512$ | $98.17\%$ | $9,800$ | $+1.52\text{ pp}$ | **$0.13\%$** | **$97.09 \pm 0.56\%$** | **$96.73 \pm 0.63\%$** | **$+7.09\text{ pp}$** |
| **`convnext`** | `plain` | 5 | $0.8432$ | $66.88\%$ | $8,000$ | $+2.01\text{ pp}$ | **$0.45\%$** | **$56.83 \pm 1.57\%$** | **$55.00 \pm 1.71\%$** | **$+6.06\text{ pp}$** |
| **`convnext`** | `same_cn2_spatial` | 5 | $0.6480$ | $74.91\%$ | $9,100$ | $+1.21\text{ pp}$ | **$0.20\%$** | **$74.43 \pm 0.23\%$** | **$67.27 \pm 0.46\%$** | **$+3.31\text{ pp}$** |
| **`convnext`** | `same_real_global` (`FiLM`) | 5 | $0.3610$ | $85.96\%$ | $9,500$ | $+4.30\text{ pp}$ | **$0.42\%$** | **$81.81 \pm 1.14\%$** | **$80.29 \pm 1.19\%$** | **$+15.27\text{ pp}$** |
| **`convnext`** | `same_real_spatial` | 5 | $0.1478$ | $94.49\%$ | $9,500$ | $+2.39\text{ pp}$ | **$0.19\%$** | **$93.20 \pm 1.07\%$** | **$92.77 \pm 1.21\%$** | **$+4.60\text{ pp}$** |
| **`shufflenet`** | `plain` | 5 | $0.6654$ | $74.14\%$ | $8,700$ | $+1.09\text{ pp}$ | **$0.35\%$** | **$70.26 \pm 0.96\%$** | **$58.34 \pm 0.92\%$** | **$+7.69\text{ pp}$** |
| **`shufflenet`** | `same_cn2_spatial` | 5 | $0.6764$ | $73.32\%$ | $8,900$ | $+1.17\text{ pp}$ | **$0.20\%$** | **$72.82 \pm 1.57\%$** | **$64.61 \pm 1.17\%$** | **$+4.98\text{ pp}$** |
| **`shufflenet`** | `same_real_global` (`FiLM`) | 5 | $0.2289$ | $90.73\%$ | $9,900$ | $+2.61\text{ pp}$ | **$0.58\%$** | **$88.45 \pm 0.90\%$** | **$86.10 \pm 1.09\%$** | **$+7.90\text{ pp}$** |
| **`shufflenet`** | `same_real_spatial` | 5 | $0.1808$ | $92.82\%$ | $9,200$ | $+1.38\text{ pp}$ | **$0.27\%$** | **$90.50 \pm 1.94\%$** | **$89.88 \pm 2.17\%$** | **$+5.37\text{ pp}$** |
| **`vmamba`** | `plain` | 5 | $0.6541$ | $75.32\%$ | $8,500$ | $+0.91\text{ pp}$ | **$0.25\%$** | $60.91 \pm 15.42\%$ | $52.91 \pm 12.88\%$ | $+5.59\text{ pp}$ |
| **`vmamba`** | `same_cn2_spatial` | 5 | $0.6304$ | $75.68\%$ | $9,700$ | $+1.37\text{ pp}$ | **$0.12\%$** | **$74.11 \pm 0.66\%$** | **$64.97 \pm 0.42\%$** | **$+9.91\text{ pp}$** |
| **`vmamba`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.2673$ | $89.63\%$ | $9,700$ | $+4.10\text{ pp}$ | **$0.55\%$** | **$85.36 \pm 0.55\%$** | **$83.31 \pm 0.43\%$** | **$+17.89\text{ pp}$** |
| **`vmamba`** | `same_real_spatial` | 5 | $0.1160$ | $95.86\%$ | $9,800$ | $+2.17\text{ pp}$ | **$0.21\%$** | **$91.63 \pm 0.64\%$** | **$92.20 \pm 0.70\%$** | **$+8.90\text{ pp}$** |

### Table 8D: Verified 10k-Step Convergence Metrics & Test Accuracies Across All 10 Backbones (`peak_lr = 3e-3`, $N = 5$ Seeds, 200/200 Runs)

| Backbone | Arm | $N$ | Final Train Loss | Final Train Acc | Mean Best Step | Late Drift $\Delta\text{Val}(8.5\text{k}-7\text{k})$ | Late Plateau Stability $\text{ValStd}(8.5\text{k}\text{--}10\text{k})$ | Held-Out Test All $C_n^2$ | Held-Out Strong $C_n^2$ | Gain vs. 2k-Step (`lr=1e-3`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`resnet`** | `plain` | 5 | $0.2344$ | $91.12\%$ | $4,900$ | $-8.97\text{ pp}$ | $1.28\%$ | **$80.26 \pm 1.36\%$** | **$68.09 \pm 2.37\%$** | **$+16.19\text{ pp}$** |
| **`resnet`** | `same_cn2_spatial` | 5 | $0.2418$ | $90.90\%$ | $4,500$ | $-7.95\text{ pp}$ | $1.23\%$ | **$80.99 \pm 1.03\%$** | **$69.91 \pm 1.62\%$** | **$+6.45\text{ pp}$** |
| **`resnet`** | `same_real_global` (`FiLM`) | 5 | $0.0786$ | $96.95\%$ | $9,900$ | $+2.19\text{ pp}$ | **$0.39\%$** | **$95.06 \pm 0.76\%$** | **$92.06 \pm 1.57\%$** | **$+17.43\text{ pp}$** |
| **`resnet`** | `same_real_spatial` | 5 | $0.0021$ | $99.94\%$ | $9,100$ | $+0.21\text{ pp}$ | **$0.03\%$** | **$99.81 \pm 0.04\%$** | **$99.61 \pm 0.09\%$** | **$+2.32\text{ pp}$** |
| **`fno`** | `plain` | 5 | $0.0079$ | $99.83\%$ | $5,600$ | $+0.23\text{ pp}$ | **$0.12\%$** | **$83.61 \pm 0.34\%$** | **$72.29 \pm 0.78\%$** | **$+1.12\text{ pp}$** |
| **`fno`** | `same_cn2_spatial` | 5 | $0.0208$ | $99.43\%$ | $5,900$ | $+0.38\text{ pp}$ | **$0.07\%$** | **$84.86 \pm 0.14\%$** | **$74.35 \pm 0.52\%$** | **$+1.16\text{ pp}$** |
| **`fno`** | `same_real_global` (`FiLM`) | 5 | $0.0017$ | $99.95\%$ | $9,000$ | $+0.89\text{ pp}$ | **$0.21\%$** | **$92.62 \pm 0.38\%$** | **$88.15 \pm 0.77\%$** | **$+1.53\text{ pp}$** |
| **`fno`** | `same_real_spatial` | 5 | $0.0001$ | $100.00\%$ | $8,600$ | $+0.22\text{ pp}$ | **$0.01\%$** | **$99.60 \pm 0.05\%$** | **$99.18 \pm 0.11\%$** | **$+0.47\text{ pp}$** |
| **`cnn`** | `plain` | 5 | $0.3930$ | $85.18\%$ | $7,700$ | $-0.20\text{ pp}$ | **$0.49\%$** | **$80.17 \pm 1.06\%$** | **$68.03 \pm 1.55\%$** | **$+15.81\text{ pp}$** |
| **`cnn`** | `same_cn2_spatial` | 5 | $0.4130$ | $83.79\%$ | $9,600$ | $+1.66\text{ pp}$ | **$0.14\%$** | **$83.82 \pm 0.09\%$** | **$73.41 \pm 0.33\%$** | **$+12.85\text{ pp}$** |
| **`cnn`** | `same_real_global` (`FiLM`) | 5 | $0.1322$ | $95.04\%$ | $9,700$ | $+3.32\text{ pp}$ | **$0.39\%$** | **$93.56 \pm 0.41\%$** | **$90.57 \pm 0.64\%$** | **$+14.54\text{ pp}$** |
| **`cnn`** | `same_real_spatial` | 5 | $0.0109$ | $99.65\%$ | $9,200$ | $+0.62\text{ pp}$ | **$0.08\%$** | **$99.46 \pm 0.05\%$** | **$99.01 \pm 0.20\%$** | **$+8.96\text{ pp}$** |
| **`shufflenet`** | `plain` | 5 | $0.4002$ | $84.50\%$ | $9,200$ | $+2.04\text{ pp}$ | **$0.32\%$** | **$82.31 \pm 0.57\%$** | **$71.45 \pm 1.09\%$** | **$+19.74\text{ pp}$** |
| **`shufflenet`** | `same_cn2_spatial` | 5 | $0.3311$ | $87.45\%$ | $5,000$ | $-3.76\text{ pp}$ | **$0.62\%$** | **$78.79 \pm 1.20\%$** | **$67.54 \pm 1.11\%$** | **$+10.95\text{ pp}$** |
| **`shufflenet`** | `same_real_global` (`FiLM`) | 5 | $0.1071$ | $95.86\%$ | $9,600$ | $+4.16\text{ pp}$ | **$0.48\%$** | **$94.97 \pm 0.31\%$** | **$92.54 \pm 0.30\%$** | **$+14.42\text{ pp}$** |
| **`shufflenet`** | `same_real_spatial` | 5 | $0.0112$ | $99.64\%$ | $9,300$ | $+0.52\text{ pp}$ | **$0.06\%$** | **$99.46 \pm 0.08\%$** | **$99.12 \pm 0.13\%$** | **$+14.33\text{ pp}$** |
| **`convnext`** | `plain` | 5 | $0.4174$ | $83.57\%$ | $9,100$ | $+1.81\text{ pp}$ | **$0.17\%$** | **$80.12 \pm 0.53\%$** | **$71.07 \pm 0.67\%$** | **$+29.35\text{ pp}$** |
| **`convnext`** | `same_cn2_spatial` | 5 | $0.4222$ | $83.33\%$ | $9,300$ | $+1.55\text{ pp}$ | **$0.15\%$** | **$82.44 \pm 0.18\%$** | **$73.02 \pm 0.46\%$** | **$+11.32\text{ pp}$** |
| **`convnext`** | `same_real_global` (`FiLM`) | 5 | $0.1215$ | $95.30\%$ | $9,800$ | $+4.51\text{ pp}$ | **$0.36\%$** | **$92.41 \pm 0.38\%$** | **$91.09 \pm 0.32\%$** | **$+25.87\text{ pp}$** |
| **`convnext`** | `same_real_spatial` | 5 | $0.0105$ | $99.67\%$ | $9,800$ | $+0.63\text{ pp}$ | **$0.05\%$** | **$99.34 \pm 0.06\%$** | **$99.00 \pm 0.11\%$** | **$+10.74\text{ pp}$** |
| **`mixer`** | `plain` | 5 | $0.4380$ | $82.91\%$ | $9,300$ | $+1.76\text{ pp}$ | **$0.35\%$** | **$81.01 \pm 0.18\%$** | **$70.23 \pm 0.37\%$** | **$+7.78\text{ pp}$** |
| **`mixer`** | `same_cn2_spatial` | 5 | $0.4840$ | $80.75\%$ | $9,600$ | $+1.54\text{ pp}$ | **$0.16\%$** | **$81.48 \pm 0.40\%$** | **$72.15 \pm 0.55\%$** | **$+8.73\text{ pp}$** |
| **`mixer`** | `same_real_global` (`FiLM`) | 5 | $0.1311$ | $94.89\%$ | $10,000$ | $+3.27\text{ pp}$ | **$0.23\%$** | **$94.25 \pm 0.29\%$** | **$91.41 \pm 0.38\%$** | **$+11.10\text{ pp}$** |
| **`mixer`** | `same_real_spatial` | 5 | $0.0451$ | $98.39\%$ | $9,700$ | $+1.18\text{ pp}$ | **$0.08\%$** | **$98.32 \pm 0.36\%$** | **$97.86 \pm 0.14\%$** | **$+3.79\text{ pp}$** |
| **`vmamba`** | `plain` | 5 | $0.4898$ | $81.07\%$ | $9,500$ | $+2.35\text{ pp}$ | **$0.25\%$** | **$78.27 \pm 0.22\%$** | **$67.63 \pm 0.49\%$** | **$+22.95\text{ pp}$** |
| **`vmamba`** | `same_cn2_spatial` | 5 | $0.5144$ | $80.12\%$ | $9,400$ | $+2.55\text{ pp}$ | **$0.20\%$** | **$79.16 \pm 0.28\%$** | **$68.47 \pm 0.51\%$** | **$+14.96\text{ pp}$** |
| **`vmamba`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.1661$ | $93.80\%$ | $10,000$ | $+5.35\text{ pp}$ | **$0.60\%$** | **$91.10 \pm 1.02\%$** | **$87.15 \pm 1.41\%$** | **$+23.63\text{ pp}$** |
| **`vmamba`** | `same_real_spatial` | 5 | $0.0353$ | $98.82\%$ | $9,600$ | $+1.64\text{ pp}$ | **$0.13\%$** | **$97.84 \pm 0.36\%$** | **$97.29 \pm 0.27\%$** | **$+15.11\text{ pp}$** |
| **`swin`** | `plain` | 5 | $0.5568$ | $78.56\%$ | $9,800$ | $+3.10\text{ pp}$ | **$0.40\%$** | $76.84 \pm 0.95\%$ | $67.08 \pm 1.16\%$ | $+9.87\text{ pp}$ |
| **`swin`** | `same_cn2_spatial` | 5 | $0.6968$ | $72.64\%$ | $9,800$ | $+3.40\text{ pp}$ | **$0.28\%$** | $70.43 \pm 5.47\%$ | $61.90 \pm 4.24\%$ | $+0.62\text{ pp}$ |
| **`swin`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.1867$ | $92.82\%$ | $9,800$ | $+4.88\text{ pp}$ | **$0.45\%$** | **$92.57 \pm 0.45\%$** | **$90.28 \pm 0.48\%$** | **$+10.24\text{ pp}$** |
| **`swin`** | `same_real_spatial` | 5 | $0.1326$ | $95.07\%$ | $9,700$ | $+4.63\text{ pp}$ | **$0.46\%$** | $91.01 \pm 1.71\%$ | $88.45 \pm 1.78\%$ | (`97.09%` at `3e-4`) |
| **`funnel_vit`** | `plain` | 5 | $0.7128$ | $72.83\%$ | $9,000$ | $+3.98\text{ pp}$ | **$0.56\%$** | $69.11 \pm 1.28\%$ | $58.83 \pm 1.88\%$ | (`79.86%` at `1e-3`) |
| **`funnel_vit`** | `same_cn2_spatial` | 5 | $0.8690$ | $66.48\%$ | $8,700$ | $+3.43\text{ pp}$ | **$0.32\%$** | $60.97 \pm 1.57\%$ | $53.81 \pm 2.37\%$ | (`80.22%` at `3e-4`) |
| **`funnel_vit`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.5985$ | $76.77\%$ | $8,700$ | $+7.47\text{ pp}$ | **$0.85\%$** | $74.28 \pm 11.20\%$ | $69.73 \pm 11.18\%$ | (`92.77%` at `1e-3`) |
| **`funnel_vit`** | `same_real_spatial` | 5 | $0.1675$ | $93.69\%$ | $9,700$ | $+5.57\text{ pp}$ | **$0.47\%$** | $88.73 \pm 2.68\%$ | $86.49 \pm 2.99\%$ | (`98.02%` at `3e-4`) |
| **`vit`** | `plain` | 5 | $0.8667$ | $67.45\%$ | $9,700$ | $+4.11\text{ pp}$ | **$0.73\%$** | $62.11 \pm 2.51\%$ | $53.49 \pm 1.60\%$ | (`79.37%` at `3e-4`) |
| **`vit`** | `same_cn2_spatial` | 5 | $0.9128$ | $65.03\%$ | $9,500$ | $+3.63\text{ pp}$ | **$0.41\%$** | $57.11 \pm 4.62\%$ | $50.40 \pm 3.91\%$ | (`80.10%` at `3e-4`) |
| **`vit`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.2713$ | $89.48\%$ | $9,700$ | $+7.47\text{ pp}$ | **$0.63\%$** | $86.83 \pm 1.75\%$ | $83.09 \pm 2.66\%$ | (`92.72%` at `1e-3`) |
| **`vit`** | `same_real_spatial` | 5 | $0.1809$ | $93.23\%$ | $9,800$ | $+4.79\text{ pp}$ | **$0.42\%$** | $88.34 \pm 2.33\%$ | $85.65 \pm 2.85\%$ | (`98.05%` at `3e-4`) |

### Table 8E: Verified 10k-Step Convergence Metrics & Test Accuracies Across All 10 Backbones (`peak_lr = 5e-3`, $N = 5$ Seeds, 200/200 Runs)

| Backbone | Arm | $N$ | Final Train Loss | Final Train Acc | Mean Best Step | Late Drift $\Delta\text{Val}(8.5\text{k}-7\text{k})$ | Late Plateau Stability $\text{ValStd}(8.5\text{k}\text{--}10\text{k})$ | Held-Out Test All $C_n^2$ | Held-Out Strong $C_n^2$ | Gain vs. 2k-Step (`lr=1e-3`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cnn`** | `plain` | 5 | $0.3814$ | $85.59\%$ | $7,700$ | $+0.84\text{ pp}$ | **$0.37\%$** | **$81.67 \pm 0.71\%$** | **$70.64 \pm 1.01\%$** | **$+17.31\text{ pp}$** |
| **`cnn`** | `same_cn2_spatial` | 5 | $0.3946$ | $84.76\%$ | $9,600$ | $+1.51\text{ pp}$ | **$0.18\%$** | **$84.31 \pm 0.31\%$** | **$74.36 \pm 0.29\%$** | **$+13.34\text{ pp}$** |
| **`cnn`** | `same_real_global` (`FiLM`) | 5 | $0.3070$ | $88.36\%$ | $9,500$ | $+2.09\text{ pp}$ | **$0.41\%$** | $86.30 \pm 4.92\%$ | $79.04 \pm 8.17\%$ | $+7.28\text{ pp}$ |
| **`cnn`** | `same_real_spatial` | 5 | $0.0095$ | $99.70\%$ | $9,200$ | $+0.38\text{ pp}$ | **$0.08\%$** | **$99.50 \pm 0.08\%$** | **$99.07 \pm 0.25\%$** | **$+9.00\text{ pp}$** |
| **`convnext`** | `plain` | 5 | $0.3954$ | $84.57\%$ | $9,400$ | $+1.92\text{ pp}$ | **$0.26\%$** | **$81.13 \pm 0.43\%$** | **$71.58 \pm 0.86\%$** | **$+30.36\text{ pp}$** |
| **`convnext`** | `same_cn2_spatial` | 5 | $0.4135$ | $83.57\%$ | $9,600$ | $+1.67\text{ pp}$ | **$0.18\%$** | **$82.83 \pm 0.43\%$** | **$73.21 \pm 0.59\%$** | **$+11.71\text{ pp}$** |
| **`convnext`** | `same_real_global` (`FiLM`) | 5 | $0.1139$ | $95.58\%$ | $9,800$ | $+4.26\text{ pp}$ | **$0.48\%$** | **$93.01 \pm 0.50\%$** | **$91.41 \pm 0.83\%$** | **$+26.47\text{ pp}$** |
| **`convnext`** | `same_real_spatial` | 5 | $0.0089$ | $99.69\%$ | $9,900$ | $+0.58\text{ pp}$ | **$0.05\%$** | **$99.46 \pm 0.07\%$** | **$99.09 \pm 0.12\%$** | **$+10.86\text{ pp}$** |
| **`fno`** | `plain` | 5 | $0.0041$ | $99.89\%$ | $6,300$ | $+0.50\text{ pp}$ | **$0.11\%$** | $83.31 \pm 0.20\%$ | $71.73 \pm 0.42\%$ | $+0.82\text{ pp}$ |
| **`fno`** | `same_cn2_spatial` | 5 | $0.0072$ | $99.81\%$ | $6,900$ | $+0.56\text{ pp}$ | **$0.12\%$** | $84.70 \pm 0.15\%$ | $73.95 \pm 0.32\%$ | $+1.00\text{ pp}$ |
| **`fno`** | `same_real_global` (`FiLM`) | 5 | $0.0014$ | $99.96\%$ | $9,100$ | $+0.79\text{ pp}$ | **$0.14\%$** | $89.65 \pm 3.28\%$ | $82.85 \pm 5.74\%$ | (`93.98%` at `3e-4`) |
| **`fno`** | `same_real_spatial` | 5 | $0.0001$ | $100.00\%$ | $9,200$ | $+0.19\text{ pp}$ | **$0.02\%$** | **$99.61 \pm 0.07\%$** | **$99.22 \pm 0.16\%$** | **$+0.48\text{ pp}$** |
| **`shufflenet`** | `plain` | 5 | $0.3104$ | $88.25\%$ | $6,700$ | $-10.46\text{ pp}$ | $0.88\%$ | $81.14 \pm 1.67\%$ | $69.98 \pm 2.36\%$ | $+18.57\text{ pp}$ |
| **`shufflenet`** | `same_cn2_spatial` | 5 | $0.2759$ | $89.64\%$ | $4,000$ | $-8.97\text{ pp}$ | $1.22\%$ | **$79.11 \pm 0.94\%$** | **$67.68 \pm 0.98\%$** | **$+11.27\text{ pp}$** |
| **`shufflenet`** | `same_real_global` (`FiLM`) | 5 | $0.1686$ | $93.55\%$ | $9,000$ | $+2.50\text{ pp}$ | **$0.42\%$** | $91.91 \pm 4.59\%$ | $87.28 \pm 7.61\%$ | $+11.36\text{ pp}$ |
| **`shufflenet`** | `same_real_spatial` | 5 | $0.0076$ | $99.76\%$ | $9,000$ | $+0.37\text{ pp}$ | **$0.04\%$** | **$99.57 \pm 0.03\%$** | **$99.33 \pm 0.06\%$** | **$+14.44\text{ pp}$** |
| **`resnet`** | `plain` | 5 | $0.2137$ | $92.09\%$ | $4,900$ | $-9.51\text{ pp}$ | $1.09\%$ | $80.00 \pm 1.14\%$ | $68.25 \pm 1.74\%$ | $+15.93\text{ pp}$ |
| **`resnet`** | `same_cn2_spatial` | 5 | $0.2185$ | $91.85\%$ | $3,900$ | $-7.01\text{ pp}$ | $1.08\%$ | $80.64 \pm 1.58\%$ | $69.75 \pm 0.96\%$ | $+6.10\text{ pp}$ |
| **`resnet`** | `same_real_global` (`FiLM`) | 5 | $0.2277$ | $91.38\%$ | $4,600$ | $-6.47\text{ pp}$ | **$0.59\%$** | $80.08 \pm 3.06\%$ | $68.78 \pm 3.26\%$ | $+2.45\text{ pp}$ |
| **`resnet`** | `same_real_spatial` | 5 | $0.0024$ | $99.92\%$ | $9,600$ | $+0.19\text{ pp}$ | **$0.03\%$** | **$99.80 \pm 0.02\%$** | **$99.55 \pm 0.08\%$** | **$+2.31\text{ pp}$** |
| **`mixer`** | `plain` | 5 | $0.4493$ | $82.46\%$ | $9,600$ | $+2.13\text{ pp}$ | **$0.22\%$** | **$81.23 \pm 0.43\%$** | **$70.39 \pm 1.10\%$** | **$+8.00\text{ pp}$** |
| **`mixer`** | `same_cn2_spatial` | 5 | $0.4894$ | $80.53\%$ | $9,800$ | $+1.65\text{ pp}$ | **$0.13\%$** | $81.16 \pm 0.40\%$ | **$72.23 \pm 0.34\%$** | **$+8.41\text{ pp}$** |
| **`mixer`** | `same_real_global` (`FiLM`) | 5 | $0.1519$ | $94.11\%$ | $9,600$ | $+4.21\text{ pp}$ | **$0.35\%$** | $93.38 \pm 0.72\%$ | $90.28 \pm 1.57\%$ | $+10.23\text{ pp}$ |
| **`mixer`** | `same_real_spatial` | 5 | $0.0474$ | $98.27\%$ | $9,800$ | $+1.15\text{ pp}$ | **$0.11\%$** | $98.10 \pm 0.42\%$ | $97.48 \pm 0.36\%$ | $+3.57\text{ pp}$ |
| **`vmamba`** | `plain` | 5 | $0.5108$ | $80.62\%$ | $9,700$ | $+3.19\text{ pp}$ | **$0.37\%$** | **$78.42 \pm 0.78\%$** | **$67.56 \pm 0.72\%$** | **$+23.10\text{ pp}$** |
| **`vmamba`** | `same_cn2_spatial` | 5 | $0.5198$ | $79.91\%$ | $9,700$ | $+2.61\text{ pp}$ | **$0.24\%$** | **$79.17 \pm 0.62\%$** | **$68.63 \pm 0.49\%$** | **$+14.97\text{ pp}$** |
| **`vmamba`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.2110$ | $91.95\%$ | $9,800$ | $+5.12\text{ pp}$ | **$0.64\%$** | $89.61 \pm 1.26\%$ | $85.09 \pm 2.02\%$ | $+22.14\text{ pp}$ |
| **`vmamba`** | `same_real_spatial` | 5 | $0.0346$ | $98.86\%$ | $10,000$ | $+1.70\text{ pp}$ | **$0.16\%$** | **$97.89 \pm 0.42\%$** | **$97.45 \pm 0.61\%$** | **$+15.16\text{ pp}$** |
| **`swin`** | `plain` | 5 | $0.6656$ | $74.34\%$ | $9,800$ | $+2.78\text{ pp}$ | **$0.50\%$** | $71.14 \pm 3.00\%$ | $63.14 \pm 2.04\%$ | $+4.17\text{ pp}$ |
| **`swin`** | `same_cn2_spatial` | 5 | $0.9488$ | $63.77\%$ | $9,300$ | $+2.99\text{ pp}$ | **$0.72\%$** | $57.76 \pm 2.12\%$ | $52.05 \pm 2.30\%$ | (`80.17%` at `3e-4`) |
| **`swin`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.4007$ | $84.68\%$ | $9,600$ | $+4.84\text{ pp}$ | **$0.67\%$** | $83.92 \pm 6.87\%$ | $79.23 \pm 9.77\%$ | $+1.59\text{ pp}$ |
| **`swin`** | `same_real_spatial` | 5 | $0.2905$ | $88.65\%$ | $9,600$ | $+6.16\text{ pp}$ | **$0.79\%$** | $80.92 \pm 3.44\%$ | $79.53 \pm 2.75\%$ | (`97.09%` at `3e-4`) |
| **`funnel_vit`** | `plain` | 5 | $0.9983$ | $62.35\%$ | $9,400$ | $+3.82\text{ pp}$ | **$0.63\%$** | $54.74 \pm 11.54\%$ | $47.58 \pm 5.42\%$ | (`79.86%` at `1e-3`) |
| **`funnel_vit`** | `same_cn2_spatial` | 5 | $1.0199$ | $61.56\%$ | $9,400$ | $+3.52\text{ pp}$ | **$0.61\%$** | $52.34 \pm 2.75\%$ | $46.08 \pm 3.10\%$ | (`80.22%` at `3e-4`) |
| **`funnel_vit`** | `same_real_global` (`AdaLN-Zero`) | 5 | $1.2561$ | $52.41\%$ | $9,500$ | $+9.58\text{ pp}$ | **$0.87\%$** | $48.87 \pm 9.53\%$ | $45.05 \pm 6.95\%$ | (`92.77%` at `1e-3`) |
| **`funnel_vit`** | `same_real_spatial` | 5 | $0.2317$ | $91.37\%$ | $10,000$ | $+5.16\text{ pp}$ | **$0.56\%$** | $84.01 \pm 1.20\%$ | $81.56 \pm 1.14\%$ | (`98.02%` at `3e-4`) |
| **`vit`** | `plain` | 5 | $1.1107$ | $57.79\%$ | $8,100$ | $+3.55\text{ pp}$ | **$0.51\%$** | $49.28 \pm 6.44\%$ | $45.26 \pm 6.26\%$ | (`79.37%` at `3e-4`) |
| **`vit`** | `same_cn2_spatial` | 5 | $1.0470$ | $60.94\%$ | $7,900$ | $+3.80\text{ pp}$ | **$0.35\%$** | $50.47 \pm 3.06\%$ | $43.97 \pm 2.95\%$ | (`80.10%` at `3e-4`) |
| **`vit`** | `same_real_global` (`AdaLN-Zero`) | 5 | $0.9499$ | $63.13\%$ | $8,000$ | $+7.09\text{ pp}$ | **$0.60\%$** | $57.47 \pm 10.88\%$ | $54.17 \pm 11.11\%$ | (`92.72%` at `1e-3`) |
| **`vit`** | `same_real_spatial` | 5 | $0.3234$ | $87.66\%$ | $9,500$ | $+5.79\text{ pp}$ | **$0.77\%$** | $76.72 \pm 4.15\%$ | $75.00 \pm 4.07\%$ | (`98.05%` at `3e-4`) |

### Table 8F: Verified 10k-Step Convergence Metrics & Test Accuracies Across All 10 Backbones (`peak_lr = 1e-2`, $N = 5$ Seeds, 200/200 Runs)

| Backbone | Arm | $N$ | Final Train Loss | Final Train Acc | Mean Best Step | Late Drift $\Delta\text{Val}(8.5\text{k}-7\text{k})$ | Late Plateau Stability $\text{ValStd}(8.5\text{k}\text{--}10\text{k})$ | Held-Out Test All $C_n^2$ | Held-Out Strong $C_n^2$ | Gain vs. 2k-Step (`lr=1e-3`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cnn`** | `plain` | 5 | $0.3966$ | $84.97\%$ | $8,900$ | $+1.65\text{ pp}$ | **$0.34\%$** | **$82.45 \pm 0.35\%$** | **$72.17 \pm 0.56\%$** | **$+18.09\text{ pp}$** |
| **`cnn`** | `same_cn2_spatial` | 5 | $0.3920$ | $84.82\%$ | $10,000$ | $+1.58\text{ pp}$ | **$0.15\%$** | **$84.32 \pm 0.14\%$** | **$74.21 \pm 0.18\%$** | **$+13.35\text{ pp}$** |
| **`cnn`** | `same_real_global` (`FiLM`) | 5 | $0.4371$ | $83.34\%$ | $9,700$ | $+2.01\text{ pp}$ | **$0.26\%$** | $81.33 \pm 0.61\%$ | $70.64 \pm 1.36\%$ | $+2.31\text{ pp}$ |
| **`cnn`** | `same_real_spatial` | 5 | $0.0081$ | $99.74\%$ | $9,000$ | $+0.66\text{ pp}$ | **$0.05\%$** | **$99.46 \pm 0.05\%$** | **$99.03 \pm 0.20\%$** | **$+8.96\text{ pp}$** |
| **`resnet`** | `plain` | 5 | $0.2226$ | $91.70\%$ | $5,500$ | $-8.67\text{ pp}$ | $1.61\%$ | **$82.15 \pm 1.73\%$** | **$71.23 \pm 2.56\%$** | **$+18.08\text{ pp}$** |
| **`resnet`** | `same_cn2_spatial` | 5 | $0.2102$ | $92.05\%$ | $4,200$ | $-8.03\text{ pp}$ | $1.00\%$ | **$82.18 \pm 0.75\%$** | **$71.17 \pm 1.34\%$** | **$+7.64\text{ pp}$** |
| **`resnet`** | `same_real_global` (`FiLM`) | 5 | $0.2111$ | $92.13\%$ | $3,900$ | $-6.98\text{ pp}$ | $1.26\%$ | $79.93 \pm 1.35\%$ | $67.98 \pm 1.24\%$ | $+2.30\text{ pp}$ |
| **`resnet`** | `same_real_spatial` | 5 | $0.0027$ | $99.92\%$ | $9,500$ | $+0.13\text{ pp}$ | **$0.03\%$** | **$99.81 \pm 0.03\%$** | **$99.59 \pm 0.05\%$** | **$+2.32\text{ pp}$** |
| **`convnext`** | `plain` | 5 | $0.3931$ | $84.65\%$ | $9,100$ | $+1.98\text{ pp}$ | **$0.27\%$** | **$81.30 \pm 0.33\%$** | **$71.86 \pm 0.41\%$** | **$+30.53\text{ pp}$** |
| **`convnext`** | `same_cn2_spatial` | 5 | $0.4212$ | $83.29\%$ | $9,600$ | $+1.89\text{ pp}$ | **$0.19\%$** | $82.69 \pm 0.42\%$ | $73.11 \pm 0.39\%$ | $+11.57\text{ pp}$ |
| **`convnext`** | `same_real_global` (`FiLM`) | 5 | $0.2570$ | $90.10\%$ | $9,800$ | $+3.36\text{ pp}$ | **$0.34\%$** | $86.95 \pm 7.27\%$ | $82.33 \pm 10.40\%$ | $+20.41\text{ pp}$ |
| **`convnext`** | `same_real_spatial` | 5 | $0.0138$ | $99.51\%$ | $9,800$ | $+0.59\text{ pp}$ | **$0.08\%$** | $99.26 \pm 0.08\%$ | $98.69 \pm 0.15\%$ | $+10.66\text{ pp}$ |
| **`fno`** | `plain` | 5 | $0.0022$ | $99.95\%$ | $9,600$ | $+0.61\text{ pp}$ | **$0.13\%$** | $83.15 \pm 0.10\%$ | $71.53 \pm 0.34\%$ | $+0.66\text{ pp}$ |
| **`fno`** | `same_cn2_spatial` | 5 | $0.0036$ | $99.92\%$ | $7,700$ | $+0.54\text{ pp}$ | **$0.13\%$** | $83.82 \pm 0.16\%$ | $72.59 \pm 0.46\%$ | $+0.12\text{ pp}$ |
| **`fno`** | `same_real_global` (`FiLM`) | 5 | $0.0028$ | $99.93\%$ | $8,500$ | $+0.33\text{ pp}$ | **$0.14\%$** | $83.19 \pm 0.10\%$ | $71.84 \pm 0.30\%$ | (`93.98%` at `3e-4`) |
| **`fno`** | `same_real_spatial` | 5 | $0.0001$ | $100.00\%$ | $8,800$ | $+0.23\text{ pp}$ | **$0.02\%$** | $99.59 \pm 0.06\%$ | $99.18 \pm 0.12\%$ | $+0.46\text{ pp}$ |
| **`shufflenet`** | `plain` | 5 | $0.3351$ | $87.10\%$ | $7,600$ | $-7.46\text{ pp}$ | $1.60\%$ | $81.11 \pm 1.26\%$ | $69.73 \pm 1.77\%$ | $+18.54\text{ pp}$ |
| **`shufflenet`** | `same_cn2_spatial` | 5 | $0.2642$ | $89.91\%$ | $3,200$ | $-6.77\text{ pp}$ | $0.75\%$ | $76.31 \pm 1.35\%$ | $64.29 \pm 0.96\%$ | $+8.47\text{ pp}$ |
| **`shufflenet`** | `same_real_global` (`FiLM`) | 5 | $0.2737$ | $89.64\%$ | $7,200$ | $-4.99\text{ pp}$ | $1.50\%$ | $82.27 \pm 5.25\%$ | $70.97 \pm 9.39\%$ | $+1.72\text{ pp}$ |
| **`shufflenet`** | `same_real_spatial` | 5 | $0.0085$ | $99.70\%$ | $9,500$ | $+0.36\text{ pp}$ | **$0.04\%$** | $99.54 \pm 0.10\%$ | $99.21 \pm 0.16\%$ | $+14.41\text{ pp}$ |
| **`mixer`** | `plain` | 5 | $0.4736$ | $81.60\%$ | $9,700$ | $+1.91\text{ pp}$ | **$0.22\%$** | $80.52 \pm 0.99\%$ | $69.67 \pm 1.39\%$ | $+7.29\text{ pp}$ |
| **`mixer`** | `same_cn2_spatial` | 5 | $0.4937$ | $80.43\%$ | $9,400$ | $+1.62\text{ pp}$ | **$0.21\%$** | $81.02 \pm 0.32\%$ | $71.87 \pm 0.50\%$ | $+8.27\text{ pp}$ |
| **`mixer`** | `same_real_global` (`FiLM`) | 5 | $0.4628$ | $82.05\%$ | $9,300$ | $+2.23\text{ pp}$ | **$0.35\%$** | $80.69 \pm 0.48\%$ | $69.25 \pm 0.97\%$ | (`94.25%` at `3e-3`) |
| **`mixer`** | `same_real_spatial` | 5 | $0.0516$ | $98.07\%$ | $9,500$ | $+1.28\text{ pp}$ | **$0.11\%$** | $97.77 \pm 0.76\%$ | $97.33 \pm 0.64\%$ | $+3.24\text{ pp}$ |
| **`vmamba`** | `plain` | 5 | $2.2787$ | $20.93\%$ | $3,800$ | $+0.82\text{ pp}$ | $0.07\%$ | $22.95 \pm 27.95\%$ | $20.97 \pm 22.73\%$ | (`78.42%` at `5e-3`) |
| **`vmamba`** | `same_cn2_spatial` | 5 | $0.5705$ | $78.30\%$ | $10,000$ | $+3.17\text{ pp}$ | **$0.29\%$** | $78.69 \pm 0.51\%$ | $67.40 \pm 0.67\%$ | $+14.49\text{ pp}$ |
| **`vmamba`** | `same_real_global` (`AdaLN-Zero`) | 5 | $1.4166$ | $49.90\%$ | $6,400$ | $+2.78\text{ pp}$ | $0.42\%$ | $57.39 \pm 27.33\%$ | $48.57 \pm 23.22\%$ | (`91.10%` at `3e-3`) |
| **`vmamba`** | `same_real_spatial` | 5 | $0.0531$ | $98.28\%$ | $10,000$ | $+2.61\text{ pp}$ | **$0.36\%$** | $97.03 \pm 0.30\%$ | $96.49 \pm 0.36\%$ | $+14.30\text{ pp}$ |
| **`swin`** | `plain` | 5 | $1.4638$ | $46.07\%$ | $8,800$ | $+4.19\text{ pp}$ | $0.50\%$ | $45.90 \pm 10.71\%$ | $41.19 \pm 9.65\%$ | (`79.19%` at `1e-3`) |
| **`swin`** | `same_cn2_spatial` | 5 | $1.2909$ | $50.95\%$ | $8,800$ | $+5.14\text{ pp}$ | $0.78\%$ | $42.33 \pm 2.79\%$ | $39.73 \pm 2.58\%$ | (`80.17%` at `3e-4`) |
| **`swin`** | `same_real_global` (`AdaLN-Zero`) | 5 | $1.8515$ | $33.55\%$ | $5,800$ | $+7.81\text{ pp}$ | $1.07\%$ | $44.97 \pm 5.03\%$ | $40.89 \pm 5.63\%$ | (`93.86%` at `1e-3`) |
| **`swin`** | `same_real_spatial` | 5 | $0.4849$ | $80.00\%$ | $9,600$ | $+5.29\text{ pp}$ | $0.49\%$ | $70.94 \pm 7.60\%$ | $68.96 \pm 6.31\%$ | (`97.09%` at `3e-4`) |
| **`funnel_vit`** | `plain` | 5 | $1.4238$ | $46.50\%$ | $8,700$ | $+3.35\text{ pp}$ | $0.35\%$ | $34.97 \pm 1.24\%$ | $35.29 \pm 2.17\%$ | (`79.86%` at `1e-3`) |
| **`funnel_vit`** | `same_cn2_spatial` | 5 | $1.0819$ | $59.75\%$ | $9,300$ | $+2.72\text{ pp}$ | $0.56\%$ | $49.83 \pm 3.47\%$ | $43.07 \pm 3.63\%$ | (`80.22%` at `3e-4`) |
| **`funnel_vit`** | `same_real_global` (`AdaLN-Zero`) | 5 | $1.5438$ | $43.87\%$ | $7,800$ | $+8.58\text{ pp}$ | $1.40\%$ | $40.88 \pm 18.50\%$ | $38.32 \pm 16.75\%$ | (`92.77%` at `1e-3`) |
| **`funnel_vit`** | `same_real_spatial` | 5 | $0.2745$ | $89.49\%$ | $9,700$ | $+5.75\text{ pp}$ | $0.52\%$ | $81.45 \pm 1.06\%$ | $79.13 \pm 0.97\%$ | (`98.02%` at `3e-4`) |
| **`vit`** | `plain` | 5 | $1.3606$ | $48.76\%$ | $8,000$ | $+2.10\text{ pp}$ | $0.47\%$ | $37.71 \pm 1.65\%$ | $38.31 \pm 1.45\%$ | (`79.37%` at `3e-4`) |
| **`vit`** | `same_cn2_spatial` | 5 | $1.0824$ | $59.74\%$ | $8,800$ | $+3.36\text{ pp}$ | $0.53\%$ | $48.93 \pm 4.13\%$ | $42.53 \pm 2.91\%$ | (`80.10%` at `3e-4`) |
| **`vit`** | `same_real_global` (`AdaLN-Zero`) | 5 | $1.4484$ | $46.14\%$ | $7,700$ | $+5.62\text{ pp}$ | $1.44\%$ | $39.14 \pm 11.59\%$ | $40.31 \pm 9.29\%$ | (`92.72%` at `1e-3`) |
| **`vit`** | `same_real_spatial` | 5 | $0.2902$ | $89.14\%$ | $9,800$ | $+4.92\text{ pp}$ | $0.92\%$ | $79.26 \pm 3.75\%$ | $77.21 \pm 3.79\%$ | (`98.05%` at `3e-4`) |

### Key Conclusions from the 10,000-Step Convergence Audit (`1,100 / 1,100` Core Runs Across All 6 Learning Rates):
1. **Why 2,000-Step `plain` Accuracy Was Lower Across Backbones:**
   - With `num_steps = 10000` (`warmup_steps = 500` + cosine decay across all 6 learning rates $\eta \in \{10^{-4}, 3\times 10^{-4}, 10^{-3}, 3\times 10^{-3}, 5\times 10^{-3}, 10^{-2}\}$, $N=5$ seeds), unconditioned (`plain`) models gain **$+8.00\text{ to }+30.53\text{ pp}$**, converging into a tight band of **$\mathbf{78.42\%\text{--}84.59\%}$** across all 10 backbones (`fno`: **$84.59 \pm 0.21\%$** at `3e-4`; `cnn`: **$82.45 \pm 0.35\%$** at `1e-2`; `shufflenet`: **$82.31 \pm 0.57\%$** at `3e-3`; `resnet`: **$82.15 \pm 1.73\%$** at `1e-2`; `convnext`: **$81.30 \pm 0.33\%$** at `1e-2`; `mixer`: **$81.23 \pm 0.43\%$** at `5e-3`; `funnel_vit`: **$79.86 \pm 0.27\%$** at `1e-3`; `vit`: **$79.37 \pm 0.29\%$** at `3e-4`; `swin`: **$79.19 \pm 0.29\%$** at `1e-3`; `vmamba`: **$78.42 \pm 0.78\%$** at `5e-3`).
2. **Conditioned Models Also Improve Dramatically and Maintain a $+15.0\text{ to }+19.5\text{ pp}$ Lead at 10,000 Steps (`+25.4 to +29.9 pp` in Strong Turbulence):**
   - At 10,000 steps ($N=5$ seeds), **both** `same_real_global` (`FiLM` / `AdaLN-Zero`) and `same_real_spatial` (`channel_concat`) reach substantially higher accuracies from scratch:
     - **`same_real_global` (`FiLM` / `AdaLN-Zero`)** jumps by **$+9.9\text{ to }+26.5\text{ pp}$**, reaching **$\mathbf{91.10\%\text{--}95.06\%}$** overall (`resnet`: **$95.06 \pm 0.76\%$** at `3e-3`; `shufflenet`: **$94.97 \pm 0.31\%$** at `3e-3`; `mixer`: **$94.25 \pm 0.29\%$** at `3e-3`; `fno`: **$93.98 \pm 0.17\%$** at `3e-4`; `swin`: **$93.86 \pm 0.47\%$** at `1e-3`; `cnn`: **$93.68 \pm 0.33\%$** at `1e-3`; `convnext`: **$93.01 \pm 0.50\%$** at `5e-3`; `funnel_vit`: **$92.77 \pm 0.52\%$** at `1e-3`; `vit`: **$92.72 \pm 0.56\%$** at `1e-3`; `vmamba`: **$91.10 \pm 1.02\%$** at `3e-3`).
     - **`same_real_spatial` (`channel_concat`)** reaches **$\mathbf{97.09\%\text{--}99.81\%}$** across all 10 backbones (`resnet`: **$99.81 \pm 0.03\%$** at `1e-2` / **$99.81 \pm 0.04\%$** at `3e-3`; `fno`: **$99.61 \pm 0.07\%$** at `5e-3`; `shufflenet`: **$99.57 \pm 0.03\%$** at `5e-3`; `cnn`: **$99.50 \pm 0.08\%$** at `5e-3`; `convnext`: **$99.46 \pm 0.07\%$** at `5e-3`; `mixer`: **$98.61 \pm 0.17\%$** at `1e-3`; `vit`: **$98.05 \pm 0.22\%$** at `3e-4`; `funnel_vit`: **$98.02 \pm 0.34\%$** at `3e-4`; `vmamba`: **$97.89 \pm 0.42\%$** at `5e-3`; `swin`: **$97.09 \pm 0.56\%$** at `3e-4`).
3. **Asymptotic Plateau Verification (`ValStd(8.5k--10k)`):**
   - Across all 220 cells (**`1,100 / 1,100`** completed runs across `lr=1e-4`, `lr=3e-4`, `lr=1e-3`, `lr=3e-3`, `lr=5e-3`, and `lr=1e-2`), the validation accuracy standard deviation over the final 1,500 steps ($8,500\text{--}10,000$) as cosine decay approaches $\eta_{\min}$ is **$0.01\%\text{ to }1.61\%$** (median **$0.29\%$**), confirming that every model has reached a stable asymptotic plateau by step $10,000$.

---

## 9. Classical Pilot-Aided Baselines, Physical Scope Audit, and Methodological Considerations [Legacy — Aliased 500×500]

To cross-check the independent premise review in [`pilot_premise_review.md`](file:///home/lzepedanunez_google_com/.gemini/antigravity/brain/00e42769-f63f-47ea-9408-077cee83e943/pilot_premise_review.md) ([Atmospheric Communications Pilot Beam Review](conversation://00e42769-f63f-47ea-9408-077cee83e943)), we evaluated zero-parameter classical pilot-aided signal-processing baselines on the exact held-out test split (`data/v2/study50_pilots/test/*.h5`, 9,750 samples across all 13 $C_n^2$ levels / 3,000 samples across the top 4 strong-turbulence levels) and audited the physical simulator and evaluation protocol.

### 9.1 Classical Non-Learned Pilot-Aided Baselines vs. Learned Neural Conditioning

For any turbulence realization $r$, let $P_{r, i}(x, y) = |\psi_{r, i}(x, y)|^2$ ($i \in \{1, 2, 3, 4\}$) denote the 4 received single-mode basis pilot intensities for OAM modes $(p, \ell) \in \{(0, 1), (1, 4), (0, -6), (1, 9)\}$. For a transmitted subset symbol $S \subseteq \{1, 2, 3, 4\}$ ($1 \le |S| \le 4$, 15 classes total) with jittered modal weights $c_i = \frac{1}{\sqrt{|S|}}(1 + \delta a_i)e^{j\delta\phi_i}$, linearity of wave propagation through the refractive-index volume $\delta n(x, y, z)$ implies:
$$I_{r, S}(x, y) = \left|\sum_{i \in S} c_i \psi_{r, i}(x, y)\right|^2 = \underbrace{\sum_{i \in S} |c_i|^2 P_{r, i}(x, y)}_{\text{Incoherent sum of pilot intensities}} + \underbrace{2 \sum_{\substack{i < j \\ i, j \in S}} \operatorname{Re}\!\left(c_i c_j^* \psi_{r, i}(x, y)\psi_{r, j}^*(x, y)\right)}_{\text{Coherent spatial interference cross-terms}}.$$

We evaluated two classical, zero-training-parameter pilot-aided decoders across all 9,750 test samples:
1. **Classical Incoherent Subset Template Matcher**: Forms the 15 candidate subset templates $\hat{T}_{r, S}(x, y) = \frac{1}{|S|}\sum_{i \in S} P_{r, i}(x, y)$ directly from that realization's 4 received pilots and predicts $\arg\max_S \frac{\langle I_{\text{target}}, \hat{T}_{r, S}\rangle}{\|I_{\text{target}}\|_2 \|\hat{T}_{r, S}\|_2}$ (or minimum $\ell_2$ distance after `per_image_zscore`).
2. **Classical 4-Pilot Linear Least-Squares + Cosine Matcher**: Solves the per-realization non-negative/ordinary linear least-squares problem $\hat{\alpha} = \arg\min_{\alpha \in \mathbb{R}^4} \|I_{\text{target}} - \sum_{i=1}^4 \alpha_i P_{r, i}\|_2^2$ and selects the class indicator vector $v_S \in \{0, 1\}^4 / \sqrt{|S|}$ maximizing cosine similarity with $\max(\hat{\alpha}, 0)$.

| Decoder / Model Family | Input Normalization | Trainable Params | Single-Mode Classes ($|S|=1$, 4 classes, 2,600 samples) | Multi-Mode Coherent Classes ($|S|\ge 2$, 11 classes, 7,150 samples) | Overall Test Accuracy (`test/all_cn2`, 9,750 samples) | Strong-Turbulence Accuracy (Top 4 $C_n^2$, 3,000 samples) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical Incoherent Template Matcher** | `per_image_zscore` | 0 | **$100.00\%$** | $71.09\%$ | $78.80\%$ | $76.07\%$ |
| **Classical 4-Pilot Linear Least-Squares** | `per_image_zscore` | 0 | **$100.00\%$** | $75.15\%$ | $81.77\%$ | $81.23\%$ |
| **Classical 4-Pilot Linear Least-Squares** | Raw intensity | 0 | **$100.00\%$** | $83.96\%$ | $88.24\%$ | $85.07\%$ |
| **Classical Incoherent Template Matcher** | Raw intensity | 0 | **$100.00\%$** | $85.67\%$ | $89.49\%$ | $86.43\%$ |
| **Best Learned `plain` (`fno`, 10k steps)** | `per_image_zscore` | 9.47M | — | — | $84.59 \pm 0.21\%$ | $73.82 \pm 0.47\%$ |
| **Best Learned `same_real_global` (`resnet FiLM`, 10k)** | `per_image_zscore` | 3.08M | — | — | **$95.06 \pm 0.76\%$** | **$92.06 \pm 1.57\%$** |
| **Best Learned `same_real_spatial` (`resnet Concat`, 10k)** | `per_image_zscore` | 2.78M | — | — | **$99.81 \pm 0.03\%$** | **$99.61 \pm 0.09\%$** |

**Key Physical & Algorithmic Takeaways:**
- **Why classical pilot template matching gets $100.00\%$ on single-mode classes ($|S|=1$) but stalls at $71.09\%\text{--}85.67\%$ on multi-mode classes ($|S|\ge 2$):** For single-mode classes ($|S|=1$), the coherent cross-term vanishes identically and $I_{r,\{i\}}(x,y) \propto P_{r,i}(x,y)$ regardless of amplitude/phase jitter, making classical pilot matching exact in the noiseless regime. For multi-mode superpositions ($|S|\ge 2$), however, the coherent interference cross-term $2\sum_{i<j}\operatorname{Re}(c_i c_j^* \psi_{r,i}\psi_{r,j}^*)$ redistributes intensity across constructive/destructive interference fringes that are non-linear in the intensity-only pilots $P_{r,i} = |\psi_{r,i}|^2$.
- **Why learned neural conditioning (`same_real_global` and `same_real_spatial`) beats classical pilot decoders by $+10.3\text{ to }+18.0\text{ pp}$:** On the exact same `per_image_zscore` inputs used by the neural networks, learned `same_real_global` (`FiLM`/`AdaLN-Zero`, up to **$95.06\%$** overall / **$92.06\%$** strong) beats the classical 4-pilot least-squares decoder ($81.77\%$ / $81.23\%$) by **$+13.29\text{ pp}$** overall, and learned `same_real_spatial` (`channel_concat`, up to **$99.81\%$** overall / **$99.61\%$** strong) beats it by **$+18.04\text{ pp}$** overall (**$+18.38\text{ pp}$** in strong turbulence) — and even beats the raw-intensity classical template matcher ($89.49\%$ / $86.43\%$) by **$+10.32\text{ pp}$** overall and **$+13.18\text{ pp}$** in strong turbulence.

### 9.2 Physical Scope & System-Design Considerations
1. **Physical Medium & Propagation Regime ([`csc/generate/config.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/csc/generate/config.py)):**
   - The synthetic dataset models a **2.5 m laboratory water-tank / underwater optical turbulence channel** ($n_0 = 1.33$, $L = 2.5\text{ m}$, $n_z = 100$ screens, $\lambda = 632.8\text{ nm}$, $w_0 = 3\text{ mm}$, $L_0 = 2\text{ cm}$, $l_0 = 1\text{ mm}$, $C_n^2 \in [4.4\times 10^{-10}, 8.0\times 10^{-8}]\text{ m}^{-2/3}$) rather than a kilometer-scale free-space atmospheric link. The strong-turbulence regime ($C_n^2 \in [6.0, 8.0]\times 10^{-8}\text{ m}^{-2/3}$ in water over $2.5\text{ m}$) produces severe multi-speckle scintillation and vortex breakup analogous to strong atmospheric propagation, while keeping split-step Fourier simulation tractable at $500 \times 500$ resolution.
2. **Detector Noise & Dynamic Range:**
   - The current `study50_pilots` benchmark records noiseless intensity $I = |\psi|^2$ after $10\times 10$ spatial binning (with stochastic transmit modal jitter $\sigma_{\text{amp}} = 0.15$, $\sigma_\phi = 0.3\text{ rad}$). Evaluating robustness under finite photon-counting shot noise (Poisson), camera readout noise (Gaussian), and finite ADC bit depth is a natural next extension.
3. **Pilot Multiplexing Overhead vs. Spectral Efficiency ($K \in \{1, 2, 3, 4\}$):**
   - Transmitting $K=4$ orthogonal basis pilots per coherence block incurs a $4:1$ pilot-to-data overhead if pilots are sent for every single data symbol, or minimal amortized overhead when 4 pilot frames are shared across an entire frame of data symbols within a single turbulence coherence time $\tau_0$ ($\sim 1\text{--}10\text{ ms}$, corresponding to thousands of GHz-rate optical symbols per pilot block). Moreover, our variable-$K$ scaling study (Section 4) shows that just **$K=2$ pilots** already recover **$96.41\%$** test accuracy on `fno` and **$90.15\%$** on `resnet`.
4. **Frozen-Turbulence Coherence Assumption ($\Delta t \ll \tau_0$):**
   - `scope="same_realization"` assumes that the $K$ pilots and target symbol propagate through the same refractive-index realization $\delta n(x, y, z)$. In hardware, this holds when pilots and data are time-division multiplexed within $\Delta t \ll \tau_0$ (or polarization/wavelength multiplexed within the chromatic/isoplanatic coherence bandwidth). Quantifying accuracy degradation under controlled phase-screen drift ($\Delta t / \tau_0 > 0$) between `same_realization` ($\Delta t = 0$) and `same_cn2` ($\Delta t \gg \tau_0$) is a valuable system-level sensitivity test.

### 9.3 Methodological Audit & Ongoing 10,000-Step 5-Seed Ablations
1. **Validation-Selected vs. Test-Selected Optimal Learning Rate in Section 1:**
   - In Section 1, each backbone's best 10k-step configuration across all 6 learning rates $\eta \in \{10^{-4}, 3\times 10^{-4}, 10^{-3}, 3\times 10^{-3}, 5\times 10^{-3}, 10^{-2}\}$ (and `warm_finetune` / `warm_frozen`) matches between validation selection (`val/all_cn2`) and test evaluation (`test/all_cn2`), with mean validation and test accuracies agreeing to within $< 0.25\text{ pp}$ across all 10 backbones.
2. **10,000-Step 5-Seed Ablation Sweeps (`scripts/run_all_10k_sweeps.sh`):**
   - Section 1, Section 3 (Table 3B), and Section 8 now report **100% completed 10,000-step 5-seed core sweeps across all 10 backbones and all 6 learning rates (`1,100 / 1,100` completed runs across `lr in {1e-4, 3e-4, 1e-3, 3e-3, 5e-3, 1e-2}`)** plus the **100% completed 10,000-step 5-seed Warm-Start sweeps (`310 / 310` completed runs across `warm_finetune` and `warm_frozen`, Wave 4)** (`1,410 / 1,410` 10k-step runs completed so far). Sections 2, 4, 5, and 6 currently report the initial **2,000-step** multi-seed sweeps (`N=5` in §§2 & 4, `N=2` in §5, `N=3` in §6), while the full **10,000-step 5-seed** extensions of conditioning mechanism & stage-selective modulation (`first`, `mid`, `last`, Wave 5), variable-$K$ (`K in 1..4`, Wave 6), and OOD strong-turbulence extrapolation (Wave 7) are actively running via [`scripts/run_all_10k_sweeps.sh`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/run_all_10k_sweeps.sh).

---

## 12. Conditioning Mechanisms & Stage-Selective Modulation (Experiment E1, 10k, N=5, lr=1e-3) [Legacy — Aliased 500×500]

All values below are computed from the 10,000-step 5-seed Wave 5 evaluations (`runs/pilot_study/all_per_image_zscore_10k_lr1e-3/**/eval/best/results.h5`) by [`scripts/paper/plot_mechanisms.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/plot_mechanisms.py). Each cell reports overall (`test/all_cn2`) / strong-turbulence (top 4 $C_n^2$ levels) test accuracy (\%, mean $\pm$ sample std, `ddof=1`, $N=5$ seeds).

### 12.1 Mechanism Ablation Across All 10 Backbones (`10,000 steps, lr=1e-3, N=5 seeds`)

| Backbone | `plain` (Overall / Strong) | `same_cn2_global` (Overall / Strong) | `same_cn2_spatial` (Overall / Strong) | `same_real_bn_adapt` (Overall / Strong) | `same_real_lora` (Overall / Strong) | `same_real_global` (Overall / Strong) | `same_real_spatial` (Overall / Strong) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cnn` (CNN-3) | $77.03 \pm 0.65$ / $63.56 \pm 0.67$ | $81.58 \pm 0.70$ / $72.19 \pm 1.06$ | $81.41 \pm 0.39$ / $70.53 \pm 0.59$ | $76.05 \pm 0.20$ / $62.38 \pm 0.52$ | $88.12 \pm 1.12$ / $81.84 \pm 1.04$ | $93.68 \pm 0.37$ / $90.81 \pm 0.66$ | $99.00 \pm 0.15$ / $98.40 \pm 0.28$ |
| `resnet` (ResNet-18 (GN)) | $80.29 \pm 0.87$ / $69.31 \pm 0.53$ | $78.52 \pm 1.66$ / $67.59 \pm 2.94$ | $81.87 \pm 1.02$ / $70.95 \pm 1.76$ | $79.50 \pm 0.92$ / $67.89 \pm 1.07$ | $90.79 \pm 0.93$ / $86.13 \pm 1.77$ | $94.85 \pm 0.37$ / $91.73 \pm 0.53$ | $99.66 \pm 0.07$ / $99.45 \pm 0.22$ |
| `convnext` (ConvNeXt-F) | $74.25 \pm 0.47$ / $66.26 \pm 0.63$ | $74.09 \pm 0.79$ / $66.63 \pm 0.83$ | $79.80 \pm 0.28$ / $71.03 \pm 0.63$ | $79.51 \pm 0.70$ / $70.31 \pm 0.47$ | $84.47 \pm 0.87$ / $82.52 \pm 0.81$ | $87.99 \pm 0.76$ / $85.87 \pm 0.83$ | $98.68 \pm 0.13$ / $98.16 \pm 0.22$ |
| `shufflenet` (ShuffleNet-V2) | $78.40 \pm 0.96$ / $65.79 \pm 2.55$ | $80.69 \pm 0.74$ / $70.99 \pm 1.22$ | $79.82 \pm 0.42$ / $70.04 \pm 0.27$ | $78.60 \pm 1.31$ / $66.59 \pm 2.19$ | $91.07 \pm 0.92$ / $87.28 \pm 1.21$ | $94.29 \pm 0.11$ / $91.62 \pm 0.25$ | $98.42 \pm 0.22$ / $97.86 \pm 0.37$ |
| `fno` (FNO-2D) | $84.26 \pm 0.47$ / $73.17 \pm 1.12$ | $84.05 \pm 0.16$ / $73.22 \pm 0.47$ | $85.53 \pm 0.18$ / $75.34 \pm 0.25$ | $84.22 \pm 0.28$ / $73.34 \pm 0.75$ | $90.72 \pm 0.29$ / $85.43 \pm 0.63$ | $93.60 \pm 0.36$ / $89.69 \pm 0.60$ | $99.59 \pm 0.04$ / $99.17 \pm 0.07$ |
| `mixer` (MLP-Mixer) | $80.88 \pm 0.35$ / $69.74 \pm 0.87$ | $82.43 \pm 0.45$ / $72.50 \pm 0.65$ | $81.50 \pm 0.39$ / $72.45 \pm 0.73$ | $78.95 \pm 0.91$ / $67.39 \pm 1.04$ | $92.77 \pm 0.73$ / $89.81 \pm 1.10$ | $94.10 \pm 0.28$ / $91.09 \pm 0.41$ | $98.61 \pm 0.19$ / $98.07 \pm 0.20$ |
| `vit` (ViT-Tiny) | $79.17 \pm 0.18$ / $69.10 \pm 0.40$ | $79.40 \pm 0.83$ / $70.88 \pm 1.43$ | $79.36 \pm 0.88$ / $69.83 \pm 0.64$ | $61.80 \pm 2.50$ / $54.77 \pm 0.83$ | $85.63 \pm 4.35$ / $80.61 \pm 6.69$ | $92.72 \pm 0.63$ / $90.30 \pm 0.82$ | $97.26 \pm 0.55$ / $97.22 \pm 0.51$ |
| `swin` (Swin-Tiny) | $79.19 \pm 0.33$ / $69.66 \pm 0.50$ | $81.00 \pm 0.41$ / $72.83 \pm 0.64$ | $79.72 \pm 0.36$ / $70.29 \pm 0.77$ | $78.71 \pm 0.35$ / $69.67 \pm 0.42$ | $85.53 \pm 3.62$ / $80.82 \pm 6.17$ | $93.86 \pm 0.53$ / $91.73 \pm 0.78$ | $97.08 \pm 0.47$ / $96.43 \pm 0.20$ |
| `funnel_vit` (Funnel-ViT) | $79.86 \pm 0.31$ / $70.11 \pm 0.67$ | $78.90 \pm 0.50$ / $70.72 \pm 1.27$ | $79.35 \pm 0.65$ / $70.04 \pm 0.76$ | $63.69 \pm 4.11$ / $54.11 \pm 3.29$ | $84.50 \pm 4.40$ / $77.87 \pm 7.21$ | $92.77 \pm 0.58$ / $90.45 \pm 1.05$ | $97.33 \pm 0.18$ / $97.27 \pm 0.23$ |
| `vmamba` (VMamba) | $76.70 \pm 0.79$ / $66.33 \pm 1.78$ | $77.17 \pm 0.28$ / $67.67 \pm 1.19$ | $78.62 \pm 0.28$ / $67.98 \pm 0.95$ | $74.60 \pm 0.46$ / $63.78 \pm 0.56$ | $85.74 \pm 4.62$ / $81.19 \pm 7.04$ | $90.86 \pm 0.91$ / $87.69 \pm 1.56$ | $97.50 \pm 0.28$ / $97.21 \pm 0.17$ |

### 12.2 Stage-Selective Feature Modulation (`first`, `mid`, `last`, `all`, `10,000 steps, lr=1e-3, N=5 seeds`)

| Backbone | `plain` (Overall / Strong) | `same_real_global_first` (Overall / Strong) | `same_real_global_mid` (Overall / Strong) | `same_real_global_last` (Overall / Strong) | `same_real_global` (`all`, Overall / Strong) | `same_real_spatial` (Overall / Strong) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cnn` (CNN-3) | $77.03 \pm 0.65$ / $63.56 \pm 0.67$ | $92.90 \pm 0.32$ / $90.36 \pm 0.85$ | $92.81 \pm 0.57$ / $90.15 \pm 0.57$ | $92.24 \pm 0.55$ / $88.74 \pm 0.96$ | $93.68 \pm 0.37$ / $90.81 \pm 0.66$ | $99.00 \pm 0.15$ / $98.40 \pm 0.28$ |
| `resnet` (ResNet-18 (GN)) | $80.29 \pm 0.87$ / $69.31 \pm 0.53$ | $94.48 \pm 0.44$ / $91.29 \pm 0.53$ | $94.71 \pm 0.37$ / $91.89 \pm 0.58$ | $92.70 \pm 1.25$ / $89.28 \pm 1.65$ | $94.85 \pm 0.37$ / $91.73 \pm 0.53$ | $99.66 \pm 0.07$ / $99.45 \pm 0.22$ |
| `convnext` (ConvNeXt-F) | $74.25 \pm 0.47$ / $66.26 \pm 0.63$ | $86.86 \pm 0.93$ / $84.57 \pm 0.58$ | $88.37 \pm 0.68$ / $86.56 \pm 0.73$ | $86.51 \pm 0.91$ / $84.16 \pm 0.98$ | $87.99 \pm 0.76$ / $85.87 \pm 0.83$ | $98.68 \pm 0.13$ / $98.16 \pm 0.22$ |
| `shufflenet` (ShuffleNet-V2) | $78.40 \pm 0.96$ / $65.79 \pm 2.55$ | $93.52 \pm 0.39$ / $90.77 \pm 0.75$ | $93.47 \pm 0.45$ / $90.75 \pm 0.68$ | $93.90 \pm 0.21$ / $91.20 \pm 0.23$ | $94.29 \pm 0.11$ / $91.62 \pm 0.25$ | $98.42 \pm 0.22$ / $97.86 \pm 0.37$ |
| `fno` (FNO-2D) | $84.26 \pm 0.47$ / $73.17 \pm 1.12$ | $94.86 \pm 0.17$ / $91.78 \pm 0.50$ | $95.23 \pm 0.16$ / $92.55 \pm 0.44$ | $93.45 \pm 0.35$ / $90.29 \pm 0.59$ | $93.60 \pm 0.36$ / $89.69 \pm 0.60$ | $99.59 \pm 0.04$ / $99.17 \pm 0.07$ |
| `mixer` (MLP-Mixer) | $80.88 \pm 0.35$ / $69.74 \pm 0.87$ | $94.11 \pm 0.35$ / $91.09 \pm 0.63$ | $94.20 \pm 0.38$ / $91.42 \pm 0.58$ | $93.74 \pm 0.36$ / $90.79 \pm 0.72$ | $94.10 \pm 0.28$ / $91.09 \pm 0.41$ | $98.61 \pm 0.19$ / $98.07 \pm 0.20$ |
| `vit` (ViT-Tiny) | $79.17 \pm 0.18$ / $69.10 \pm 0.40$ | $92.38 \pm 0.25$ / $89.62 \pm 0.67$ | $91.63 \pm 0.97$ / $88.93 \pm 1.30$ | $90.81 \pm 1.92$ / $87.83 \pm 1.69$ | $92.72 \pm 0.63$ / $90.30 \pm 0.82$ | $97.26 \pm 0.55$ / $97.22 \pm 0.51$ |
| `swin` (Swin-Tiny) | $79.19 \pm 0.33$ / $69.66 \pm 0.50$ | $93.05 \pm 0.33$ / $90.60 \pm 0.45$ | $93.14 \pm 0.43$ / $90.59 \pm 0.68$ | $93.12 \pm 0.27$ / $90.78 \pm 0.42$ | $93.86 \pm 0.53$ / $91.73 \pm 0.78$ | $97.08 \pm 0.47$ / $96.43 \pm 0.20$ |
| `funnel_vit` (Funnel-ViT) | $79.86 \pm 0.31$ / $70.11 \pm 0.67$ | $92.34 \pm 0.34$ / $89.94 \pm 0.58$ | $92.64 \pm 0.97$ / $90.13 \pm 0.98$ | $92.72 \pm 0.24$ / $89.81 \pm 0.20$ | $92.77 \pm 0.58$ / $90.45 \pm 1.05$ | $97.33 \pm 0.18$ / $97.27 \pm 0.23$ |
| `vmamba` (VMamba) | $76.70 \pm 0.79$ / $66.33 \pm 1.78$ | $89.80 \pm 0.52$ / $86.53 \pm 1.07$ | $89.98 \pm 0.94$ / $86.61 \pm 1.42$ | $89.28 \pm 0.64$ / $86.96 \pm 0.86$ | $90.86 \pm 0.91$ / $87.69 \pm 1.56$ | $97.50 \pm 0.28$ / $97.21 \pm 0.17$ |

### 12.3 ViT Attention-Native Conditioning (`xattn_rope` and `token_concat`, `10,000 steps, lr=1e-3, N=5 seeds`)

| ViT Conditioning Arm | Overall Test Accuracy (\%) | Strong-Turbulence Test Accuracy (\%) |
| :--- | :---: | :---: |
| `vit / plain` | $79.17 \pm 0.18$ | $69.10 \pm 0.40$ |
| `vit / same_cn2_global` | $79.40 \pm 0.83$ | $70.88 \pm 1.43$ |
| `vit / same_cn2_spatial` | $79.36 \pm 0.88$ | $69.83 \pm 0.64$ |
| `vit / same_real_lora` | $85.63 \pm 4.35$ | $80.61 \pm 6.69$ |
| `vit / same_real_global` | $92.72 \pm 0.63$ | $90.30 \pm 0.82$ |
| `vit / same_real_spatial` | $97.26 \pm 0.55$ | $97.22 \pm 0.51$ |
| `vit / same_cn2_xattn_rope` (Same-$C_n^2$ Cross-Attn (RoPE)) | $80.38 \pm 0.37$ | $72.81 \pm 1.04$ |
| `vit / same_real_xattn_rope` (Same-realization Cross-Attn (RoPE)) | $87.40 \pm 0.85$ | $84.11 \pm 1.39$ |
| `vit / same_real_token_concat` (Same-realization Token Concat) | $96.95 \pm 1.61$ | $96.65 \pm 2.25$ |














