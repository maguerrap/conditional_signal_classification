# Pilot Conditioning Study: Verified Experimental Results

> [!IMPORTANT]
> **Paper Dataset (`data/v2/study50_pilots_hrmix/manifest.json`):** Every result in this document and in `optics_letters/arxiv/arxiv_main.tex` is evaluated on the uniform $1000 \times 1000 \times 200$ dataset ($\Delta x = 0.05\text{ mm}$, $\Delta z = 1.25\text{ cm}$, PML $= 80\text{ px}$, `sensor_pool = 20`, yielding $50 \times 50$ detector pixels of $1\text{ mm}$) across all 13 $C_n^2$ levels (plus partial-coherence variants `data/v2/study50_pilots_hrmix_rho*/manifest.json`), using validation-selected learning rates in `configs/sweeps/best_lrs.json`.

**Physical Channel Model (`csc/generate/config.py`, `csc/generate/medium.py`):** 2.5 m laboratory water-tank / underwater optical turbulence link ($n_0 = 1.33$, $L = 2.5\text{ m}$ across $n_z = 200$ longitudinal steps at $\Delta z = 1.25\text{ cm}$, $1000 \times 1000$ transverse grid at $\Delta x = 0.05\text{ mm}$, $\lambda = 632.8\text{ nm}$, beam waist $w_0 = 3\text{ mm}$, outer scale $L_0 = 2\text{ cm}$, inner scale $l_0 = 1\text{ mm}$, transmit modal jitter $\sigma_{\text{amp}} = 0.15$, $\sigma_\phi = 0.3\text{ rad}$, intensity-only detection $I = |\psi|^2$ binned $20\times 20$ onto $50\times 50$ detector pixels; 13 $C_n^2 \in [4.4 \times 10^{-10}, 8.0 \times 10^{-8}]\text{ m}^{-2/3}$ defined in `csc/cn2.py`; 15 non-zero 4-mode Laguerre-Gaussian OAM superposition classes $(p, \ell) \in \{(0, 1), (1, 4), (0, -6), (1, 9)\}$; $K_{\max} = 4$ orthogonal single-mode basis pilots per realization).  
**Evaluation Split:** Held-out **Test Split** (`test/all_cn2` = **9,750 samples** across all 13 $C_n^2$ levels [$13 \times 50\text{ realizations} \times 15\text{ classes}$]; `Strong Turbulence` = **3,000 samples** across the top 4 levels $C_n^2 \in \{6.0, 7.0, 7.5, 8.0\} \times 10^{-8}\text{ m}^{-2/3}$; `train/all_cn2` = **39,000 samples**; `val/all_cn2` = **9,750 samples**).  
**Statistical Convention:** All sections report mean $\pm$ unbiased sample standard deviation (`ddof=1`) across $N = 5$ random seeds.

### Section Index

| Section | Title | Status in `optics_letters/arxiv/arxiv_main.tex` |
| :---: | :--- | :--- |
| **§10** | Turbulence Simulation Diagnostics & Resolution Verification (E6) | Appendix B.2.1 |
| **§11** | Shuffled-Pilot Null Test (E5, 10k, $N=5$) | Table 5 (`tab:null`) |
| **§13** | Pilot-Count Scaling $K \in \{0..4\}$ & Single-Pilot Identity (E2, 10k, $N=5$) | Fig. 14 (`fig:k_scaling`) & Appendix C.5 |
| **§14** | OOD Extrapolation to Unseen Strong Turbulence (E3, 10k, $N=5$) | Fig. 15 (`fig:extrap`) & Appendix C.5 |
| **§15** | Compute-Matched 20k Plain Control vs. Warm-Start (E4, $N=5$) | Fig. 12 (`fig:warmstart`), Table 3 (`tab:warmstart`) |
| **§16** | Core Strong-Turbulence Benchmark (E10, 10k, $N=5$) | Figs. 2, 9–10; Table 2 (`tab:main`) |
| **§17** | Partial Channel Decorrelation $\rho \in [0, 1]$ (E7, 10k, $N=5$) | Fig. 18 (`fig:rho`), Table 7 (`tab:rho`) |
| **§18** | Photon Budget & Detector Noise (E8, 10k, $N=5$) | Fig. 19 (`fig:photons`), Table 8 (`tab:photons`) |
| **§7** | Codebase Catalog (10 Registered Backbones & Conditioning Options) | Table 1 (`tab:arch_space`)
---

## Current Paper Results (Uniform $1000\times 1000\times 200$ Dataset: `study50_pilots_hrmix` & `study50_pilots_hrmix_rho*`)

All sections in this part (Sections 10, 11, and 13–18) report results on the uniform $1000\times 1000\times 200$ dataset (`data/v2/study50_pilots_hrmix/manifest.json` and `data/v2/study50_pilots_hrmix_rho*/manifest.json`) matching `optics_letters/arxiv/arxiv_main.tex`. Each section is auto-updated in place by its corresponding script under `scripts/paper/`.

---

## 10. Turbulence Simulation Diagnostics & Resolution Verification (Experiment E6)

All numbers in this section are computed programmatically from the physical split-step simulator ([`csc/generate/`](file:///home/lzepedanunez_google_com/conditional_signal_classification/csc/generate/)), the anti-aliased held-out test shards (`data/v2/study50_pilots_hrmix/manifest.json`), and the 10,000-step `plain` evaluations (`runs/pilot_study/all_per_image_zscore_10k_hrmix/*/plain/**/results.h5`) by [`scripts/paper/turbulence_diagnostics.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/turbulence_diagnostics.py) (LaTeX table snippet exported to [`optics_letters/figures/tables/turbulence_diagnostics.tex`](file:///home/lzepedanunez_google_com/conditional_signal_classification/optics_letters/figures/tables/turbulence_diagnostics.tex)).

### 10.1 Nominal Kolmogorov Regime, Exact Discrete-Spectrum Phase Coherence ($c_j \equiv 1$), Scintillation, and `plain` Accuracy Across All 13 $C_n^2$ Levels

With propagation path $L = n_z \Delta z = 200 \times 0.0125\text{ m} = 2.5\text{ m}$, refractive index $n_0 = 1.33$, wavelength $\lambda = 632.8\text{ nm}$ ($k_0 = 2\pi / \lambda = 9.929\times 10^6\text{ rad/m}$, nominal Kolmogorov $\sigma_R^2 = 1.23\,C_n^2 k_0^{7/6} n_0^{-5/6} L^{11/6}$, $r_0 = (0.423\,k_0^2 C_n^2 L)^{-3/5}$), uniform transverse grid spacing $\Delta x = 0.05\text{ mm}$ ($1000\times 1000$, PML $= 80\text{ px}$, `sensor_pool = 20`, fixed $\Delta x_{\text{bin}} = 1.0\text{ mm}$, $50\times 50$ detector pixels), inner scale $l_0 = 1.0\text{ mm}$, and outer scale $L_0 = 2.0\text{ cm}$. With bijective midpoint plane indexing ($c_j \equiv 1$, `slice_var_factor = 1.0000` across all 13 levels):

| Shard | $C_n^2\;(\text{m}^{-2/3})$ | Grid $N$ | Nom. $\sigma_R^2$ | Nom. $r_0\;(\text{mm})$ | $r_0 / \Delta x$ | Emp. $r_c / \Delta x$ | $\text{rms}(\Delta\phi_{\text{path}})\;(\text{rad})$ | Unbinned $\sigma_I^2(\text{LG}_{0,1})$ | $1\text{ mm}$ Binned $\sigma_I^2(\text{LG}_{0,1})$ | Within-Class Cosine Sim. | LOO Centroid Acc. (\%) | 10-Backbone Mean `plain` Acc. (\%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `00` | $4.4\times 10^{-10}$ | `$1000^2$` | $0.33$ | $1.596$ | $31.92$ | — | $0.069$ | $0.162$ | $0.070$ | $0.9507$ | $98.27\%$ | **$99.68\%$** |
| `01` | $8.0\times 10^{-10}$ | `$1000^2$` | $0.61$ | $1.115$ | $22.30$ | — | $0.091$ | $0.290$ | $0.125$ | $0.9274$ | $98.27\%$ | **$99.53\%$** |
| `02` | $1.4\times 10^{-9}$ | `$1000^2$` | $1.06$ | $0.797$ | $15.94$ | — | $0.121$ | $0.507$ | $0.209$ | $0.8938$ | $97.73\%$ | **$99.20\%$** |
| `03` | $2.5\times 10^{-9}$ | `$1000^2$` | $1.89$ | $0.563$ | $11.26$ | $19.11$ | $0.165$ | $0.865$ | $0.334$ | $0.8482$ | $96.67\%$ | **$98.53\%$** |
| `04` | $4.4\times 10^{-9}$ | `$1000^2$` | $3.33$ | $0.401$ | $8.02$ | $13.83$ | $0.215$ | $1.390$ | $0.502$ | $0.7991$ | $92.53\%$ | **$95.80\%$** |
| `05` | $8.0\times 10^{-9}$ | `$1000^2$` | $6.06$ | $0.280$ | $5.60$ | $10.15$ | $0.279$ | $1.593$ | $0.663$ | $0.7538$ | $83.87\%$ | **$90.55\%$** |
| `06` | $1.4\times 10^{-8}$ | `$1000^2$` | $10.60$ | $0.200$ | $4.00$ | $7.27$ | $0.376$ | $1.777$ | $0.713$ | $0.7282$ | $70.67\%$ | **$83.67\%$** |
| `07` | $2.5\times 10^{-8}$ | `$1000^2$` | $18.93$ | $0.141$ | $2.83$ | $5.23$ | $0.511$ | $1.670$ | $0.763$ | $0.7288$ | $55.07\%$ | **$74.01\%$** |
| `08` | $4.4\times 10^{-8}$ | `$1000^2$` | $33.33$ | $0.101$ | $2.01$ | $4.03$ | $0.659$ | $1.620$ | $0.725$ | $0.7403$ | $34.80\%$ | **$62.17\%$** |
| `09` | $6.0\times 10^{-8}$ | `$1000^2$` | $45.44$ | $0.084$ | $1.67$ | $3.38$ | $0.776$ | $1.592$ | $0.720$ | $0.7513$ | $31.73\%$ | **$54.87\%$** |
| `10` | $7.0\times 10^{-8}$ | `$1000^2$` | $53.02$ | $0.076$ | $1.52$ | $2.92$ | $0.900$ | $1.643$ | $0.650$ | $0.7570$ | $28.93\%$ | **$50.71\%$** |
| `11` | $7.5\times 10^{-8}$ | `$1000^2$` | $56.80$ | $0.073$ | $1.46$ | $2.85$ | $0.918$ | $1.551$ | $0.638$ | $0.7575$ | $26.80\%$ | **$48.46\%$** |
| `12` | $8.0\times 10^{-8}$ | `$1000^2$` | $60.59$ | $0.070$ | $1.41$ | $2.92$ | $0.900$ | $1.487$ | $0.603$ | $0.7595$ | $29.33\%$ | **$49.22\%$** |

### 10.2 Resolution Sensitivity Control (Production $1000^2 \times 200$ vs. $2\times$ Axial $n_z=400$ and $1.5\times$ Transverse $N=1500$)

To verify both axial ($n_z=200$ vs. $n_z=400$) and transverse ($N=1000, \Delta x=0.05\text{ mm}$ vs. $N=1500, \Delta x=0.033\text{ mm}$) convergence while keeping the physical $1\text{ mm}\times 1\text{ mm}$ sensor bin identical, we propagated $\text{LG}_{0,1}$ fields under three grid resolutions:

| Grid Configuration | $C_n^2 = 4.4\times 10^{-10}$ ($\sigma_{I,\text{bin}}^2$ / CosSim) | $C_n^2 = 1.4\times 10^{-8}$ ($\sigma_{I,\text{bin}}^2$ / CosSim) | $C_n^2 = 2.5\times 10^{-8}$ ($\sigma_{I,\text{bin}}^2$ / CosSim) | $C_n^2 = 4.4\times 10^{-8}$ ($\sigma_{I,\text{bin}}^2$ / CosSim) | $C_n^2 = 8.0\times 10^{-8}$ ($\sigma_{I,\text{bin}}^2$ / CosSim) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Production ($N=1000, \Delta x=0.05\text{ mm}, n_z=200$)** | $0.062$ / $0.9687$ ($r_0/\Delta x=31.92$) | $0.657$ / $0.7721$ ($r_0/\Delta x=4.00$) | $0.726$ / $0.7618$ ($r_0/\Delta x=2.83$) | $0.601$ / $0.7686$ ($r_0/\Delta x=2.01$) | $0.562$ / $0.7714$ ($r_0/\Delta x=1.41$) |
| **2x Axial ($N=1000, \Delta x=0.05\text{ mm}, n_z=400$)** | $0.061$ / $0.9712$ ($r_0/\Delta x=31.92$) | $0.749$ / $0.7506$ ($r_0/\Delta x=4.00$) | $0.775$ / $0.7383$ ($r_0/\Delta x=2.83$) | $0.726$ / $0.7468$ ($r_0/\Delta x=2.01$) | $0.575$ / $0.7944$ ($r_0/\Delta x=1.41$) |
| **1.5x Transverse ($N=1500, \Delta x=0.033\text{ mm}, n_z=200$)** | $0.063$ / $0.9685$ ($r_0/\Delta x=47.88$) | $0.635$ / $0.7785$ ($r_0/\Delta x=6.01$) | $0.697$ / $0.7550$ ($r_0/\Delta x=4.24$) | $0.631$ / $0.7484$ ($r_0/\Delta x=3.02$) | $0.499$ / $0.7857$ ($r_0/\Delta x=2.11$) |

### 10.3 Diagnosis & Verification Summary

- **Uniform `1000x1000x200` resolution:** Across all 13 $C_n^2$ levels (`slice_var_factor = 1.0000`), both the nominal Kolmogorov Fried parameter ($r_0 / \Delta x \ge 1.41$) and the exact discrete-spectrum path-integrated phase coherence length ($r_c / \Delta x \ge 2.87$, $D_\phi(\Delta x) \le 0.836\text{ rad}^2$, $\mathbb{P}(|\Delta\phi|>\pi) \le 0.0589\%$ at $8.0\times 10^{-8}$) remain well-resolved.
- **Monotonic unconditioned decay:** On `study50_pilots_hrmix`, 10-backbone mean `plain` accuracy decreases cleanly to **$49.22\%$** at $8.0\times 10^{-8}$ (LOO centroid accuracy **$29.33\%$**, within-class cosine similarity **$0.7595$**).
- **Resolution convergence:** At $C_n^2 = 8.0\times 10^{-8}$, production ($1000^2\times 200$, $\sigma_{I,\text{bin}}^2=0.562$, CosSim $0.7714$), $2\times$ axial ($1000^2\times 400$, $\sigma_{I,\text{bin}}^2=0.575$, CosSim $0.7944$), and $1.5\times$ transverse ($1500^2\times 200$, $\sigma_{I,\text{bin}}^2=0.499$, CosSim $0.7857$) agree cleanly across the saturation regime.
---

## 11. Shuffled-Pilot Null Test (Experiment E5, 10k, N=5, val-selected)

To verify that the gains of `same_real_global` (`FiLM` / `AdaLN-Zero`) and `same_real_spatial` (`channel_concat`) require pilots that traversed the *same* turbulence realization $\delta n(x, y, z)$ as the target symbol (rather than merely providing extra network activations or shard-level $C_n^2$ statistics), we evaluated all 100 validation-selected 10,000-step checkpoints ($10\text{ backbones} \times 2\text{ arms} \times 5\text{ seeds}$) under a batch-deranged pilot permutation (`csc-eval --shuffle-pilots`, ensuring $\text{realization\_id}(\pi(i)) \ne \text{realization\_id}(i)$ for every sample in every evaluation batch). Generated by [`scripts/paper/table_null.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/table_null.py) (`optics_letters/figures/tables/table_null.tex`).

| Backbone | `plain` Overall / Strong (\%) | `same_real_global` Matched Overall / Strong (\%) | `same_real_global` **Shuffled** Overall / Strong (\%) | `same_real_spatial` Matched Overall / Strong (\%) | `same_real_spatial` **Shuffled** Overall / Strong (\%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cnn` (CNN-3) | $78.18 \pm 0.41$ / $51.87 \pm 0.58$ | **$92.18 \pm 0.48$** / **$81.87 \pm 0.96$** | $71.30 \pm 0.64$ / $40.69 \pm 0.59$ | **$99.40 \pm 0.07$** / **$98.43 \pm 0.24$** | $45.02 \pm 1.51$ / $20.85 \pm 3.33$ |
| `resnet` (ResNet-18 (GN)) | $79.28 \pm 0.42$ / $53.85 \pm 1.05$ | **$93.24 \pm 0.80$** / **$84.03 \pm 2.00$** | $71.09 \pm 0.41$ / $41.42 \pm 0.16$ | **$99.65 \pm 0.09$** / **$99.03 \pm 0.27$** | $42.05 \pm 2.96$ / $19.37 \pm 2.39$ |
| `convnext` (ConvNeXt-F) | $78.06 \pm 0.34$ / $52.90 \pm 1.28$ | **$90.01 \pm 0.63$** / **$79.43 \pm 0.94$** | $69.02 \pm 0.82$ / $39.40 \pm 0.88$ | **$99.09 \pm 0.08$** / **$97.61 \pm 0.30$** | $54.81 \pm 0.67$ / $27.46 \pm 0.84$ |
| `shufflenet` (ShuffleNet-V2) | $78.47 \pm 1.48$ / $52.30 \pm 1.94$ | **$93.17 \pm 0.38$** / **$83.53 \pm 1.02$** | $70.66 \pm 0.39$ / $40.30 \pm 0.91$ | **$99.46 \pm 0.05$** / **$98.55 \pm 0.06$** | $40.62 \pm 4.38$ / $16.62 \pm 3.98$ |
| `fno` (FNO-2D) | $79.99 \pm 0.08$ / $51.65 \pm 0.49$ | **$91.51 \pm 0.32$** / **$77.70 \pm 0.98$** | $75.22 \pm 0.49$ / $43.21 \pm 1.10$ | **$99.49 \pm 0.04$** / **$98.63 \pm 0.12$** | $41.85 \pm 4.57$ / $15.77 \pm 4.04$ |
| `mixer` (MLP-Mixer) | $77.64 \pm 0.39$ / $50.59 \pm 0.75$ | **$92.25 \pm 0.32$** / **$82.07 \pm 0.63$** | $69.09 \pm 0.17$ / $38.37 \pm 0.54$ | **$98.43 \pm 0.30$** / **$96.70 \pm 0.45$** | $48.74 \pm 2.04$ / $19.96 \pm 3.64$ |
| `vit` (ViT-Tiny) | $75.22 \pm 0.12$ / $47.79 \pm 0.44$ | **$90.40 \pm 0.56$** / **$79.54 \pm 1.08$** | $69.39 \pm 0.26$ / $39.21 \pm 0.81$ | **$97.83 \pm 0.22$** / **$96.87 \pm 0.34$** | $37.86 \pm 1.03$ / $16.33 \pm 1.20$ |
| `swin` (Swin-Tiny) | $76.08 \pm 0.15$ / $48.93 \pm 0.38$ | **$91.82 \pm 0.30$** / **$81.09 \pm 0.49$** | $70.25 \pm 0.24$ / $40.33 \pm 0.32$ | **$96.41 \pm 0.52$** / **$94.17 \pm 0.48$** | $46.07 \pm 1.94$ / $18.13 \pm 1.22$ |
| `funnel_vit` (Funnel-ViT) | $75.79 \pm 0.40$ / $48.69 \pm 0.91$ | **$91.04 \pm 0.34$** / **$80.92 \pm 0.73$** | $69.29 \pm 0.25$ / $38.61 \pm 0.57$ | **$97.83 \pm 0.16$** / **$96.85 \pm 0.30$** | $37.95 \pm 0.87$ / $15.61 \pm 1.31$ |
| `vmamba` (VMamba) | $75.45 \pm 0.45$ / $49.57 \pm 0.31$ | **$88.22 \pm 1.03$** / **$75.39 \pm 2.02$** | $69.78 \pm 0.53$ / $40.25 \pm 0.30$ | **$97.50 \pm 0.26$** / **$95.69 \pm 0.80$** | $46.49 \pm 2.13$ / $21.07 \pm 2.69$ |
---

## 13. Pilot-Count Scaling $K \in \{0, 1, 2, 3, 4\}$ & Single-Pilot Identity (Experiment E2, 10k, N=5, val-selected)

> [!IMPORTANT]
> **Pilot selection convention for $K < 4$:** In Fixed-$K$ (E2a) and Variable-$K$ (E2b), `channel_concat` (`same_real_spatial`) takes the **first $K$ pilots in fixed basis order** ($\text{LG}_{0,1}$, then $\text{LG}_{1,4}$, then $\text{LG}_{0,-6}$, then $\text{LG}_{1,9}$), so $K=1$ `same_real_spatial` uses only the $\text{LG}_{0,1}$ pilot. Set-encoder arms (`same_real_global`) draw a uniform random subset of $K$ pilots. Experiment E2c (Section 13.3) isolates each individual basis pilot $p \in \{0, 1, 2, 3\}$ at $K=1$ for both arms.

### 13.1 Fixed-$K$ Dedicated Models (`CSC_PILOT_K_MAX=K, k_train=fixed`, 10k steps, $N=5$ seeds, val-selected LR)

| Backbone | Arm | $K=0$ (`plain`, Overall / Strong) | $K=1$ (Overall / Strong) | $K=2$ (Overall / Strong) | $K=3$ (Overall / Strong) | $K=4$ (Overall / Strong) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `cnn` (CNN-3) | `same_real_spatial` | $78.18 \pm 0.41$ / $51.87 \pm 0.58$ | $91.14 \pm 0.23$ / $80.20 \pm 1.03$ | $97.81 \pm 0.24$ / $94.29 \pm 0.50$ | $98.92 \pm 0.22$ / $97.13 \pm 0.57$ | $99.40 \pm 0.07$ / $98.43 \pm 0.24$ |
| `cnn` (CNN-3) | `same_real_global` | $78.18 \pm 0.41$ / $51.87 \pm 0.58$ | $82.99 \pm 0.55$ / $64.23 \pm 1.01$ | $88.19 \pm 0.33$ / $73.37 \pm 0.92$ | $90.29 \pm 0.38$ / $78.43 \pm 0.79$ | $92.18 \pm 0.48$ / $81.87 \pm 0.96$ |
| `resnet` (ResNet-18 (GN)) | `same_real_spatial` | $79.28 \pm 0.42$ / $53.85 \pm 1.05$ | $93.20 \pm 0.35$ / $83.85 \pm 0.65$ | $98.25 \pm 0.10$ / $95.34 \pm 0.28$ | $98.98 \pm 0.03$ / $97.23 \pm 0.08$ | $99.65 \pm 0.09$ / $99.03 \pm 0.27$ |
| `resnet` (ResNet-18 (GN)) | `same_real_global` | $79.28 \pm 0.42$ / $53.85 \pm 1.05$ | $79.43 \pm 1.34$ / $56.83 \pm 2.14$ | $87.33 \pm 1.54$ / $69.97 \pm 3.78$ | $91.92 \pm 0.74$ / $80.95 \pm 1.57$ | $93.24 \pm 0.80$ / $84.03 \pm 2.00$ |
| `convnext` (ConvNeXt-F) | `same_real_spatial` | $78.06 \pm 0.34$ / $52.90 \pm 1.28$ | $87.45 \pm 0.74$ / $72.19 \pm 1.96$ | $95.74 \pm 0.19$ / $89.53 \pm 0.57$ | $97.84 \pm 0.20$ / $94.64 \pm 0.32$ | $99.09 \pm 0.08$ / $97.61 \pm 0.30$ |
| `convnext` (ConvNeXt-F) | `same_real_global` | $78.06 \pm 0.34$ / $52.90 \pm 1.28$ | $82.03 \pm 0.58$ / $64.26 \pm 0.72$ | $86.24 \pm 0.85$ / $70.89 \pm 1.34$ | $88.65 \pm 0.32$ / $76.05 \pm 0.56$ | $90.01 \pm 0.63$ / $79.43 \pm 0.94$ |
| `shufflenet` (ShuffleNet-V2) | `same_real_spatial` | $78.47 \pm 1.48$ / $52.30 \pm 1.94$ | $91.01 \pm 0.49$ / $79.72 \pm 0.74$ | $97.62 \pm 0.35$ / $93.88 \pm 0.84$ | $98.68 \pm 0.27$ / $96.52 \pm 0.59$ | $99.46 \pm 0.05$ / $98.55 \pm 0.06$ |
| `shufflenet` (ShuffleNet-V2) | `same_real_global` | $78.47 \pm 1.48$ / $52.30 \pm 1.94$ | $84.37 \pm 1.09$ / $66.35 \pm 2.08$ | $89.28 \pm 0.52$ / $74.52 \pm 1.09$ | $91.85 \pm 0.36$ / $80.96 \pm 1.06$ | $93.17 \pm 0.38$ / $83.53 \pm 1.02$ |
| `fno` (FNO-2D) | `same_real_spatial` | $79.99 \pm 0.08$ / $51.65 \pm 0.49$ | $91.14 \pm 0.25$ / $78.18 \pm 0.49$ | $97.65 \pm 0.14$ / $93.51 \pm 0.35$ | $99.10 \pm 0.08$ / $97.49 \pm 0.27$ | $99.49 \pm 0.04$ / $98.63 \pm 0.12$ |
| `fno` (FNO-2D) | `same_real_global` | $79.99 \pm 0.08$ / $51.65 \pm 0.49$ | $82.84 \pm 0.72$ / $59.15 \pm 1.92$ | $87.59 \pm 0.29$ / $68.63 \pm 0.69$ | $90.02 \pm 0.32$ / $74.71 \pm 0.88$ | $91.51 \pm 0.32$ / $77.70 \pm 0.98$ |
| `mixer` (MLP-Mixer) | `same_real_spatial` | $77.64 \pm 0.39$ / $50.59 \pm 0.75$ | $87.65 \pm 0.38$ / $72.49 \pm 0.61$ | $95.91 \pm 0.20$ / $90.03 \pm 0.48$ | $98.17 \pm 0.04$ / $95.41 \pm 0.39$ | $98.43 \pm 0.30$ / $96.70 \pm 0.45$ |
| `mixer` (MLP-Mixer) | `same_real_global` | $77.64 \pm 0.39$ / $50.59 \pm 0.75$ | $83.96 \pm 0.58$ / $65.24 \pm 1.29$ | $88.73 \pm 0.54$ / $73.49 \pm 1.03$ | $90.94 \pm 0.54$ / $78.91 \pm 1.14$ | $92.25 \pm 0.32$ / $82.07 \pm 0.63$ |
| `vit` (ViT-Tiny) | `same_real_spatial` | $75.22 \pm 0.12$ / $47.79 \pm 0.44$ | $83.66 \pm 0.56$ / $66.47 \pm 0.62$ | $93.64 \pm 0.69$ / $86.75 \pm 1.28$ | $95.80 \pm 0.32$ / $91.97 \pm 0.25$ | $97.83 \pm 0.22$ / $96.87 \pm 0.34$ |
| `vit` (ViT-Tiny) | `same_real_global` | $75.22 \pm 0.12$ / $47.79 \pm 0.44$ | $81.50 \pm 0.33$ / $63.09 \pm 0.72$ | $87.02 \pm 0.38$ / $71.54 \pm 0.55$ | $89.13 \pm 0.26$ / $76.25 \pm 1.11$ | $90.40 \pm 0.56$ / $79.54 \pm 1.08$ |
| `swin` (Swin-Tiny) | `same_real_spatial` | $76.08 \pm 0.15$ / $48.93 \pm 0.38$ | $84.04 \pm 0.63$ / $66.11 \pm 1.17$ | $93.57 \pm 0.27$ / $86.05 \pm 0.61$ | $95.35 \pm 0.31$ / $90.72 \pm 0.50$ | $96.41 \pm 0.52$ / $94.17 \pm 0.48$ |
| `swin` (Swin-Tiny) | `same_real_global` | $76.08 \pm 0.15$ / $48.93 \pm 0.38$ | $83.05 \pm 0.43$ / $64.37 \pm 0.64$ | $88.43 \pm 0.57$ / $73.07 \pm 1.31$ | $90.24 \pm 0.51$ / $77.06 \pm 1.52$ | $91.82 \pm 0.30$ / $81.09 \pm 0.49$ |
| `funnel_vit` (Funnel-ViT) | `same_real_spatial` | $75.79 \pm 0.40$ / $48.69 \pm 0.91$ | $84.00 \pm 0.79$ / $67.13 \pm 1.12$ | $93.76 \pm 0.34$ / $87.01 \pm 0.61$ | $95.95 \pm 0.17$ / $92.13 \pm 0.35$ | $97.83 \pm 0.16$ / $96.85 \pm 0.30$ |
| `funnel_vit` (Funnel-ViT) | `same_real_global` | $75.79 \pm 0.40$ / $48.69 \pm 0.91$ | $81.70 \pm 0.26$ / $63.49 \pm 1.48$ | $86.73 \pm 0.98$ / $71.65 \pm 1.54$ | $89.68 \pm 0.79$ / $77.69 \pm 1.74$ | $91.04 \pm 0.34$ / $80.92 \pm 0.73$ |
| `vmamba` (VMamba) | `same_real_spatial` | $75.45 \pm 0.45$ / $49.57 \pm 0.31$ | $83.91 \pm 0.94$ / $66.89 \pm 1.69$ | $93.77 \pm 0.20$ / $85.97 \pm 0.33$ | $95.93 \pm 0.35$ / $90.69 \pm 0.64$ | $97.50 \pm 0.26$ / $95.69 \pm 0.80$ |
| `vmamba` (VMamba) | `same_real_global` | $75.45 \pm 0.45$ / $49.57 \pm 0.31$ | $80.16 \pm 1.07$ / $59.90 \pm 1.99$ | $84.80 \pm 0.73$ / $68.79 \pm 1.45$ | $87.21 \pm 0.31$ / $73.82 \pm 0.64$ | $88.22 \pm 1.03$ / $75.39 \pm 2.02$ |

### 13.2 Variable-$K$ Models Evaluated at $K \in \{0, 1, 2, 3, 4\}$ (`k_train=uniform`, 10k steps, $N=5$ seeds, val-selected LR)

| Backbone | Arm | $K=0$ (All-Masked, Overall / Strong) | $K=1$ (Overall / Strong) | $K=2$ (Overall / Strong) | $K=3$ (Overall / Strong) | $K=4$ (Overall / Strong) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `cnn` (CNN-3) | `same_real_spatial` | $8.66 \pm 3.86$ / $8.11 \pm 3.22$ | $88.32 \pm 0.87$ / $73.69 \pm 1.17$ | $96.40 \pm 0.33$ / $91.11 \pm 0.70$ | $97.81 \pm 0.20$ / $94.67 \pm 0.53$ | $98.37 \pm 0.08$ / $95.81 \pm 0.36$ |
| `cnn` (CNN-3) | `same_real_global` | $62.64 \pm 7.23$ / $50.42 \pm 1.70$ | $83.86 \pm 0.61$ / $65.29 \pm 0.84$ | $87.66 \pm 0.57$ / $72.13 \pm 0.95$ | $89.13 \pm 0.59$ / $75.93 \pm 1.19$ | $89.89 \pm 0.50$ / $77.51 \pm 1.31$ |
| `resnet` (ResNet-18 (GN)) | `same_real_spatial` | $9.34 \pm 3.16$ / $7.79 \pm 1.74$ | $90.45 \pm 0.53$ / $77.99 \pm 0.83$ | $97.66 \pm 0.07$ / $93.90 \pm 0.11$ | $98.80 \pm 0.18$ / $96.73 \pm 0.47$ | $99.14 \pm 0.06$ / $97.71 \pm 0.15$ |
| `resnet` (ResNet-18 (GN)) | `same_real_global` | $67.50 \pm 2.77$ / $47.43 \pm 2.56$ | $82.87 \pm 1.37$ / $63.66 \pm 2.02$ | $86.77 \pm 1.44$ / $70.38 \pm 2.60$ | $88.61 \pm 1.74$ / $74.00 \pm 3.48$ | $89.35 \pm 1.63$ / $75.93 \pm 3.29$ |
| `convnext` (ConvNeXt-F) | `same_real_spatial` | $9.69 \pm 2.14$ / $7.66 \pm 1.11$ | $83.83 \pm 0.80$ / $69.09 \pm 0.69$ | $95.00 \pm 0.37$ / $88.09 \pm 0.40$ | $96.31 \pm 0.23$ / $90.66 \pm 0.46$ | $97.12 \pm 0.22$ / $92.40 \pm 0.49$ |
| `convnext` (ConvNeXt-F) | `same_real_global` | $31.07 \pm 2.56$ / $47.74 \pm 1.42$ | $81.58 \pm 0.57$ / $63.95 \pm 1.10$ | $85.62 \pm 0.23$ / $69.97 \pm 0.56$ | $87.34 \pm 0.68$ / $74.03 \pm 0.80$ | $87.92 \pm 0.53$ / $75.43 \pm 0.68$ |
| `shufflenet` (ShuffleNet-V2) | `same_real_spatial` | $9.85 \pm 3.98$ / $9.75 \pm 3.80$ | $87.07 \pm 0.52$ / $72.55 \pm 1.98$ | $96.33 \pm 0.30$ / $91.07 \pm 0.37$ | $98.02 \pm 0.21$ / $94.96 \pm 0.77$ | $98.42 \pm 0.14$ / $96.03 \pm 0.60$ |
| `shufflenet` (ShuffleNet-V2) | `same_real_global` | $56.43 \pm 3.45$ / $41.13 \pm 4.40$ | $85.29 \pm 0.61$ / $67.88 \pm 0.69$ | $89.35 \pm 0.72$ / $75.01 \pm 0.46$ | $91.03 \pm 0.62$ / $79.63 \pm 1.09$ | $91.93 \pm 0.44$ / $81.30 \pm 0.82$ |
| `fno` (FNO-2D) | `same_real_spatial` | $18.09 \pm 0.62$ / $15.77 \pm 1.14$ | $89.43 \pm 0.79$ / $74.83 \pm 1.93$ | $96.89 \pm 0.14$ / $91.65 \pm 0.50$ | $97.98 \pm 0.13$ / $94.55 \pm 0.34$ | $98.45 \pm 0.10$ / $95.77 \pm 0.24$ |
| `fno` (FNO-2D) | `same_real_global` | $17.12 \pm 3.65$ / $11.15 \pm 3.38$ | $84.13 \pm 0.25$ / $62.62 \pm 1.58$ | $86.79 \pm 0.37$ / $67.34 \pm 1.48$ | $87.89 \pm 0.51$ / $70.21 \pm 1.42$ | $88.35 \pm 0.48$ / $71.31 \pm 1.18$ |
| `mixer` (MLP-Mixer) | `same_real_spatial` | $19.07 \pm 6.87$ / $15.49 \pm 3.00$ | $82.28 \pm 0.99$ / $63.81 \pm 1.03$ | $94.29 \pm 0.47$ / $86.69 \pm 0.70$ | $96.43 \pm 0.40$ / $91.57 \pm 0.82$ | $97.62 \pm 0.33$ / $94.34 \pm 0.76$ |
| `mixer` (MLP-Mixer) | `same_real_global` | $58.66 \pm 1.43$ / $41.31 \pm 2.77$ | $83.88 \pm 0.40$ / $65.61 \pm 1.16$ | $88.29 \pm 0.53$ / $72.62 \pm 0.88$ | $89.94 \pm 0.50$ / $76.81 \pm 0.96$ | $90.74 \pm 0.49$ / $78.85 \pm 0.97$ |
| `vit` (ViT-Tiny) | `same_real_spatial` | $13.14 \pm 1.52$ / $9.81 \pm 2.08$ | $77.39 \pm 1.68$ / $60.47 \pm 1.43$ | $92.05 \pm 0.58$ / $84.55 \pm 0.99$ | $94.58 \pm 0.54$ / $89.82 \pm 0.73$ | $96.82 \pm 0.42$ / $94.24 \pm 0.34$ |
| `vit` (ViT-Tiny) | `same_real_global` | $45.68 \pm 6.51$ / $44.15 \pm 4.05$ | $82.04 \pm 0.37$ / $64.15 \pm 0.80$ | $86.72 \pm 0.33$ / $70.36 \pm 0.70$ | $88.30 \pm 0.39$ / $74.83 \pm 0.96$ | $89.12 \pm 0.43$ / $76.41 \pm 0.91$ |
| `swin` (Swin-Tiny) | `same_real_spatial` | $6.76 \pm 0.18$ / $6.67 \pm 0.00$ | $78.24 \pm 0.45$ / $59.07 \pm 0.56$ | $91.71 \pm 0.29$ / $83.17 \pm 0.53$ | $93.49 \pm 0.16$ / $86.75 \pm 0.43$ | $94.83 \pm 0.23$ / $89.59 \pm 0.70$ |
| `swin` (Swin-Tiny) | `same_real_global` | $25.64 \pm 3.10$ / $37.49 \pm 5.69$ | $83.09 \pm 0.39$ / $64.84 \pm 0.84$ | $87.61 \pm 0.45$ / $71.24 \pm 1.11$ | $89.30 \pm 0.60$ / $75.61 \pm 1.28$ | $90.28 \pm 0.53$ / $77.85 \pm 1.34$ |
| `funnel_vit` (Funnel-ViT) | `same_real_spatial` | $12.23 \pm 4.02$ / $9.28 \pm 3.19$ | $77.76 \pm 1.71$ / $61.55 \pm 1.44$ | $92.21 \pm 0.60$ / $84.78 \pm 0.58$ | $94.45 \pm 0.66$ / $89.96 \pm 0.70$ | $96.56 \pm 0.67$ / $94.23 \pm 0.80$ |
| `funnel_vit` (Funnel-ViT) | `same_real_global` | $47.96 \pm 1.71$ / $41.47 \pm 2.33$ | $82.22 \pm 0.37$ / $64.17 \pm 0.63$ | $86.61 \pm 0.47$ / $71.33 \pm 1.22$ | $88.56 \pm 0.63$ / $75.94 \pm 1.49$ | $89.57 \pm 0.76$ / $77.69 \pm 1.93$ |
| `vmamba` (VMamba) | `same_real_spatial` | $4.78 \pm 3.06$ / $5.61 \pm 1.53$ | $75.27 \pm 0.98$ / $57.05 \pm 1.06$ | $91.03 \pm 0.47$ / $82.29 \pm 0.67$ | $93.89 \pm 0.43$ / $86.93 \pm 1.03$ | $94.53 \pm 0.48$ / $88.35 \pm 1.02$ |
| `vmamba` (VMamba) | `same_real_global` | $58.27 \pm 2.28$ / $34.29 \pm 1.86$ | $80.96 \pm 0.22$ / $62.36 \pm 0.50$ | $84.86 \pm 0.37$ / $68.52 \pm 0.76$ | $86.34 \pm 0.61$ / $72.23 \pm 0.93$ | $87.09 \pm 0.54$ / $73.72 \pm 1.09$ |

### 13.3 Single-Pilot Mode Identity ($K=1$ Fixed to Each Basis Mode $p \in \{0, 1, 2, 3\}$, 10k steps, $N=5$ seeds)

| Backbone | Arm | Pilot 0: $\text{LG}_{0,1}$ (Overall / Strong) | Pilot 1: $\text{LG}_{1,4}$ (Overall / Strong) | Pilot 2: $\text{LG}_{0,-6}$ (Overall / Strong) | Pilot 3: $\text{LG}_{1,9}$ (Overall / Strong) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `resnet` (ResNet-18 (GN)) | `same_real_spatial` | $93.08 \pm 0.34$ / $83.58 \pm 0.79$ | $97.04 \pm 0.20$ / $92.15 \pm 0.47$ | $96.54 \pm 0.26$ / $91.49 \pm 0.34$ | $96.58 \pm 0.17$ / $91.66 \pm 0.32$ |
| `resnet` (ResNet-18 (GN)) | `same_real_global` | $80.52 \pm 0.47$ / $57.84 \pm 1.47$ | $89.14 \pm 0.74$ / $75.11 \pm 1.03$ | $87.12 \pm 0.96$ / $71.55 \pm 2.50$ | $83.19 \pm 2.33$ / $64.79 \pm 4.87$ |
| `fno` (FNO-2D) | `same_real_spatial` | $91.01 \pm 0.22$ / $78.09 \pm 0.28$ | $96.59 \pm 0.10$ / $90.51 \pm 0.39$ | $95.88 \pm 0.11$ / $88.99 \pm 0.27$ | $95.06 \pm 0.13$ / $87.15 \pm 0.33$ |
| `fno` (FNO-2D) | `same_real_global` | $82.98 \pm 0.38$ / $58.06 \pm 0.88$ | $88.35 \pm 0.35$ / $71.00 \pm 0.51$ | $87.90 \pm 0.31$ / $69.67 \pm 0.54$ | $85.77 \pm 0.84$ / $65.80 \pm 1.79$ |
| `vit` (ViT-Tiny) | `same_real_spatial` | $83.68 \pm 0.45$ / $66.27 \pm 0.69$ | $92.94 \pm 0.29$ / $85.39 \pm 0.31$ | $92.84 \pm 0.44$ / $85.24 \pm 0.88$ | $91.46 \pm 1.26$ / $82.88 \pm 1.55$ |
| `vit` (ViT-Tiny) | `same_real_global` | $79.46 \pm 0.45$ / $57.32 \pm 0.64$ | $85.28 \pm 0.75$ / $69.74 \pm 2.13$ | $84.67 \pm 0.66$ / $71.57 \pm 1.58$ | $81.90 \pm 0.67$ / $63.29 \pm 1.99$ |
| `vmamba` (VMamba) | `same_real_spatial` | $83.84 \pm 1.22$ / $67.00 \pm 1.72$ | $91.87 \pm 0.79$ / $82.55 \pm 0.81$ | $91.94 \pm 0.63$ / $83.20 \pm 0.86$ | $91.31 \pm 0.33$ / $82.18 \pm 0.42$ |
| `vmamba` (VMamba) | `same_real_global` | $79.74 \pm 0.47$ / $57.21 \pm 1.08$ | $85.62 \pm 0.61$ / $71.46 \pm 0.83$ | $85.15 \pm 0.33$ / $70.88 \pm 0.90$ | $82.66 \pm 0.50$ / $63.97 \pm 0.78$ |
---

## 14. Out-of-Distribution Extrapolation to Unseen Strong Turbulence (Experiment E3, 10k, N=5, val-selected)

Models in this section are trained exclusively on the **first 10 turbulence levels** ($C_n^2 \in [4.4\times 10^{-10}, 6.0\times 10^{-8}]\text{ m}^{-2/3}$, `train/seen_extrap`) and evaluated on both the seen range (10 levels, 7,500 test samples) and the **3 held-out strongest levels** defined in [`csc/cn2.py::HELDOUT_EXTRAP`](file:///home/lzepedanunez_google_com/conditional_signal_classification/csc/cn2.py#L57) ($C_n^2 \in \{7.0, 7.5, 8.0\}\times 10^{-8}\text{ m}^{-2/3}$, 2,250 test samples). Learning rates are selected on `val/seen_extrap` (`summary.json["best_value"]`). Generated by [`scripts/paper/plot_extrap.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/plot_extrap.py).

| Backbone | `plain` (Seen 10 / Held-Out OOD 3) | `same_cn2_spatial` (Seen 10 / Held-Out OOD 3) | `same_real_global` (Seen 10 / Held-Out OOD 3) | `same_real_spatial` (Seen 10 / Held-Out OOD 3) |
| :--- | :---: | :---: | :---: | :---: |
| `cnn` (CNN-3) | $87.06 \pm 0.31$ / **$46.76 \pm 0.53$** | $86.70 \pm 0.36$ / **$49.61 \pm 1.21$** | $95.17 \pm 0.41$ / **$76.40 \pm 0.74$** | $99.57 \pm 0.05$ / **$97.56 \pm 0.27$** |
| `resnet` (ResNet-18 (GN)) | $87.71 \pm 0.36$ / **$48.76 \pm 1.28$** | $87.93 \pm 0.28$ / **$52.05 \pm 0.63$** | $96.45 \pm 0.29$ / **$78.23 \pm 0.21$** | $99.80 \pm 0.05$ / **$98.51 \pm 0.27$** |
| `convnext` (ConvNeXt-F) | $86.45 \pm 0.97$ / **$48.76 \pm 0.99$** | $83.82 \pm 0.28$ / **$50.60 \pm 0.62$** | $88.69 \pm 0.44$ / **$65.88 \pm 2.04$** | $99.12 \pm 0.17$ / **$94.30 \pm 0.90$** |
| `shufflenet` (ShuffleNet-V2) | $87.54 \pm 0.52$ / **$46.07 \pm 0.81$** | $85.02 \pm 0.70$ / **$49.22 \pm 0.63$** | $95.43 \pm 0.24$ / **$76.38 \pm 1.74$** | $99.65 \pm 0.10$ / **$97.45 \pm 0.49$** |
| `fno` (FNO-2D) | $88.61 \pm 0.18$ / **$46.64 \pm 0.89$** | $89.20 \pm 0.20$ / **$48.49 \pm 1.30$** | $93.08 \pm 0.30$ / **$60.02 \pm 1.38$** | $99.66 \pm 0.06$ / **$96.97 \pm 0.43$** |
| `mixer` (MLP-Mixer) | $86.83 \pm 0.38$ / **$46.11 \pm 1.05$** | $86.47 \pm 0.35$ / **$50.48 \pm 0.50$** | $95.02 \pm 0.12$ / **$74.79 \pm 1.11$** | $98.76 \pm 0.17$ / **$94.29 \pm 0.29$** |
| `vit` (ViT-Tiny) | $84.60 \pm 0.45$ / **$43.62 \pm 0.54$** | $84.15 \pm 0.87$ / **$49.00 \pm 1.05$** | $93.77 \pm 0.49$ / **$71.94 \pm 1.67$** | $98.12 \pm 0.31$ / **$95.45 \pm 0.57$** |
| `swin` (Swin-Tiny) | $85.61 \pm 0.29$ / **$43.15 \pm 0.74$** | $84.61 \pm 0.36$ / **$49.31 \pm 0.45$** | $94.87 \pm 0.11$ / **$74.97 \pm 1.18$** | $97.18 \pm 0.41$ / **$92.44 \pm 0.64$** |
| `funnel_vit` (Funnel-ViT) | $84.64 \pm 0.30$ / **$44.34 \pm 0.99$** | $83.32 \pm 0.57$ / **$48.83 \pm 0.95$** | $93.86 \pm 0.81$ / **$74.18 \pm 1.95$** | $97.85 \pm 0.30$ / **$95.31 \pm 0.53$** |
| `vmamba` (VMamba) | $83.69 \pm 0.43$ / **$43.02 \pm 0.66$** | $83.25 \pm 0.31$ / **$46.97 \pm 0.58$** | $92.37 \pm 0.47$ / **$70.77 \pm 2.40$** | $98.11 \pm 0.22$ / **$93.30 \pm 0.42$** |
---

## 15. Compute-Matched 20,000-Step Plain Control vs. Warm-Start & From-Scratch Conditioning (Experiment E4, `study50_pilots_hrmix`, N=5)

Because `warm_finetune` trains for $10,000$ `plain` pretraining steps followed by $10,000$ conditional fine-tuning steps (`lr=1e-3`, $20,000$ total gradient steps), we compare against a compute-matched **20,000-step `plain` baseline** (`warmup_steps=1000`, $N=5$ seeds) at each backbone's validation-selected best `plain` learning rate on `study50_pilots_hrmix`. Generated by [`scripts/paper/table_warmstart.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/table_warmstart.py) (`optics_letters/figures/tables/table_warmstart.tex`). Each cell reports Overall / Strong test accuracy (\%, mean $\pm$ sample std, `ddof=1`).

| Backbone | `plain` 10k (Best LR) | `plain` 20k (Best LR) | `warm_frozen` Concat (10k+10k) | `warm_finetune` Concat (10k+10k) | From-Scratch Concat 10k | `warm_frozen` Global (10k+10k) | `warm_finetune` Global (10k+10k) | From-Scratch Global 10k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cnn` (CNN-3) | $78.18 \pm 0.41$ / $51.87 \pm 0.58$ | $79.03 \pm 0.24$ / $52.57 \pm 0.81$ | $90.25 \pm 0.48$ / $77.71 \pm 0.60$ | $96.80 \pm 0.29$ / $91.99 \pm 0.64$ | $99.40 \pm 0.07$ / $98.43 \pm 0.24$ | $88.79 \pm 0.29$ / $74.04 \pm 0.86$ | $91.44 \pm 0.22$ / $79.72 \pm 0.46$ | $92.18 \pm 0.48$ / $81.87 \pm 0.96$ |
| `resnet` (ResNet-18 (GN)) | $79.28 \pm 0.42$ / $53.85 \pm 1.05$ | $79.39 \pm 1.03$ / $54.07 \pm 1.11$ | $92.58 \pm 0.80$ / $82.55 \pm 1.43$ | $98.41 \pm 0.16$ / $95.93 \pm 0.58$ | $99.65 \pm 0.09$ / $99.03 \pm 0.27$ | $90.35 \pm 0.49$ / $77.50 \pm 1.25$ | $89.21 \pm 3.37$ / $75.12 \pm 7.83$ | $93.24 \pm 0.80$ / $84.03 \pm 2.00$ |
| `convnext` (ConvNeXt-F) | $78.06 \pm 0.34$ / $52.90 \pm 1.28$ | $79.35 \pm 0.29$ / $53.75 \pm 0.57$ | $86.18 \pm 0.98$ / $69.42 \pm 1.59$ | $96.70 \pm 0.34$ / $91.66 \pm 0.81$ | $99.09 \pm 0.08$ / $97.61 \pm 0.30$ | $88.03 \pm 0.59$ / $73.91 \pm 1.02$ | $91.50 \pm 0.40$ / $80.68 \pm 0.82$ | $90.01 \pm 0.63$ / $79.43 \pm 0.94$ |
| `shufflenet` (ShuffleNet-V2) | $78.47 \pm 1.48$ / $52.30 \pm 1.94$ | $77.74 \pm 1.85$ / $52.23 \pm 3.31$ | $91.69 \pm 0.71$ / $80.93 \pm 1.60$ | $97.65 \pm 0.77$ / $94.41 \pm 1.79$ | $99.46 \pm 0.05$ / $98.55 \pm 0.06$ | $90.91 \pm 0.82$ / $78.33 \pm 1.83$ | $86.28 \pm 5.50$ / $69.11 \pm 11.03$ | $93.17 \pm 0.38$ / $83.53 \pm 1.02$ |
| `fno` (FNO-2D) | $79.99 \pm 0.08$ / $51.65 \pm 0.49$ | $79.45 \pm 0.24$ / $51.23 \pm 0.54$ | $87.70 \pm 1.15$ / $68.33 \pm 2.75$ | $98.40 \pm 0.22$ / $95.38 \pm 0.57$ | $99.49 \pm 0.04$ / $98.63 \pm 0.12$ | $87.85 \pm 0.71$ / $69.39 \pm 1.50$ | $90.83 \pm 0.32$ / $75.82 \pm 0.63$ | $91.51 \pm 0.32$ / $77.70 \pm 0.98$ |
| `mixer` (MLP-Mixer) | $77.64 \pm 0.39$ / $50.59 \pm 0.75$ | $78.60 \pm 0.22$ / $51.05 \pm 0.42$ | $88.73 \pm 0.29$ / $74.17 \pm 0.87$ | $97.86 \pm 0.26$ / $95.01 \pm 0.62$ | $98.43 \pm 0.30$ / $96.70 \pm 0.45$ | $89.55 \pm 0.31$ / $76.20 \pm 0.37$ | $91.66 \pm 0.65$ / $80.15 \pm 1.15$ | $92.25 \pm 0.32$ / $82.07 \pm 0.63$ |
| `vit` (ViT-Tiny) | $75.22 \pm 0.12$ / $47.79 \pm 0.44$ | $76.30 \pm 0.29$ / $47.94 \pm 0.67$ | $88.42 \pm 0.79$ / $77.72 \pm 1.42$ | $98.26 \pm 0.24$ / $96.66 \pm 0.39$ | $97.83 \pm 0.22$ / $96.87 \pm 0.34$ | $89.41 \pm 0.45$ / $76.88 \pm 0.98$ | $91.22 \pm 0.38$ / $80.24 \pm 0.30$ | $90.40 \pm 0.56$ / $79.54 \pm 1.08$ |
| `swin` (Swin-Tiny) | $76.08 \pm 0.15$ / $48.93 \pm 0.38$ | $77.32 \pm 0.15$ / $48.95 \pm 0.45$ | $87.47 \pm 0.39$ / $72.25 \pm 1.00$ | $98.49 \pm 0.06$ / $96.57 \pm 0.23$ | $96.41 \pm 0.52$ / $94.17 \pm 0.48$ | $89.90 \pm 0.25$ / $77.33 \pm 0.27$ | $92.34 \pm 0.15$ / $82.09 \pm 0.45$ | $91.82 \pm 0.30$ / $81.09 \pm 0.49$ |
| `funnel_vit` (Funnel-ViT) | $75.79 \pm 0.40$ / $48.69 \pm 0.91$ | $76.77 \pm 0.40$ / $49.13 \pm 0.72$ | $88.70 \pm 0.46$ / $79.24 \pm 1.10$ | $98.61 \pm 0.18$ / $97.07 \pm 0.26$ | $97.83 \pm 0.16$ / $96.85 \pm 0.30$ | $90.71 \pm 0.15$ / $79.38 \pm 0.46$ | $92.30 \pm 0.18$ / $82.51 \pm 0.66$ | $91.04 \pm 0.34$ / $80.92 \pm 0.73$ |
| `vmamba` (VMamba) | $75.45 \pm 0.45$ / $49.57 \pm 0.31$ | $62.99 \pm 31.49$ / $41.66 \pm 19.57$ | $84.06 \pm 0.58$ / $68.36 \pm 1.81$ | $97.22 \pm 0.38$ / $93.83 \pm 0.70$ | $97.50 \pm 0.26$ / $95.69 \pm 0.80$ | $86.08 \pm 0.49$ / $70.59 \pm 0.51$ | $90.47 \pm 0.63$ / $79.00 \pm 1.06$ | $88.22 \pm 1.03$ / $75.39 \pm 2.02$ |
---

## 16. Core Strong-Turbulence Benchmark (`study50_pilots_hrmix`, $1000\times 1000\times 200$, Experiment E10, 10k, N=5)

All 39 shards (train/val/test across all 13 $C_n^2$ levels) use uniform **$\Delta x = 0.05\text{ mm}$ ($1000\times 1000\times 200$ grid, $\Delta z = 1.25\text{ cm}$, PML $80$, `sensor_pool = 20`, preserving the exact $1\text{ mm}$ detector pixel)** in `data/v2/study50_pilots_hrmix/manifest.json`. Below are the 10,000-step 5-seed core arms (`plain`, `same_real_global`, `same_real_spatial`) on `study50_pilots_hrmix`. Generated by [`scripts/paper/table_hrmix.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/table_hrmix.py).

| Backbone | `plain` (Overall / Strong) | `same_real_global` (Overall / Strong) | `same_real_spatial` (Overall / Strong) |
| :--- | :---: | :---: | :---: |
| `cnn` (CNN-3) | $78.18 \pm 0.41$ / **$51.87 \pm 0.58$** | $92.18 \pm 0.48$ / **$81.87 \pm 0.96$** | $99.40 \pm 0.07$ / **$98.43 \pm 0.24$** |
| `resnet` (ResNet-18 (GN)) | $79.28 \pm 0.42$ / **$53.85 \pm 1.05$** | $93.24 \pm 0.80$ / **$84.03 \pm 2.00$** | $99.65 \pm 0.09$ / **$99.03 \pm 0.27$** |
| `convnext` (ConvNeXt-F) | $78.06 \pm 0.34$ / **$52.90 \pm 1.28$** | $90.01 \pm 0.63$ / **$79.43 \pm 0.94$** | $99.09 \pm 0.08$ / **$97.61 \pm 0.30$** |
| `shufflenet` (ShuffleNet-V2) | $78.47 \pm 1.48$ / **$52.30 \pm 1.94$** | $93.17 \pm 0.38$ / **$83.53 \pm 1.02$** | $99.46 \pm 0.05$ / **$98.55 \pm 0.06$** |
| `fno` (FNO-2D) | $79.99 \pm 0.08$ / **$51.65 \pm 0.49$** | $91.51 \pm 0.32$ / **$77.70 \pm 0.98$** | $99.49 \pm 0.04$ / **$98.63 \pm 0.12$** |
| `mixer` (MLP-Mixer) | $77.64 \pm 0.39$ / **$50.59 \pm 0.75$** | $92.25 \pm 0.32$ / **$82.07 \pm 0.63$** | $98.43 \pm 0.30$ / **$96.70 \pm 0.45$** |
| `vit` (ViT-Tiny) | $75.22 \pm 0.12$ / **$47.79 \pm 0.44$** | $90.40 \pm 0.56$ / **$79.54 \pm 1.08$** | $97.83 \pm 0.22$ / **$96.87 \pm 0.34$** |
| `swin` (Swin-Tiny) | $76.08 \pm 0.15$ / **$48.93 \pm 0.38$** | $91.82 \pm 0.30$ / **$81.09 \pm 0.49$** | $96.41 \pm 0.52$ / **$94.17 \pm 0.48$** |
| `funnel_vit` (Funnel-ViT) | $75.79 \pm 0.40$ / **$48.69 \pm 0.91$** | $91.04 \pm 0.34$ / **$80.92 \pm 0.73$** | $97.83 \pm 0.16$ / **$96.85 \pm 0.30$** |
| `vmamba` (VMamba) | $75.45 \pm 0.45$ / **$49.57 \pm 0.31$** | $88.22 \pm 1.03$ / **$75.39 \pm 2.02$** | $97.50 \pm 0.26$ / **$95.69 \pm 0.80$** |
---

## 17. Partial Channel Decorrelation $\rho \in [0, 1]$ (Experiment E7, 10k, N=5, val-selected)

To quantify the temporal/spatial channel coherence required between the pilot beacon and the transmitted data symbol, pilots are propagated through a partially decorrelated refractive-index perturbation volume:
$$\delta n_p(\mathbf{x}) = \rho\,\delta n(\mathbf{x}) + \sqrt{1 - \rho^2}\,\delta n'(\mathbf{x})$$
where $\delta n$ is the symbol's medium realization and $\delta n'$ is an independent Von Kármán medium realization at the **same** $C_n^2$ (`seed ^ 0x9E3779B9`) on the uniform high-resolution dataset `study50_pilots_hrmix` ($1000\times 1000\times 200$, $\Delta x=0.05\text{ mm}$, $\Delta z=1.25\text{ cm}$ across all 13 $C_n^2$ levels). Generated by [`scripts/paper/gen_e7_rho_data.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/gen_e7_rho_data.py) and [`scripts/paper/plot_e7_rho.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/plot_e7_rho.py).

### 17.1 Zero-Shot Evaluation Across $\rho \in \{0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0\}$ (Overall / Strong Test Accuracy, %)

| Backbone | Arm | `plain` (No Pilots) | $\rho = 0.0$ | $\rho = 0.25$ | $\rho = 0.50$ | $\rho = 0.75$ | $\rho = 0.90$ | $\rho = 0.95$ | $\rho = 1.00$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cnn` (CNN-3) | `same_real_spatial` | $78.18 \pm 0.41$ / $51.87 \pm 0.58$ | $45.67 \pm 1.71$ / $20.99 \pm 2.29$ | $49.84 \pm 1.71$ / $24.35 \pm 2.52$ | $55.78 \pm 1.84$ / $30.07 \pm 3.05$ | $65.64 \pm 1.78$ / $41.15 \pm 3.50$ | $76.80 \pm 1.47$ / $54.94 \pm 2.71$ | $84.16 \pm 1.40$ / $65.47 \pm 2.07$ | $99.40 \pm 0.07$ / $98.43 \pm 0.24$ |
| `cnn` (CNN-3) | `same_real_global` | $78.18 \pm 0.41$ / $51.87 \pm 0.58$ | $71.58 \pm 0.52$ / $39.93 \pm 0.57$ | $73.91 \pm 0.48$ / $43.94 \pm 0.54$ | $76.96 \pm 0.23$ / $49.37 \pm 0.37$ | $81.62 \pm 0.39$ / $58.01 \pm 0.32$ | $86.50 \pm 0.38$ / $67.98 \pm 0.64$ | $88.94 \pm 0.31$ / $73.82 \pm 0.51$ | $92.18 \pm 0.48$ / $81.87 \pm 0.96$ |
| `resnet` (ResNet-18 (GN)) | `same_real_spatial` | $79.28 \pm 0.42$ / $53.85 \pm 1.05$ | $42.14 \pm 3.00$ / $19.56 \pm 2.25$ | $46.11 \pm 2.98$ / $21.91 \pm 2.61$ | $51.64 \pm 2.93$ / $25.60 \pm 3.37$ | $60.62 \pm 2.64$ / $33.15 \pm 3.74$ | $71.85 \pm 1.69$ / $44.43 \pm 2.15$ | $79.70 \pm 0.96$ / $54.37 \pm 0.89$ | $99.65 \pm 0.09$ / $99.03 \pm 0.27$ |
| `resnet` (ResNet-18 (GN)) | `same_real_global` | $79.28 \pm 0.42$ / $53.85 \pm 1.05$ | $71.27 \pm 0.51$ / $41.14 \pm 0.41$ | $73.80 \pm 0.61$ / $45.07 \pm 0.50$ | $77.16 \pm 0.70$ / $50.66 \pm 0.58$ | $82.25 \pm 0.56$ / $59.53 \pm 0.52$ | $87.41 \pm 0.62$ / $70.15 \pm 1.23$ | $89.87 \pm 0.69$ / $75.78 \pm 1.53$ | $93.24 \pm 0.80$ / $84.03 \pm 2.00$ |
| `convnext` (ConvNeXt-F) | `same_real_spatial` | $78.06 \pm 0.34$ / $52.90 \pm 1.28$ | $55.09 \pm 0.92$ / $27.71 \pm 1.49$ | $58.66 \pm 0.99$ / $30.68 \pm 1.53$ | $63.60 \pm 1.01$ / $35.33 \pm 1.97$ | $71.95 \pm 0.77$ / $44.61 \pm 1.17$ | $82.46 \pm 0.78$ / $60.34 \pm 1.27$ | $89.02 \pm 0.40$ / $72.74 \pm 0.90$ | $99.09 \pm 0.08$ / $97.61 \pm 0.30$ |
| `convnext` (ConvNeXt-F) | `same_real_global` | $78.06 \pm 0.34$ / $52.90 \pm 1.28$ | $69.53 \pm 0.51$ / $39.45 \pm 0.74$ | $71.97 \pm 0.44$ / $43.13 \pm 0.81$ | $74.98 \pm 0.46$ / $48.36 \pm 0.77$ | $79.62 \pm 0.45$ / $57.21 \pm 0.70$ | $84.56 \pm 0.42$ / $67.22 \pm 0.64$ | $86.90 \pm 0.47$ / $72.53 \pm 0.48$ | $90.01 \pm 0.63$ / $79.43 \pm 0.94$ |
| `shufflenet` (ShuffleNet-V2) | `same_real_spatial` | $78.47 \pm 1.48$ / $52.30 \pm 1.94$ | $40.75 \pm 4.74$ / $16.42 \pm 3.82$ | $44.55 \pm 4.95$ / $18.45 \pm 4.89$ | $50.06 \pm 4.91$ / $22.45 \pm 6.45$ | $58.99 \pm 4.23$ / $30.21 \pm 7.57$ | $70.72 \pm 2.64$ / $42.33 \pm 5.54$ | $78.95 \pm 2.02$ / $53.52 \pm 3.66$ | $99.46 \pm 0.05$ / $98.55 \pm 0.06$ |
| `shufflenet` (ShuffleNet-V2) | `same_real_global` | $78.47 \pm 1.48$ / $52.30 \pm 1.94$ | $71.00 \pm 0.40$ / $40.16 \pm 0.70$ | $73.54 \pm 0.36$ / $43.93 \pm 0.67$ | $77.21 \pm 0.34$ / $49.95 \pm 0.74$ | $82.35 \pm 0.24$ / $58.99 \pm 0.58$ | $87.48 \pm 0.22$ / $69.90 \pm 0.53$ | $89.97 \pm 0.31$ / $75.41 \pm 0.81$ | $93.17 \pm 0.38$ / $83.53 \pm 1.02$ |
| `fno` (FNO-2D) | `same_real_spatial` | $79.99 \pm 0.08$ / $51.65 \pm 0.49$ | $42.03 \pm 4.70$ / $15.84 \pm 3.82$ | $46.12 \pm 4.72$ / $18.45 \pm 4.37$ | $51.86 \pm 4.70$ / $23.27 \pm 4.79$ | $61.65 \pm 4.10$ / $33.59 \pm 5.17$ | $72.52 \pm 3.18$ / $46.51 \pm 4.57$ | $80.65 \pm 2.79$ / $57.70 \pm 4.42$ | $99.49 \pm 0.04$ / $98.63 \pm 0.12$ |
| `fno` (FNO-2D) | `same_real_global` | $79.99 \pm 0.08$ / $51.65 \pm 0.49$ | $75.19 \pm 0.39$ / $42.09 \pm 0.48$ | $77.21 \pm 0.32$ / $46.16 \pm 0.65$ | $79.87 \pm 0.26$ / $51.09 \pm 0.71$ | $83.78 \pm 0.11$ / $59.23 \pm 0.26$ | $87.64 \pm 0.17$ / $68.09 \pm 0.58$ | $89.39 \pm 0.15$ / $72.36 \pm 0.23$ | $91.51 \pm 0.32$ / $77.70 \pm 0.98$ |
| `mixer` (MLP-Mixer) | `same_real_spatial` | $77.64 \pm 0.39$ / $50.59 \pm 0.75$ | $49.22 \pm 2.07$ / $20.82 \pm 3.47$ | $53.49 \pm 2.02$ / $24.39 \pm 3.58$ | $59.49 \pm 1.90$ / $30.91 \pm 3.71$ | $68.89 \pm 1.43$ / $42.25 \pm 2.15$ | $78.96 \pm 1.11$ / $56.53 \pm 1.75$ | $85.67 \pm 1.23$ / $67.57 \pm 2.04$ | $98.43 \pm 0.30$ / $96.70 \pm 0.45$ |
| `mixer` (MLP-Mixer) | `same_real_global` | $77.64 \pm 0.39$ / $50.59 \pm 0.75$ | $69.54 \pm 0.23$ / $37.95 \pm 0.22$ | $72.17 \pm 0.23$ / $42.05 \pm 0.41$ | $75.74 \pm 0.07$ / $47.65 \pm 0.44$ | $81.02 \pm 0.18$ / $57.10 \pm 0.21$ | $86.37 \pm 0.20$ / $68.04 \pm 0.50$ | $88.90 \pm 0.35$ / $73.78 \pm 0.65$ | $92.25 \pm 0.32$ / $82.07 \pm 0.63$ |
| `vit` (ViT-Tiny) | `same_real_spatial` | $75.22 \pm 0.12$ / $47.79 \pm 0.44$ | $37.90 \pm 0.92$ / $16.45 \pm 0.95$ | $41.45 \pm 1.18$ / $19.05 \pm 0.78$ | $47.20 \pm 1.02$ / $23.97 \pm 1.03$ | $56.77 \pm 1.29$ / $33.29 \pm 1.12$ | $68.34 \pm 1.71$ / $44.54 \pm 0.85$ | $76.82 \pm 1.60$ / $54.53 \pm 1.55$ | $97.83 \pm 0.22$ / $96.87 \pm 0.34$ |
| `vit` (ViT-Tiny) | `same_real_global` | $75.22 \pm 0.12$ / $47.79 \pm 0.44$ | $70.18 \pm 0.19$ / $39.55 \pm 0.55$ | $72.35 \pm 0.31$ / $42.87 \pm 0.64$ | $75.42 \pm 0.37$ / $47.87 \pm 0.74$ | $80.13 \pm 0.35$ / $56.73 \pm 0.55$ | $85.17 \pm 0.37$ / $66.74 \pm 0.62$ | $87.45 \pm 0.50$ / $71.83 \pm 0.88$ | $90.40 \pm 0.56$ / $79.54 \pm 1.08$ |
| `swin` (Swin-Tiny) | `same_real_spatial` | $76.08 \pm 0.15$ / $48.93 \pm 0.38$ | $46.72 \pm 1.93$ / $18.85 \pm 1.30$ | $50.78 \pm 2.05$ / $22.10 \pm 1.25$ | $56.56 \pm 1.97$ / $28.10 \pm 1.44$ | $65.87 \pm 2.06$ / $39.20 \pm 2.06$ | $75.91 \pm 2.21$ / $52.10 \pm 3.24$ | $82.98 \pm 1.96$ / $64.18 \pm 3.50$ | $96.41 \pm 0.52$ / $94.17 \pm 0.48$ |
| `swin` (Swin-Tiny) | `same_real_global` | $76.08 \pm 0.15$ / $48.93 \pm 0.38$ | $70.55 \pm 0.35$ / $38.97 \pm 0.54$ | $73.15 \pm 0.21$ / $43.22 \pm 0.43$ | $76.31 \pm 0.35$ / $48.25 \pm 0.44$ | $81.28 \pm 0.13$ / $57.83 \pm 0.43$ | $86.38 \pm 0.23$ / $68.22 \pm 0.46$ | $88.89 \pm 0.37$ / $74.02 \pm 0.41$ | $91.82 \pm 0.30$ / $81.09 \pm 0.49$ |
| `funnel_vit` (Funnel-ViT) | `same_real_spatial` | $75.79 \pm 0.40$ / $48.69 \pm 0.91$ | $38.17 \pm 1.02$ / $15.81 \pm 1.61$ | $41.91 \pm 1.16$ / $18.48 \pm 1.95$ | $47.82 \pm 1.25$ / $23.87 \pm 2.45$ | $57.87 \pm 1.19$ / $34.09 \pm 1.05$ | $69.41 \pm 1.09$ / $45.75 \pm 0.82$ | $77.37 \pm 1.02$ / $55.01 \pm 0.97$ | $97.83 \pm 0.16$ / $96.85 \pm 0.30$ |
| `funnel_vit` (Funnel-ViT) | `same_real_global` | $75.79 \pm 0.40$ / $48.69 \pm 0.91$ | $69.66 \pm 0.31$ / $38.69 \pm 0.49$ | $72.09 \pm 0.38$ / $42.47 \pm 0.73$ | $75.19 \pm 0.40$ / $47.58 \pm 0.45$ | $80.10 \pm 0.44$ / $56.15 \pm 0.85$ | $85.30 \pm 0.44$ / $66.83 \pm 0.81$ | $87.72 \pm 0.36$ / $72.44 \pm 0.67$ | $91.04 \pm 0.34$ / $80.92 \pm 0.73$ |
| `vmamba` (VMamba) | `same_real_spatial` | $75.45 \pm 0.45$ / $49.57 \pm 0.31$ | $47.00 \pm 2.04$ / $21.45 \pm 2.30$ | $50.89 \pm 2.01$ / $24.94 \pm 2.87$ | $56.51 \pm 1.75$ / $30.71 \pm 2.88$ | $65.47 \pm 1.36$ / $40.92 \pm 2.01$ | $75.24 \pm 1.08$ / $52.13 \pm 1.51$ | $81.91 \pm 1.04$ / $61.83 \pm 1.97$ | $97.50 \pm 0.26$ / $95.69 \pm 0.80$ |
| `vmamba` (VMamba) | `same_real_global` | $75.45 \pm 0.45$ / $49.57 \pm 0.31$ | $70.21 \pm 0.59$ / $40.07 \pm 0.50$ | $72.33 \pm 0.52$ / $43.33 \pm 0.72$ | $75.24 \pm 0.59$ / $48.51 \pm 0.81$ | $79.65 \pm 0.59$ / $56.47 \pm 0.80$ | $83.89 \pm 0.71$ / $65.21 \pm 1.19$ | $86.03 \pm 0.77$ / $70.11 \pm 1.39$ | $88.22 \pm 1.03$ / $75.39 \pm 2.02$ |

### 17.2 Retrained Models at $\rho \in \{0.5, 0.9\}$ vs. Zero-Shot Evaluation (`resnet, vit, fno, vmamba`, 10k steps, $N=5$ seeds)

| Backbone | Arm | $\rho = 0.5$ Zero-Shot (Overall / Strong) | $\rho = 0.5$ Retrained (Overall / Strong) | $\rho = 0.9$ Zero-Shot (Overall / Strong) | $\rho = 0.9$ Retrained (Overall / Strong) | $\rho = 1.0$ Baseline (Overall / Strong) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `resnet` (ResNet-18 (GN)) | `same_real_spatial` | $51.64 \pm 2.93$ / $25.60 \pm 3.37$ | **$82.34 \pm 0.79$ / $59.58 \pm 1.28$** | $71.85 \pm 1.69$ / $44.43 \pm 2.15$ | **$95.10 \pm 0.23$ / $87.31 \pm 0.53$** | $99.65 \pm 0.09$ / $99.03 \pm 0.27$ |
| `resnet` (ResNet-18 (GN)) | `same_real_global` | $77.16 \pm 0.70$ / $50.66 \pm 0.58$ | **$77.04 \pm 0.32$ / $52.94 \pm 1.64$** | $87.41 \pm 0.62$ / $70.15 \pm 1.23$ | **$85.81 \pm 1.61$ / $67.97 \pm 2.55$** | $93.24 \pm 0.80$ / $84.03 \pm 2.00$ |
| `vit` (ViT-Tiny) | `same_real_spatial` | $47.20 \pm 1.02$ / $23.97 \pm 1.03$ | **$79.41 \pm 0.56$ / $57.77 \pm 1.17$** | $68.34 \pm 1.71$ / $44.54 \pm 0.85$ | **$90.15 \pm 1.11$ / $78.63 \pm 1.64$** | $97.83 \pm 0.22$ / $96.87 \pm 0.34$ |
| `vit` (ViT-Tiny) | `same_real_global` | $75.42 \pm 0.37$ / $47.87 \pm 0.74$ | **$78.62 \pm 0.59$ / $54.39 \pm 1.34$** | $85.17 \pm 0.37$ / $66.74 \pm 0.62$ | **$85.49 \pm 0.41$ / $67.64 \pm 0.79$** | $90.40 \pm 0.56$ / $79.54 \pm 1.08$ |
| `fno` (FNO-2D) | `same_real_spatial` | $51.86 \pm 4.70$ / $23.27 \pm 4.79$ | **$81.66 \pm 0.30$ / $55.02 \pm 1.04$** | $72.52 \pm 3.18$ / $46.51 \pm 4.57$ | **$93.59 \pm 0.25$ / $83.21 \pm 0.68$** | $99.49 \pm 0.04$ / $98.63 \pm 0.12$ |
| `fno` (FNO-2D) | `same_real_global` | $79.87 \pm 0.26$ / $51.09 \pm 0.71$ | **$81.32 \pm 0.50$ / $54.38 \pm 1.00$** | $87.64 \pm 0.17$ / $68.09 \pm 0.58$ | **$86.56 \pm 0.40$ / $66.21 \pm 0.93$** | $91.51 \pm 0.32$ / $77.70 \pm 0.98$ |
| `vmamba` (VMamba) | `same_real_spatial` | $56.51 \pm 1.75$ / $30.71 \pm 2.88$ | **$78.66 \pm 0.37$ / $55.23 \pm 0.53$** | $75.24 \pm 1.08$ / $52.13 \pm 1.51$ | **$90.22 \pm 0.28$ / $77.51 \pm 0.36$** | $97.50 \pm 0.26$ / $95.69 \pm 0.80$ |
| `vmamba` (VMamba) | `same_real_global` | $75.24 \pm 0.59$ / $48.51 \pm 0.81$ | **$77.46 \pm 0.35$ / $53.70 \pm 0.70$** | $83.89 \pm 0.71$ / $65.21 \pm 1.19$ | **$81.64 \pm 2.97$ / $61.12 \pm 6.65$** | $88.22 \pm 1.03$ / $75.39 \pm 2.02$ |
---

## 18. Photon Budget & Detector Noise (Experiment E8, 10k, N=5, val-selected)

Evaluates and trains models on `study50_pilots_hrmix` under Poisson shot noise at $N_{\text{phot}} \in \{10^2, 3\times 10^2, 10^3, 3\times 10^3, 10^4, 10^6\}$ photons (pure shot-noise limit, $\sigma_{\text{read}} = 0$, roll/shift disabled, `eval_detector_noise=True` across all $N_{\text{phot}}$ including $10^6$; VMamba $\eta=10^{-3}$). Two photon-budget regimes are compared:
1. **Equal-per-frame photon budget (`per_frame`):** The target symbol and each of the $K=4$ pilots receive $N_{\text{phot}}$ photons per frame.
2. **Equal-total-photon budget (`equal_total`):** The $K=4$ pilots take an equal share of the total photon budget $N_{\text{phot}}$, so each of the $1+K=5$ frames (symbol and 4 pilots) receives $N_{\text{phot}} / 5$ photons, matching the total photon budget of `plain` ($K=0$).

Generated by [`scripts/paper/eval_e7_e8.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/eval_e7_e8.py) and [`scripts/paper/plot_e8_photons.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/plot_e8_photons.py).

### 18.1 Zero-Shot Evaluation Across 4 Representative Backbones (`resnet, vit, fno, vmamba`) (Trained at $10^6$ Photons, Evaluated at $N_{\text{phot}}$, Overall / Strong %)

| Backbone | Arm | Budget Mode | $10^2$ ph | $3\times 10^2$ ph | $10^3$ ph | $3\times 10^3$ ph | $10^4$ ph | $10^6$ ph |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `resnet` (ResNet-18 (GN)) | `plain` | Total=Frame | $24.08 \pm 5.50$ / $15.27 \pm 3.03$ | $39.89 \pm 5.04$ / $23.57 \pm 2.17$ | $61.71 \pm 2.20$ / $29.93 \pm 0.99$ | $73.53 \pm 1.77$ / $39.89 \pm 2.94$ | $80.37 \pm 0.77$ / $54.24 \pm 1.53$ | $82.03 \pm 0.43$ / $57.69 \pm 1.17$ |
| `resnet` (ResNet-18 (GN)) | `same_real_spatial` | Per-Frame | $21.76 \pm 5.34$ / $15.71 \pm 5.00$ | $40.22 \pm 2.74$ / $28.56 \pm 4.48$ | $68.28 \pm 1.37$ / $49.46 \pm 1.29$ | $90.55 \pm 0.61$ / $76.01 \pm 1.18$ | $98.66 \pm 0.22$ / $96.11 \pm 0.61$ | $99.61 \pm 0.10$ / $98.96 \pm 0.23$ |
| `resnet` (ResNet-18 (GN)) | `same_real_spatial` | Equal-Total ($P/5$) | $10.56 \pm 3.33$ / $9.11 \pm 2.46$ | $16.46 \pm 5.36$ / $13.03 \pm 4.49$ | $32.85 \pm 3.95$ / $23.19 \pm 5.07$ | $55.28 \pm 1.49$ / $40.23 \pm 2.37$ | $84.21 \pm 0.84$ / $65.09 \pm 1.27$ | $99.61 \pm 0.11$ / $98.92 \pm 0.31$ |
| `resnet` (ResNet-18 (GN)) | `same_real_global` | Per-Frame | $22.61 \pm 7.01$ / $15.85 \pm 5.33$ | $49.90 \pm 2.52$ / $29.87 \pm 3.29$ | $77.55 \pm 2.13$ / $50.57 \pm 4.23$ | $88.65 \pm 1.44$ / $71.21 \pm 3.86$ | $92.73 \pm 0.45$ / $81.45 \pm 1.19$ | $93.66 \pm 0.26$ / $83.73 \pm 0.66$ |
| `resnet` (ResNet-18 (GN)) | `same_real_global` | Equal-Total ($P/5$) | $7.70 \pm 3.46$ / $7.03 \pm 2.33$ | $15.89 \pm 6.23$ / $12.03 \pm 4.02$ | $37.90 \pm 5.02$ / $22.76 \pm 5.17$ | $68.38 \pm 2.31$ / $41.82 \pm 2.67$ | $85.51 \pm 1.82$ / $64.37 \pm 4.48$ | $93.64 \pm 0.29$ / $83.69 \pm 0.77$ |
| `vit` (ViT-Tiny) | `plain` | Total=Frame | $31.31 \pm 1.23$ / $18.09 \pm 1.38$ | $59.91 \pm 1.46$ / $29.64 \pm 1.49$ | $74.81 \pm 0.39$ / $44.45 \pm 0.71$ | $78.39 \pm 0.24$ / $50.39 \pm 0.56$ | $79.43 \pm 0.27$ / $51.83 \pm 0.66$ | $79.91 \pm 0.25$ / $52.75 \pm 0.66$ |
| `vit` (ViT-Tiny) | `same_real_spatial` | Per-Frame | $31.44 \pm 1.04$ / $21.41 \pm 0.73$ | $53.38 \pm 1.81$ / $37.81 \pm 1.01$ | $78.99 \pm 2.44$ / $61.47 \pm 2.96$ | $92.40 \pm 0.99$ / $81.63 \pm 2.21$ | $97.20 \pm 0.13$ / $92.68 \pm 0.36$ | $98.27 \pm 0.11$ / $95.48 \pm 0.21$ |
| `vit` (ViT-Tiny) | `same_real_spatial` | Equal-Total ($P/5$) | $12.86 \pm 0.68$ / $10.08 \pm 0.69$ | $23.62 \pm 1.45$ / $16.67 \pm 1.11$ | $44.72 \pm 0.91$ / $31.21 \pm 0.22$ | $68.99 \pm 2.87$ / $51.92 \pm 2.59$ | $88.83 \pm 1.52$ / $75.30 \pm 2.90$ | $98.30 \pm 0.16$ / $95.51 \pm 0.31$ |
| `vit` (ViT-Tiny) | `same_real_global` | Per-Frame | $38.00 \pm 3.64$ / $18.42 \pm 1.47$ | $68.89 \pm 2.38$ / $39.59 \pm 4.40$ | $84.98 \pm 1.09$ / $63.45 \pm 2.90$ | $89.54 \pm 0.37$ / $73.63 \pm 1.35$ | $90.88 \pm 0.29$ / $76.67 \pm 0.59$ | $91.43 \pm 0.20$ / $77.81 \pm 0.66$ |
| `vit` (ViT-Tiny) | `same_real_global` | Equal-Total ($P/5$) | $9.27 \pm 1.01$ / $8.11 \pm 0.35$ | $24.38 \pm 3.62$ / $13.93 \pm 1.08$ | $59.20 \pm 2.90$ / $29.90 \pm 3.37$ | $80.13 \pm 1.55$ / $55.00 \pm 3.49$ | $88.38 \pm 0.50$ / $71.35 \pm 1.30$ | $91.41 \pm 0.27$ / $77.86 \pm 0.68$ |
| `fno` (FNO-2D) | `plain` | Total=Frame | $31.66 \pm 2.31$ / $19.89 \pm 1.53$ | $47.39 \pm 2.52$ / $26.44 \pm 1.72$ | $72.58 \pm 0.96$ / $41.19 \pm 1.31$ | $79.08 \pm 0.37$ / $50.67 \pm 0.79$ | $80.17 \pm 0.11$ / $52.10 \pm 0.39$ | $80.41 \pm 0.14$ / $52.07 \pm 0.40$ |
| `fno` (FNO-2D) | `same_real_spatial` | Per-Frame | $13.57 \pm 2.03$ / $9.95 \pm 1.32$ | $25.01 \pm 4.24$ / $13.97 \pm 1.92$ | $60.97 \pm 4.65$ / $34.47 \pm 4.67$ | $88.12 \pm 1.63$ / $69.09 \pm 3.81$ | $98.77 \pm 0.16$ / $96.45 \pm 0.48$ | $99.55 \pm 0.06$ / $98.67 \pm 0.16$ |
| `fno` (FNO-2D) | `same_real_spatial` | Equal-Total ($P/5$) | $8.23 \pm 0.70$ / $7.21 \pm 0.35$ | $11.08 \pm 1.46$ / $8.62 \pm 1.02$ | $19.37 \pm 3.55$ / $12.13 \pm 1.41$ | $43.65 \pm 5.11$ / $22.56 \pm 4.16$ | $80.37 \pm 2.20$ / $54.72 \pm 3.99$ | $99.53 \pm 0.05$ / $98.68 \pm 0.13$ |
| `fno` (FNO-2D) | `same_real_global` | Per-Frame | $28.01 \pm 4.20$ / $13.13 \pm 1.74$ | $46.99 \pm 2.94$ / $20.05 \pm 2.77$ | $75.89 \pm 2.37$ / $43.95 \pm 4.66$ | $89.37 \pm 0.79$ / $72.68 \pm 1.69$ | $91.60 \pm 0.21$ / $77.93 \pm 0.56$ | $92.16 \pm 0.25$ / $79.12 \pm 0.84$ |
| `fno` (FNO-2D) | `same_real_global` | Equal-Total ($P/5$) | $13.10 \pm 2.27$ / $9.41 \pm 1.68$ | $21.41 \pm 4.29$ / $11.27 \pm 1.81$ | $39.24 \pm 3.12$ / $16.59 \pm 2.05$ | $63.96 \pm 2.79$ / $30.20 \pm 3.59$ | $86.74 \pm 1.07$ / $66.53 \pm 2.44$ | $92.18 \pm 0.22$ / $79.14 \pm 0.69$ |
| `vmamba` (VMamba) | `plain` | Total=Frame | $27.28 \pm 4.35$ / $18.11 \pm 1.21$ | $52.95 \pm 3.79$ / $28.15 \pm 2.30$ | $70.49 \pm 1.07$ / $39.35 \pm 1.42$ | $75.28 \pm 0.30$ / $45.86 \pm 0.81$ | $76.90 \pm 0.28$ / $48.22 \pm 0.55$ | $77.46 \pm 0.37$ / $48.75 \pm 1.04$ |
| `vmamba` (VMamba) | `same_real_spatial` | Per-Frame | $31.70 \pm 1.87$ / $22.26 \pm 1.43$ | $56.90 \pm 2.13$ / $39.67 \pm 2.26$ | $80.22 \pm 1.13$ / $62.62 \pm 1.76$ | $90.96 \pm 0.44$ / $78.76 \pm 0.68$ | $95.41 \pm 0.27$ / $88.50 \pm 0.51$ | $97.30 \pm 0.23$ / $93.05 \pm 0.66$ |
| `vmamba` (VMamba) | `same_real_spatial` | Equal-Total ($P/5$) | $10.18 \pm 0.42$ / $8.46 \pm 0.39$ | $21.95 \pm 1.54$ / $15.77 \pm 1.29$ | $47.05 \pm 2.42$ / $32.73 \pm 2.58$ | $72.49 \pm 1.65$ / $54.20 \pm 2.23$ | $87.86 \pm 0.78$ / $73.36 \pm 1.08$ | $97.23 \pm 0.28$ / $92.95 \pm 0.75$ |
| `vmamba` (VMamba) | `same_real_global` | Per-Frame | $17.17 \pm 3.64$ / $10.99 \pm 2.28$ | $58.08 \pm 3.42$ / $32.99 \pm 4.10$ | $82.82 \pm 1.07$ / $60.82 \pm 2.05$ | $88.08 \pm 0.32$ / $71.38 \pm 1.01$ | $89.84 \pm 0.21$ / $74.92 \pm 0.60$ | $90.52 \pm 0.36$ / $76.56 \pm 0.85$ |
| `vmamba` (VMamba) | `same_real_global` | Equal-Total ($P/5$) | $5.98 \pm 0.68$ / $6.26 \pm 0.64$ | $8.81 \pm 1.44$ / $7.94 \pm 0.94$ | $41.69 \pm 3.87$ / $22.52 \pm 3.60$ | $76.12 \pm 1.94$ / $51.58 \pm 4.21$ | $86.65 \pm 0.41$ / $68.74 \pm 0.96$ | $90.45 \pm 0.45$ / $76.37 \pm 1.08$ |

### 18.2 Retrained Models at Each Photon Budget & Allocation Regime (`resnet, vit, fno, vmamba`, 10k steps, $N=5$ seeds, Overall / Strong %)

| Backbone | Arm | Budget Mode | $10^2$ ph | $3\times 10^2$ ph | $10^3$ ph | $3\times 10^3$ ph | $10^4$ ph | $10^6$ ph |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `resnet` (ResNet-18 (GN)) | `plain` | Total=Frame | $68.97 \pm 0.23$ / $37.20 \pm 0.38$ | $76.64 \pm 0.20$ / $47.25 \pm 0.54$ | $80.92 \pm 0.20$ / $54.19 \pm 0.36$ | $81.46 \pm 0.30$ / $56.47 \pm 0.77$ | $81.91 \pm 0.08$ / $57.42 \pm 0.85$ | $82.03 \pm 0.43$ / $57.69 \pm 1.17$ |
| `resnet` (ResNet-18 (GN)) | `same_real_spatial` | Per-Frame | $76.92 \pm 0.25$ / $52.42 \pm 0.20$ | $89.29 \pm 0.11$ / $75.31 \pm 0.60$ | $96.81 \pm 0.16$ / $90.69 \pm 0.29$ | $98.66 \pm 0.08$ / $96.45 \pm 0.29$ | $99.35 \pm 0.04$ / $98.53 \pm 0.12$ | $99.61 \pm 0.10$ / $98.96 \pm 0.23$ |
| `resnet` (ResNet-18 (GN)) | `same_real_spatial` | Equal-Total ($P/5$) | $49.61 \pm 0.23$ / $28.35 \pm 0.48$ | $68.84 \pm 0.17$ / $43.87 \pm 0.40$ | $85.91 \pm 0.15$ / $67.09 \pm 0.15$ | $94.44 \pm 0.18$ / $84.83 \pm 0.20$ | $98.29 \pm 0.10$ / $94.90 \pm 0.18$ | $99.59 \pm 0.03$ / $98.95 \pm 0.09$ |
| `resnet` (ResNet-18 (GN)) | `same_real_global` | Per-Frame | — | — | — | — | — | $93.66 \pm 0.26$ / $83.73 \pm 0.66$ |
| `resnet` (ResNet-18 (GN)) | `same_real_global` | Equal-Total ($P/5$) | — | — | — | — | — | — |
| `vit` (ViT-Tiny) | `plain` | Total=Frame | $68.27 \pm 0.22$ / $36.10 \pm 0.93$ | $75.18 \pm 0.27$ / $44.45 \pm 0.29$ | $78.97 \pm 0.31$ / $50.88 \pm 0.59$ | $79.69 \pm 0.09$ / $51.91 \pm 0.44$ | $79.55 \pm 0.19$ / $51.72 \pm 0.56$ | $79.91 \pm 0.25$ / $52.75 \pm 0.66$ |
| `vit` (ViT-Tiny) | `same_real_spatial` | Per-Frame | $75.12 \pm 0.27$ / $50.15 \pm 0.53$ | $86.04 \pm 0.36$ / $67.81 \pm 0.46$ | $94.22 \pm 0.24$ / $84.22 \pm 0.28$ | $96.91 \pm 0.17$ / $91.24 \pm 0.77$ | $97.93 \pm 0.16$ / $94.62 \pm 0.24$ | $98.27 \pm 0.11$ / $95.48 \pm 0.21$ |
| `vit` (ViT-Tiny) | `same_real_spatial` | Equal-Total ($P/5$) | $49.05 \pm 0.16$ / $28.05 \pm 0.29$ | $67.88 \pm 0.32$ / $41.48 \pm 0.23$ | $83.05 \pm 0.25$ / $61.41 \pm 0.66$ | $91.55 \pm 0.33$ / $78.52 \pm 0.62$ | $96.32 \pm 0.13$ / $89.94 \pm 0.65$ | $98.38 \pm 0.17$ / $95.61 \pm 0.27$ |
| `vit` (ViT-Tiny) | `same_real_global` | Per-Frame | — | — | — | — | — | $91.43 \pm 0.20$ / $77.81 \pm 0.66$ |
| `vit` (ViT-Tiny) | `same_real_global` | Equal-Total ($P/5$) | — | — | — | — | — | — |
| `fno` (FNO-2D) | `plain` | Total=Frame | $66.50 \pm 0.24$ / $34.68 \pm 0.61$ | $74.85 \pm 0.16$ / $45.49 \pm 0.68$ | $79.02 \pm 0.07$ / $50.09 \pm 0.57$ | $79.93 \pm 0.16$ / $51.76 \pm 0.39$ | $80.42 \pm 0.08$ / $52.17 \pm 0.34$ | $80.41 \pm 0.14$ / $52.07 \pm 0.40$ |
| `fno` (FNO-2D) | `same_real_spatial` | Per-Frame | $76.96 \pm 0.22$ / $52.52 \pm 0.51$ | $88.92 \pm 0.19$ / $74.15 \pm 0.41$ | $96.69 \pm 0.06$ / $90.72 \pm 0.40$ | $98.73 \pm 0.09$ / $96.79 \pm 0.13$ | $99.40 \pm 0.09$ / $98.27 \pm 0.29$ | $99.55 \pm 0.06$ / $98.67 \pm 0.16$ |
| `fno` (FNO-2D) | `same_real_spatial` | Equal-Total ($P/5$) | $48.25 \pm 0.28$ / $28.13 \pm 0.38$ | $68.77 \pm 0.28$ / $43.58 \pm 0.30$ | $85.69 \pm 0.21$ / $66.40 \pm 0.48$ | $94.42 \pm 0.11$ / $84.65 \pm 0.26$ | $98.31 \pm 0.12$ / $94.87 \pm 0.22$ | $99.53 \pm 0.03$ / $98.70 \pm 0.12$ |
| `fno` (FNO-2D) | `same_real_global` | Per-Frame | — | — | — | — | — | $92.16 \pm 0.25$ / $79.12 \pm 0.84$ |
| `fno` (FNO-2D) | `same_real_global` | Equal-Total ($P/5$) | — | — | — | — | — | — |
| `vmamba` (VMamba) | `plain` | Total=Frame | $65.14 \pm 0.29$ / $34.10 \pm 0.62$ | $73.73 \pm 0.14$ / $42.35 \pm 0.40$ | $77.52 \pm 0.22$ / $48.55 \pm 0.37$ | $78.47 \pm 0.25$ / $50.40 \pm 0.90$ | $78.21 \pm 0.25$ / $49.75 \pm 0.41$ | $77.46 \pm 0.37$ / $48.75 \pm 1.04$ |
| `vmamba` (VMamba) | `same_real_spatial` | Per-Frame | $72.41 \pm 0.43$ / $47.27 \pm 0.34$ | $84.47 \pm 0.10$ / $65.56 \pm 0.45$ | $92.68 \pm 0.32$ / $81.19 \pm 0.52$ | $95.85 \pm 0.25$ / $88.73 \pm 0.48$ | $96.72 \pm 0.16$ / $91.55 \pm 0.54$ | $97.30 \pm 0.23$ / $93.05 \pm 0.66$ |
| `vmamba` (VMamba) | `same_real_spatial` | Equal-Total ($P/5$) | $6.67 \pm 0.00$ / $6.67 \pm 0.00$ | $63.29 \pm 0.97$ / $38.73 \pm 0.20$ | $81.53 \pm 0.33$ / $58.93 \pm 0.41$ | $90.16 \pm 0.17$ / $75.11 \pm 0.37$ | $95.04 \pm 0.22$ / $86.93 \pm 0.34$ | $97.34 \pm 0.22$ / $92.75 \pm 0.69$ |
| `vmamba` (VMamba) | `same_real_global` | Per-Frame | — | — | — | — | — | $90.52 \pm 0.36$ / $76.56 \pm 0.85$ |
| `vmamba` (VMamba) | `same_real_global` | Equal-Total ($P/5$) | — | — | — | — | — | — |
---

## 7. Codebase Catalog: All 10 Registered Backbones & Conditioning Options

A scan of `csc/models/backbones/`, `csc/models/conditioning/encoders.py`, `csc/models/layers/modulation.py`, and `csc/configs/model.py` defines the **10 neural-network backbones** and conditioning taxonomy used in the paper.

### 7.1 Registered Backbones & Supported Conditioning Mechanisms

| Registry Name & Config Class | Source File | Architectural Family | Supported Conditioning Mechanisms (`config.supports`) |
| :--- | :--- | :--- | :--- |
| **`cnn`** (`CNNConfig`) | `csc/models/backbones/cnn.py` | 3-stage 2D ConvNet with GroupNorm & $2\times 2$ max-pooling | `none`, `film`, `channel_concat` |
| **`resnet18_gn`** (`ResNetConfig`) | `csc/models/backbones/resnet.py` | Residual network with $3\times 3$ stem and GroupNorm | `none`, `film`, `channel_concat` |
| **`convnext`** (`ConvNeXtConfig`) | `csc/models/backbones/convnext.py` | Modern ConvNet with $7\times 7$ depthwise convs and LayerScale | `none`, `film`, `channel_concat` |
| **`shufflenet`** (`ShuffleNetV2Config`) | `csc/models/backbones/shufflenet.py` | Lightweight depthwise-separable ConvNet with channel shuffle | `none`, `film`, `channel_concat` |
| **`fno`** (`FNO2DConfig`) | `csc/models/backbones/fno.py` | 2D Fourier Neural Operator (`SpectralConv2d`) | `none`, `film`, `channel_concat` |
| **`mixer`** (`MixerConfig`) | `csc/models/backbones/mixer.py` | All-MLP architecture alternating token- and channel-mixing MLPs | `none`, `film`, `channel_concat` |
| **`vit`** (`ViTConfig`) | `csc/models/backbones/vit.py` | Vision Transformer with radial–angular positional encoding and register tokens | `none`, `adaln`, `adaln_zero`, `token_concat`, `token_concat_mid`, `channel_concat` |
| **`swin`** (`SwinConfig`) | `csc/models/backbones/swin.py` | Hierarchical Vision Transformer with shifted window attention | `none`, `adaln`, `adaln_zero`, `token_concat`, `channel_concat` |
| **`funnel_vit`** (`FunnelViTConfig`) | `csc/models/backbones/funnel_vit.py` | Hierarchical Transformer with progressive $2\times$ query pooling | `none`, `adaln`, `adaln_zero`, `token_concat`, `channel_concat` |
| **`vmamba`** (`VMambaConfig`) | `csc/models/backbones/vmamba.py` | 2D Vision Mamba (S6) with 4-way selective scan (`SelectiveScan2d`) | `none`, `adaln_zero`, `film`, `token_concat`, `channel_concat` |

### 7.2 Conditioning Options (`ConditioningConfig` in `csc/configs/model.py`)

1. **Mechanisms (`mechanism`):** `none` (unconditioned), `channel_concat` (input channel stacking), `film` (per-channel FiLM), `adaln` / `adaln_zero` (adaptive LayerNorm with optional zero-initialized residual gates), `token_concat` / `token_concat_mid` (pilot patch tokens appended for joint mixing).
2. **Reference Set Encoders (`encoder`):** `cnn_deepsets` (4-block CNN + mode embedding + masked `[mean, max, std]` pooling, used in the paper) and `cnn_mean` (masked mean pooling).
3. **Reference Scopes (`scope`):** `same_realization` (matched turbulence realization), `same_cn2` (independent realization at the same $C_n^2$), `global`, `shuffled`.
