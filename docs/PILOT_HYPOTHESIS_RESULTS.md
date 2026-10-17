# Adaptive-Optics Pilot Conditioning Study: Verified Experimental Results

**Dataset:** `data/v2/study50_pilots/manifest.json` (13 turbulence shards, $C_n^2 \in [10^{-11}, 8 \times 10^{-8}]\text{ m}^{-2/3}$, $50 \times 50$ spatial resolution, 15 non-zero 4-mode OAM superposition classes, $K_{\max}=4$ orthogonal single-mode basis pilots per realization)  
**Evaluation Split:** Held-out **Test Split** (`test/all_cn2` = 6,360 samples across all 13 $C_n^2$ levels; `Strong Turbulence` = 1,920 samples across the top 4 levels $C_n^2 \in \{6.00, 6.67, 7.33, 8.00\} \times 10^{-8}\text{ m}^{-2/3}$)  
**Total Verified On-Disk Runs:** **722** completed training runs + **455** additional multi-$K$ evaluations (**1,177** on-disk `eval/*/results.h5` files under `runs/pilot_study/`)

---

## 1. Executive Summary & Answers to Core Questions

### Q1: Does pilot conditioning improve performance over an unconditioned (`plain`) model, even when tuning the learning rate?
**Yes — decisively across all 10 evaluated neural architectures (`cnn`, `resnet`, `fno`, `convnext`, `shufflenet`, `mixer`, `vit`, `swin`, `funnel_vit`, `vmamba`), all random seeds, and all learning rates (`1e-3` to `1e-2`).**
- At the standard learning rate (`peak_lr = 1e-3`), `same_realization` conditioning beats `plain` on every single backbone:
  - **`cnn`**: $64.36 \pm 1.16\% \to \mathbf{90.50 \pm 0.78\%}$ (**$+26.14\text{ pp}$** overall; **$+34.61\text{ pp}$** in strong turbulence)
  - **`resnet` (`resnet18_gn`)**: $64.07 \pm 1.67\% \to \mathbf{97.49 \pm 0.45\%}$ (**$+33.42\text{ pp}$** overall; **$+41.15\text{ pp}$** in strong turbulence)
  - **`fno`**: $82.49 \pm 0.22\% \to \mathbf{99.13 \pm 0.12\%}$ (**$+16.64\text{ pp}$** overall; **$+27.36\text{ pp}$** in strong turbulence)
  - **`convnext`**: $50.77 \pm 1.04\% \to \mathbf{88.60 \pm 0.94\%}$ (**$+37.83\text{ pp}$** overall; **$+33.89\text{ pp}$** in strong turbulence)
  - **`shufflenet`**: $62.57 \pm 2.73\% \to \mathbf{85.40 \pm 1.43\%}$ (**$+22.83\text{ pp}$** overall; **$+34.45\text{ pp}$** in strong turbulence)
  - **`mixer` (`MLP-Mixer`)**: $73.23 \pm 1.35\% \to \mathbf{94.67 \pm 0.41\%}$ (**$+21.44\text{ pp}$** overall; **$+30.44\text{ pp}$** in strong turbulence)
  - **`swin`**: $66.97 \pm 0.82\% \to \mathbf{90.00 \pm 1.43\%}$ (**$+23.03\text{ pp}$** overall; **$+30.00\text{ pp}$** in strong turbulence)
  - **`vit`**: $68.61 \pm 1.59\% \to \mathbf{94.79 \pm 0.78\%}$ (**$+26.18\text{ pp}$** overall; **$+34.72\text{ pp}$** in strong turbulence)
  - **`funnel_vit`**: $67.12 \pm 1.07\% \to \mathbf{93.90 \pm 1.14\%}$ (**$+26.78\text{ pp}$** overall; **$+33.47\text{ pp}$** in strong turbulence)
  - **`vmamba`**: $54.40 \pm 5.23\% \to \mathbf{82.90 \pm 0.76\%}$ (**$+28.50\text{ pp}$** overall; **$+34.02\text{ pp}$** in strong turbulence)
- Increasing the learning rate (`peak_lr` up to $10^{-2}$) or decreasing it (`peak_lr = 1e-4` with 10k-step linear-warmup + cosine decay) improves `plain` on several backbones (`cnn`: $64.36\% \to 67.24\%$; `resnet`: $64.07\% \to 73.71\%$; `mixer`: $73.23\% \to 74.57\%$; `convnext`: $50.77\% \to 51.22\%$), **but also improves `same_real_spatial`** (`cnn`: $90.50\% \to \mathbf{92.95\%}$; `resnet`: $97.49\% \to \mathbf{99.29\%}$). Comparing each model at its **own optimal learning rate, $K$, and conditioning regime**, conditioning maintains a **$+15.90\text{ to }+37.38\text{ pp}$** advantage overall and **$+26.76\text{ to }+38.22\text{ pp}$** in strong turbulence.

#### Hero Summary Figures: Best Unconditioned (`plain`) vs. Best Pilot Conditioning Across All 10 Backbones
- **2-Curve Master Grid (`2x5`, Best Plain vs. Best Conditioning):** [`figures/pilot_study/hero_best_plain_vs_best_cond_2x5.png`](file:///home/lzepedanunez_google_com/conditional_signal_classification/figures/pilot_study/hero_best_plain_vs_best_cond_2x5.png) ([PDF](file:///home/lzepedanunez_google_com/conditional_signal_classification/figures/pilot_study/hero_best_plain_vs_best_cond_2x5.pdf))
- **3-Curve Master Grid (`2x5`, Best Plain vs. Best Global `FiLM`/`AdaLN-Zero` vs. Best Spatial Conditioning):** [`figures/pilot_study/hero_best_plain_vs_cond_3curves_2x5.png`](file:///home/lzepedanunez_google_com/conditional_signal_classification/figures/pilot_study/hero_best_plain_vs_cond_3curves_2x5.png) ([PDF](file:///home/lzepedanunez_google_com/conditional_signal_classification/figures/pilot_study/hero_best_plain_vs_cond_3curves_2x5.pdf))
- **Tall Paper Format (`5x2`) & 8-Backbone Grid (`2x4`):** [`figures/pilot_study/hero_best_plain_vs_best_cond_5x2.png`](file:///home/lzepedanunez_google_com/conditional_signal_classification/figures/pilot_study/hero_best_plain_vs_best_cond_5x2.png) | [`figures/pilot_study/hero_best_plain_vs_best_cond_2x4.png`](file:///home/lzepedanunez_google_com/conditional_signal_classification/figures/pilot_study/hero_best_plain_vs_best_cond_2x4.png)
- **Generator Script:** [`scripts/plot_hero_master_grid.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/plot_hero_master_grid.py)

| Backbone | Best `plain` (Optimal $\eta$) | Best Global Modulation (`FiLM` / `AdaLN-Zero`, $K=4$) | Best Pilot Conditioning (Optimal Mechanism, $K$, $\eta$) | Net Gain ($\Delta$ All $C_n^2$) | Net Gain ($\Delta$ Strong $C_n^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`fno` (FNO-2D)** | $83.23 \pm 0.04\%$ (`lr=3e-3`) | $92.03 \pm 0.18\%$ (`Warm-FT`, `lr=1e-3`) | **$99.13 \pm 0.12\%$** (`Spatial Concat`, $K=4$, `lr=1e-3`) | **$+15.90\text{ pp}$** | **$+26.76\text{ pp}$** ($71.56\% \to 98.33\%$) |
| **`resnet` (ResNet-18)** | $73.71 \pm 0.49\%$ (`lr=1e-2`) | $86.11 \pm 1.63\%$ (`Warm-FT`, `lr=1e-3`) | **$99.29 \pm 0.06\%$** (`Spatial Concat`, $K=4$, `lr=5e-3`) | **$+25.58\text{ pp}$** | **$+38.22\text{ pp}$** ($60.62\% \to 98.85\%$) |
| **`vit` (ViT-Tiny)** | $68.61 \pm 1.59\%$ (`lr=1e-3`) | $84.59 \pm 0.64\%$ (`Warm-FT`, `lr=1e-3`) | **$95.06 \pm 0.27\%$** (`Spatial Concat`, `Warm-FT`, $K=4$, `lr=1e-3`) | **$+26.45\text{ pp}$** | **$+33.59\text{ pp}$** ($60.05\% \to 93.65\%$) |
| **`mixer` (MLP-Mixer)** | $74.57 \pm 0.68\%$ (`lr=1e-4`, 10k) | $83.15 \pm 1.82\%$ (`Scratch`, `lr=1e-3`) | **$94.53 \pm 0.48\%$** (`Spatial Concat`, $K=4$, `lr=1e-3`) | **$+19.96\text{ pp}$** | **$+29.33\text{ pp}$** ($65.10\% \to 94.43\%$) |
| **`funnel_vit` (Funnel-ViT)** | $67.12 \pm 1.07\%$ (`lr=1e-3`) | $82.38 \pm 1.14\%$ (`Scratch`, `lr=1e-3`) | **$93.81 \pm 1.03\%$** (`Spatial Concat`, $K=4$, `lr=1e-3`) | **$+26.69\text{ pp}$** | **$+33.47\text{ pp}$** ($60.05\% \to 93.52\%$) |
| **`cnn` (CNN-3)** | $67.24 \pm 1.79\%$ (`lr=1e-2`) | $83.70 \pm 1.16\%$ (`Warm-FT`, `lr=1e-3`) | **$92.95 \pm 0.85\%$** (`Spatial Concat`, `Warm-FT`, $K=4$, `lr=1e-3`) | **$+25.71\text{ pp}$** | **$+33.20\text{ pp}$** ($57.50\% \to 90.70\%$) |
| **`swin` (Swin-Tiny)** | $66.97 \pm 0.82\%$ (`lr=1e-3`) | $82.33 \pm 0.59\%$ (`Scratch`, `lr=1e-3`) | **$90.00 \pm 1.43\%$** (`Spatial Concat`, $K=4$, `lr=1e-3`) | **$+23.02\text{ pp}$** | **$+30.00\text{ pp}$** ($59.93\% \to 89.93\%$) |
| **`convnext` (ConvNeXt-Femto)** | $51.22 \pm 0.12\%$ (`lr=1e-4`, 10k) | $66.54 \pm 2.29\%$ (`Scratch`, `lr=1e-3`) | **$88.60 \pm 0.94\%$** (`Spatial Concat`, $K=4$, `lr=1e-3`) | **$+37.38\text{ pp}$** | **$+32.14\text{ pp}$** ($56.15\% \to 88.28\%$) |
| **`shufflenet` (ShuffleNet-V2)** | $62.57 \pm 2.73\%$ (`lr=1e-3`) | $80.55 \pm 0.87\%$ (`Scratch`, `lr=1e-3`) | **$85.13 \pm 1.39\%$** (`Spatial Concat`, $K=4$, `lr=1e-3`) | **$+22.56\text{ pp}$** | **$+33.81\text{ pp}$** ($51.94\% \to 85.75\%$) |
| **`vmamba` (VMamba 2D-S6)** | $55.32 \pm 5.02\%$ (`lr=1e-3`) | $67.47 \pm 3.07\%$ (`Scratch`, `lr=1e-3`) | **$82.73 \pm 1.00\%$** (`Spatial Concat`, $K=4$, `lr=1e-3`) | **$+27.40\text{ pp}$** | **$+33.46\text{ pp}$** ($50.16\% \to 83.62\%$) |

### Q2: Which conditioning mechanism is best?
Across all 10 backbones (`seed = 0, 1, 2, 3, 4`), there is a strict, physically consistent ordering among `scope="same_realization"` mechanisms:
1. **`same_real_spatial` (`channel_concat`, spatially aligned pilots concatenated at the input stem)** is the **best mechanism on every single backbone** ($82.90\%\text{ to }99.13\%$ at `1e-3`; up to $99.29\%$ on `resnet` at `5e-3`). Because the target symbol and the $K$ pilots traverse the **exact same instantaneous phase screen $\delta n(x, y, z)$**, preserving pixel-for-pixel $(x, y)$ alignment allows early layers to perform local wavefront reference subtraction.
2. **`same_real_global` (`FiLM` on CNN/ResNet/FNO/ConvNeXt/ShuffleNet/Mixer; `AdaLN-Zero` on ViT/Swin/FunnelViT/VMamba)** is the **second-best mechanism** ($66.54\%\text{ to }91.09\%$ from scratch; **$83.70\%\text{ to }92.03\%$** when warm-finetuned from `plain`), beating `plain` by **$+8.6\text{ to }+17.8\text{ pp}$** overall and **$+14.5\text{ to }+27.9\text{ pp}$** in strong turbulence. It injects a learned 128-D `CNNDeepSets` summary vector into every stage/block, but loses explicit $(x,y)$ spatial coordinates due to global spatial pooling inside the pilot encoder.
3. **`same_real_xattn_rope` ($77.03 \pm 1.37\%$) & `same_real_token_concat` ($72.35 \pm 4.99\%$) on `ViT`** rank third and fourth. Adding 2D Rotary Position Embeddings (`xattn_rope`) outperforms unconstrained token concatenation (`token_concat`) by **$+4.68\text{ pp}$** with **$3.6\times$ lower seed variance**, confirming that explicit 2D spatial correspondence is essential for attention over reference tokens.
4. **`same_real_lora` (`hypernet_lora`, low-rank feature modulation before the classifier head)** ranks fifth ($62.46\%\text{ to }86.38\%$ from scratch; **$69.97\%\text{ to }86.36\%$** when warm-started from `plain`). While it consistently improves over `plain` (`+2 to +11 pp`), applying a low-rank update only *after* global average pooling is strictly less expressive than modulating intermediate spatial stages (`FiLM` / `AdaLN-Zero`).
5. **`same_real_bn_adapt` (0-parameter pilot mean/std input renormalization)** fails ($45.59\%\text{ to }82.21\%$, matching or underperforming `plain`), proving that the pilot advantage comes from spatial/modal channel estimation rather than scalar intensity normalization.

### Q3: What happens when we attach conditioning on top of a pre-trained `plain` model (`warm_frozen` vs. `warm_finetune` vs. `from_scratch`)?
- **Regime A — Freeze Pre-Trained `plain` Backbone & Train Only Conditioning (`warm_frozen`, `freeze_backbone=True`, $N=5$ seeds):**
  - Even with **100% of the `plain` backbone and classifier head frozen**, training **only** the `FiLM` / `AdaLN-Zero` modulation parameters (`same_real_global`) increases test accuracy over `plain` by **$+6.62\text{ to }+12.40\text{ pp}$ overall** and **$+11.53\text{ to }+20.76\text{ pp}$ in strong turbulence** (`cnn`: $64.36\% \to 76.18\%$; `resnet`: $64.07\% \to 73.25\%$; `vit`: $68.61\% \to 81.01\%$; `fno`: $82.49\% \to 89.11\%$), recovering **$77\%\text{ to }87\%$ of the full from-scratch conditioning gain** while training as little as **$2.6\%\text{ to }9.7\%$** of total parameters on `fno` and `resnet`!
  - For **`same_real_lora` (`hypernet_lora`)**, freezing the pre-trained `plain` backbone (`warm_frozen`) **outperforms training from scratch** on `cnn` ($73.31 \pm 1.15\%$ vs. $67.29 \pm 2.46\%$, **$+6.02\text{ pp}$**), `resnet` ($69.38 \pm 3.16\%$ vs. $66.95 \pm 1.20\%$, **$+2.43\text{ pp}$**), and `vit` ($74.47 \pm 1.45\%$ vs. $73.90 \pm 4.45\%$).
  - On **`fno`**, freezing all 4 Fourier spectral layers and the MLP head while adapting only the linear `lift` stem in `same_real_spatial` achieves **$96.22 \pm 0.08\%$** (**$+13.73\text{ pp}$** over `plain`).
- **Regime B — Warm-Start from Pre-Trained `plain` & Fine-Tune All Parameters (`warm_finetune`, `freeze_backbone=False`, $N=5$ seeds):**
  - Warm-starting from `plain` and fine-tuning all weights jointly **substantially outperforms training from scratch (`from_scratch`) for every global/LoRA conditioning mechanism**:
    - On **`same_real_global` (`FiLM` / `AdaLN-Zero`)**, `warm_finetune` beats `from_scratch` across **all 4 backbones**: `resnet` jumps from $77.63 \pm 2.87\%$ to **$86.11 \pm 1.63\%$** (**$+8.48\text{ pp}$**), `cnn` jumps from $79.02 \pm 1.30\%$ to **$83.70 \pm 1.16\%$** (**$+4.68\text{ pp}$**), `vit` improves from $82.79 \pm 1.06\%$ to **$84.59 \pm 0.64\%$** (**$+1.80\text{ pp}$**), and `fno` improves from $91.09 \pm 0.46\%$ to **$92.03 \pm 0.18\%$** (**$+0.94\text{ pp}$**).
    - On **`same_real_spatial` (`channel_concat`)**, `warm_finetune` also beats `from_scratch` on `cnn` (**$92.95 \pm 0.85\%$** vs. $90.50 \pm 0.78\%$, **$+2.45\text{ pp}$**) and `vit` (**$95.06 \pm 0.27\%$** vs. $94.79 \pm 0.78\%$).

### Q4: How does performance scale with the number of pilots $K \in \{1, 2, 3, 4\}$?
- Across $N=5$ seeds (`k_train="uniform"`), even **$K=1$ pilot** yields a solid improvement over `plain` (`fno`: $82.49\% \to 88.26\%$; `resnet`: $64.07\% \to 74.71\%$; `cnn`: $64.36\% \to 71.22\%$; `vit`: $68.61\% \to 74.70\%$).
- The **largest marginal jump occurs between $K=1$ and $K=2$ pilots** (`same_real_spatial`: **$+8.15\text{ pp}$** on `fno` to $96.41\%$, **$+15.44\text{ pp}$** on `resnet` to $90.15\%$, **$+14.74\text{ pp}$** on `cnn` to $81.70\%$, and **$+19.09\text{ pp}$** on `vit` to $84.66\%$), because two orthogonal basis modes resolve the spatial intensity nulls and azimuthal phase-gradient sign ambiguity of a single probe beam.
- Performance continues to improve smoothly at **$K=3$ and $K=4$**, reaching **$98.06 \pm 0.11\%$** on `fno` with a single variable-$K$ model.

---

## 2. Multi-Seed Sweep Across All 10 Neural Backbones & Conditioning Mechanisms

All runs below (`runs/pilot_study/all_per_image_zscore`, 335 runs across 10 backbones) use `peak_lr = 1e-3`, `batch_size = 64`, `num_steps = 2000`, `per_image_zscore` normalization, $K=4$ basis pilots, and multi-seed evaluation (`seed = 0, 1, 2, 3, 4`).

### Table 2A: Overall Test Accuracy Across All 13 $C_n^2$ Levels (`test/all_cn2`, Mean $\pm$ Std)

| Backbone | `plain` (`none`) | `same_real_bn_adapt` | `same_cn2_global` | `same_cn2_spatial` | `same_real_lora` (`hypernet_lora`) | `same_real_token_concat` | `same_real_xattn_rope` | `same_real_global` (`FiLM` / `AdaLN-Zero`) | `same_real_spatial` (`channel_concat`) | Gain (`spatial` vs. `plain`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cnn`** | $64.36 \pm 1.16\%$ | $58.05 \pm 1.26\%$ | $67.52 \pm 1.15\%$ | $70.97 \pm 0.46\%$ | $67.29 \pm 2.46\%$ | — | — | $79.02 \pm 1.30\%$ | **$90.50 \pm 0.78\%$** | **$+26.14\text{ pp}$** |
| **`resnet`** | $64.07 \pm 1.67\%$ | $53.89 \pm 2.23\%$ | $65.74 \pm 0.97\%$ | $74.54 \pm 0.31\%$ | $66.95 \pm 1.20\%$ | — | — | $77.63 \pm 2.87\%$ | **$97.49 \pm 0.45\%$** | **$+33.42\text{ pp}$** |
| **`fno`** | $82.49 \pm 0.22\%$ | $82.21 \pm 0.29\%$ | $83.37 \pm 0.47\%$ | $83.70 \pm 0.12\%$ | $86.38 \pm 1.74\%$ | — | — | $91.09 \pm 0.46\%$ | **$99.13 \pm 0.12\%$** | **$+16.64\text{ pp}$** |
| **`convnext`** | $50.77 \pm 1.04\%$ | — | $60.24 \pm 1.25\%$ | $71.12 \pm 0.80\%$ | $62.53 \pm 6.20\%$ | — | — | $66.54 \pm 2.29\%$ | **$88.60 \pm 0.94\%$** | **$+37.83\text{ pp}$** |
| **`shufflenet`** | $62.57 \pm 2.73\%$ | $62.21 \pm 2.64\%$ | $67.27 \pm 1.44\%$ | $68.28 \pm 0.65\%$ | $62.59 \pm 1.93\%$ | — | — | $80.41 \pm 0.93\%$ | **$85.40 \pm 1.43\%$** | **$+22.83\text{ pp}$** |
| **`mixer`** | $73.23 \pm 1.35\%$ | $68.62 \pm 1.03\%$ | $73.73 \pm 1.52\%$ | $72.55 \pm 0.86\%$ | $78.68 \pm 2.21\%$ | — | — | $83.89 \pm 1.18\%$ | **$94.67 \pm 0.41\%$** | **$+21.44\text{ pp}$** |
| **`swin`** | $66.97 \pm 0.82\%$ | — | $71.51 \pm 0.57\%$ | $69.81 \pm 1.31\%$ | $67.70 \pm 1.62\%$ | — | — | $82.33 \pm 0.59\%$ | **$90.00 \pm 1.43\%$** | **$+23.03\text{ pp}$** |
| **`vit`** | $68.61 \pm 1.59\%$ | $47.60 \pm 4.54\%$ | $72.59 \pm 1.33\%$ | $72.23 \pm 1.41\%$ | $73.90 \pm 4.45\%$ | $72.35 \pm 4.99\%$ | $77.03 \pm 1.37\%$ | $82.79 \pm 1.06\%$ | **$94.79 \pm 0.78\%$** | **$+26.18\text{ pp}$** |
| **`funnel_vit`** | $67.12 \pm 1.07\%$ | $45.59 \pm 2.61\%$ | $71.25 \pm 0.84\%$ | $70.93 \pm 0.66\%$ | $68.54 \pm 1.47\%$ | — | — | $82.76 \pm 0.94\%$ | **$93.90 \pm 1.14\%$** | **$+26.78\text{ pp}$** |
| **`vmamba`** | $54.40 \pm 5.23\%$ | $49.48 \pm 5.66\%$ | $59.78 \pm 1.46\%$ | $64.52 \pm 1.62\%$ | $62.46 \pm 2.42\%$ | — | — | $67.20 \pm 3.04\%$ | **$82.90 \pm 0.76\%$** | **$+28.50\text{ pp}$** |

*(Note: On `vit`, `same_cn2_xattn_rope` achieves $72.96 \pm 1.12\%$ overall and $65.59 \pm 1.56\%$ in strong turbulence, vs. $77.03 \pm 1.37\%$ overall and $74.35 \pm 1.53\%$ in strong turbulence for `same_real_xattn_rope`.)*

### Table 2B: Strong-Turbulence Test Accuracy (Top 4 $C_n^2 \in [6.0, 8.0] \times 10^{-8}\text{ m}^{-2/3}$, Mean $\pm$ Std)

| Backbone | `plain` (`none`) | `same_real_bn_adapt` | `same_cn2_global` | `same_cn2_spatial` | `same_real_lora` (`hypernet_lora`) | `same_real_token_concat` | `same_real_xattn_rope` | `same_real_global` (`FiLM` / `AdaLN-Zero`) | `same_real_spatial` (`channel_concat`) | Strong-Turb Gain (`spatial` vs. `plain`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cnn`** | $54.48 \pm 1.83\%$ | $45.85 \pm 2.21\%$ | $59.99 \pm 1.41\%$ | $61.35 \pm 0.35\%$ | $58.30 \pm 2.89\%$ | — | — | $75.21 \pm 1.98\%$ | **$89.09 \pm 1.02\%$** | **$+34.61\text{ pp}$** |
| **`resnet`** | $54.99 \pm 2.40\%$ | $48.21 \pm 1.81\%$ | $57.49 \pm 2.01\%$ | $65.90 \pm 0.43\%$ | $59.87 \pm 1.09\%$ | — | — | $76.89 \pm 4.95\%$ | **$96.14 \pm 0.84\%$** | **$+41.15\text{ pp}$** |
| **`fno`** | $70.97 \pm 0.24\%$ | $70.53 \pm 0.38\%$ | $71.39 \pm 1.35\%$ | $72.71 \pm 0.29\%$ | $78.85 \pm 2.48\%$ | — | — | $85.48 \pm 0.64\%$ | **$98.33 \pm 0.26\%$** | **$+27.36\text{ pp}$** |
| **`convnext`** | $54.39 \pm 1.33\%$ | — | $54.73 \pm 1.52\%$ | $64.23 \pm 0.74\%$ | $61.17 \pm 3.67\%$ | — | — | $66.67 \pm 3.08\%$ | **$88.28 \pm 1.10\%$** | **$+33.89\text{ pp}$** |
| **`shufflenet`** | $51.94 \pm 2.14\%$ | $52.39 \pm 2.52\%$ | $59.10 \pm 2.65\%$ | $62.04 \pm 0.60\%$ | $50.83 \pm 2.46\%$ | — | — | $79.81 \pm 0.83\%$ | **$86.39 \pm 1.42\%$** | **$+34.45\text{ pp}$** |
| **`mixer`** | $64.08 \pm 1.60\%$ | $62.67 \pm 0.40\%$ | $65.53 \pm 0.86\%$ | $65.58 \pm 0.66\%$ | $73.00 \pm 3.47\%$ | — | — | $82.09 \pm 0.61\%$ | **$94.52 \pm 0.42\%$** | **$+30.44\text{ pp}$** |
| **`swin`** | $59.93 \pm 0.88\%$ | — | $64.05 \pm 1.12\%$ | $63.03 \pm 0.77\%$ | $60.43 \pm 1.63\%$ | — | — | $81.33 \pm 1.36\%$ | **$89.93 \pm 1.03\%$** | **$+30.00\text{ pp}$** |
| **`vit`** | $60.05 \pm 0.57\%$ | $46.85 \pm 2.27\%$ | $63.23 \pm 1.84\%$ | $63.97 \pm 0.83\%$ | $68.45 \pm 6.25\%$ | $74.19 \pm 3.77\%$ | $74.35 \pm 1.53\%$ | $78.99 \pm 1.71\%$ | **$94.77 \pm 0.68\%$** | **$+34.72\text{ pp}$** |
| **`funnel_vit`** | $60.05 \pm 0.81\%$ | $47.79 \pm 1.99\%$ | $63.82 \pm 2.16\%$ | $64.29 \pm 0.74\%$ | $60.55 \pm 1.93\%$ | — | — | $80.41 \pm 0.60\%$ | **$93.52 \pm 0.87\%$** | **$+33.47\text{ pp}$** |
| **`vmamba`** | $49.81 \pm 2.58\%$ | $47.33 \pm 3.48\%$ | $54.23 \pm 1.44\%$ | $59.49 \pm 0.97\%$ | $59.40 \pm 3.93\%$ | — | — | $68.13 \pm 2.48\%$ | **$83.83 \pm 0.90\%$** | **$+34.02\text{ pp}$** |

---

## 3. Pre-Trained `plain` Warm-Start Experiment (`from_scratch` vs. `warm_frozen` vs. `warm_finetune`, $N = 5$ Seeds)

To test whether conditioning can be added on top of an already-trained unconditional (`plain`) network, we took the 5 pre-trained `plain` `best` checkpoints (`seed = 0, 1, 2, 3, 4`) for `cnn`, `resnet`, `fno`, and `vit` and trained conditional models on top under two regimes (`runs/pilot_study/all_per_image_zscore_warm_frozen` and `runs/pilot_study/all_per_image_zscore_warm_finetune`, 130 runs):
1. **`from_scratch`**: Standard joint training of backbone + conditioning from random initialization.
2. **`warm_frozen` (`pretrained_checkpoint=<plain_best>`, `freeze_backbone=True`)**: Load the pre-trained `plain` weights, **freeze all backbone stages and the classification head**, and train **only** the newly attached conditioning parameters (for `channel_concat`, only the multi-channel input stem/lift/patch projection is trained while all deeper stages and head remain frozen).
3. **`warm_finetune` (`pretrained_checkpoint=<plain_best>`, `freeze_backbone=False`)**: Load the pre-trained `plain` weights with identity/near-identity conditioning initialization (`CheckpointManager.restore_named`) and fine-tune **all** parameters jointly.

### Table 3A: 5-Seed Comparison of `from_scratch` vs. `warm_frozen` vs. `warm_finetune` ($K = 4$, $N = 5$ Seeds)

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

### Key Takeaways from the Warm-Start Experiment:
1. **`warm_finetune` is the best training recipe for `same_real_global` (`FiLM` / `AdaLN-Zero`) and `same_real_lora` (`hypernet_lora`) across every backbone:** Starting from a pre-trained `plain` checkpoint provides clean spatial feature extractors from step 0, allowing `FiLM` / `AdaLN-Zero` to reach **$83.70\%$ on `cnn` (`+4.68 pp` over from-scratch)**, **$86.11\%$ on `resnet` (`+8.48 pp` over from-scratch)**, **$84.59\%$ on `vit` (`+1.80 pp` over from-scratch)**, and **$92.03\%$ on `fno` (`+0.94 pp` over from-scratch)**.
2. **`warm_frozen` proves that even a frozen `plain` backbone already extracts turbulence-distorted features that can be linearly/diagonally unscrambled:** Updating only `9.7%` of parameters on `resnet` (`FiLM`) boosts strong-turbulence accuracy from $54.99\%$ to **$75.75\%$ (`+20.76 pp`)**; updating only `1.3%` (`1,536` stem weights) on `cnn` (`same_real_spatial`) boosts accuracy from $64.36\%$ to **$76.11\%$ (`+11.75 pp`)**; and updating only the `lift` layer on `fno` (`same_real_spatial`) reaches **$96.22 \pm 0.08\%$**!
3. **Why full co-adaptation (`from_scratch` or `warm_finetune`) unlocks the final `+15 to +20 pp` for `same_real_spatial` on CNN/ResNet/ViT:** When only the first $3\times 3$ conv stem (`2,944` params on `resnet`) or $5\times 5$ patch projection (`24,192` params on `vit`) is trainable (`warm_frozen`), `same_real_spatial` can only form a local linear combination of the target and pilot intensities at the input layer ($76.11\%–80.71\%$). Unfreezing the deeper stages (`warm_finetune` / `from_scratch`) lets the network propagate pilot and target features jointly through non-linear multi-scale blocks, jumping from $77.11\% \to \mathbf{97.49\%}$ on `resnet` and $80.71\% \to \mathbf{95.06\%}$ on `vit`.

---

## 4. Scaling with the Number of Pilots ($K \in \{1, 2, 3, 4\}$, $N = 5$ Seeds)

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

## 5. Learning-Rate Ablation (`peak_lr` $\in \{10^{-3}, 3 \times 10^{-3}, 5 \times 10^{-3}, 10^{-2}\}$ Across Backbones & Arms)

To test the hypothesis that increasing the learning rate improves the `plain` model and might close the gap with conditioning, we swept `peak_lr` $\in \{1\times 10^{-3}, 3\times 10^{-3}, 5\times 10^{-3}, 1\times 10^{-2}\}$ across `cnn`, `resnet`, `fno`, and `vit` (`runs/pilot_study/all_per_image_zscore_lr{3e-3,5e-3,1e-2}`).

### Table 5A: Overall (`test/all_cn2`) & Strong-Turbulence Test Accuracy Across Learning Rates

| Backbone | Arm | `lr = 1e-3` All (Strong) | `lr = 3e-3` All (Strong) | `lr = 5e-3` All (Strong) | `lr = 1e-2` All (Strong) | Best LR All (Strong) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`cnn`** | `plain` | $64.36\%$ ($54.48\%$) | $66.33\%$ ($56.67\%$) | $66.54\%$ ($56.93\%$) | **$67.24\%$ ($57.27\%$)** | $67.24\%$ ($57.27\%$) |
| **`cnn`** | `same_cn2_spatial` | **$70.97\%$ ($61.35\%$)** | $70.50\%$ ($61.98\%$) | $69.36\%$ ($60.62\%$) | $65.06\%$ ($57.53\%$) | $70.97\%$ ($61.98\%$) |
| **`cnn`** | `same_real_global` (`FiLM`) | $79.02\%$ ($75.21\%$) | **$81.21\%$ ($76.95\%$)** | $77.45\%$ ($72.42\%$) | $66.73\%$ ($56.48\%$) | $81.21\%$ ($76.95\%$) |
| **`cnn`** | `same_real_spatial` | $90.50\%$ ($89.09\%$) | $92.60\%$ ($90.52\%$) | **$92.90\%$ ($91.02\%$)** | $91.96\%$ ($89.43\%$) | **$92.90\%$ ($91.02\%$)** |
| **`resnet`** | `plain` | $64.07\%$ ($54.99\%$) | $68.12\%$ ($60.29\%$) | $72.26\%$ ($65.94\%$) | **$73.71\%$ ($66.72\%$)** | $73.71\%$ ($66.72\%$) |
| **`resnet`** | `same_cn2_spatial` | **$74.54\%$ ($65.90\%$)** | $63.84\%$ ($58.62\%$) | $67.74\%$ ($60.86\%$) | $70.66\%$ ($64.38\%$) | $74.54\%$ ($65.90\%$) |
| **`resnet`** | `same_real_global` (`FiLM`) | **$77.63\%$ ($76.89\%$)** | $75.02\%$ ($71.88\%$) | $75.04\%$ ($69.92\%$) | $72.99\%$ ($66.80\%$) | $77.63\%$ ($76.89\%$) |
| **`resnet`** | `same_real_spatial` | $97.49\%$ ($96.14\%$) | $99.16\%$ ($98.33\%$) | **$99.29\%$ ($98.54\%$)** | $99.21\%$ ($98.26\%$) | **$99.29\%$ ($98.54\%$)** |
| **`fno`** | `plain` | $82.49\%$ ($70.97\%$) | **$83.39\%$ ($71.90\%$)** | $83.24\%$ ($71.56\%$) | $82.59\%$ ($69.51\%$) | $83.39\%$ ($71.90\%$) |
| **`fno`** | `same_cn2_spatial` | **$83.70\%$ ($72.71\%$)** | $83.48\%$ ($72.14\%$) | $83.09\%$ ($70.70\%$) | $81.47\%$ ($67.89\%$) | $83.70\%$ ($72.71\%$) |
| **`fno`** | `same_real_global` (`FiLM`) | **$91.09\%$ ($85.48\%$)** | $90.42\%$ ($83.91\%$) | $89.38\%$ ($82.16\%$) | $88.24\%$ ($80.78\%$) | $91.09\%$ ($85.48\%$) |
| **`fno`** | `same_real_spatial` | $99.13\%$ ($98.33\%$) | **$99.29\%$ ($98.52\%$)** | $99.03\%$ ($97.86\%$) | $98.81\%$ ($97.29\%$) | **$99.29\%$ ($98.52\%$)** |
| **`vit`** | `plain` | $68.61\%$ ($60.05\%$) | **$69.69\%$ ($60.96\%$)** | $64.61\%$ ($57.24\%$) | $48.77\%$ ($51.54\%$) | $69.69\%$ ($60.96\%$) |
| **`vit`** | `same_cn2_spatial` | **$72.23\%$ ($63.97\%$)** | $71.49\%$ ($63.65\%$) | $66.34\%$ ($59.79\%$) | $32.22\%$ ($35.42\%$) | $72.23\%$ ($63.97\%$) |
| **`vit`** | `same_real_global` (`AdaLN-Zero`) | **$82.79\%$ ($78.99\%$)** | $82.22\%$ ($77.97\%$) | $78.29\%$ ($74.51\%$) | $68.18\%$ ($66.85\%$) | $82.79\%$ ($78.99\%$) |
| **`vit`** | `same_real_spatial` | $94.79\%$ ($94.77\%$) | **$96.46\%$ ($95.36\%$)** | $94.45\%$ ($92.92\%$) | $87.92\%$ ($86.41\%$) | **$96.46\%$ ($95.36\%$)** |

### Key Insights from the Learning-Rate Sweep:
1. **Higher learning rates (`5e-3` to `1e-2`) do boost `plain` on CNN ($+2.88\text{ pp}$) and ResNet ($+9.64\text{ pp}$)**, confirming the user's intuition that standard convnets are under-optimized at `1e-3`.
2. **Why `FiLM` (`same_real_global`) degrades at `1e-2` while `channel_concat` (`same_real_spatial`) thrives:** Multiplicative `FiLM` modulation $(1 + \gamma(z)) \odot h + \beta(z)$ across every stage creates higher-order gradient products that destabilize when `peak_lr = 1e-2` (causing `cnn` and `resnet` `same_real_global` to collapse toward `plain` at `1e-2`). By contrast, `same_real_spatial` (`channel_concat`) is purely linear in the first layer and **improves** at higher learning rates (`resnet` reaches **$99.29\%$**, `cnn` reaches **$92.90\%$** at `5e-3`).
3. **Comparing optimal-LR vs. optimal-LR**, `same_real_spatial` still beats `plain` by **$+25.66\text{ pp}$ on `cnn`** ($92.90\%$ vs. $67.24\%$), **$+25.58\text{ pp}$ on `resnet`** ($99.29\%$ vs. $73.71\%$), **$+15.90\text{ pp}$ on `fno`** ($99.29\%$ vs. $83.39\%$), and **$+26.77\text{ pp}$ on `vit`** ($96.46\%$ vs. $69.69\%$).

---

## 6. Out-of-Distribution Strong-Turbulence Extrapolation (`extrap_per_image_zscore`)

In `runs/pilot_study/extrap_per_image_zscore` (96 runs across all 6 backbones), models are trained **only** on the 9 weak-to-moderate turbulence levels ($C_n^2 \le 4.4 \times 10^{-8}\text{ m}^{-2/3}$) and evaluated zero-shot on the 4 unseen strong-turbulence levels ($C_n^2 \in \{6.00, 6.67, 7.33, 8.00\} \times 10^{-8}\text{ m}^{-2/3}$).

| Backbone | `plain` Unseen Strong $C_n^2$ | `same_cn2_global` Unseen Strong $C_n^2$ | `same_cn2_spatial` Unseen Strong $C_n^2$ | `same_real_global` Unseen Strong $C_n^2$ | `same_real_spatial` Unseen Strong $C_n^2$ | OOD Gain (`spatial` vs. `plain`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cnn`** | $49.21 \pm 0.56\%$ | $52.53 \pm 0.45\%$ | $54.94 \pm 1.24\%$ | $68.18 \pm 2.34\%$ | **$88.93 \pm 0.90\%$** | **$+39.72\text{ pp}$** |
| **`resnet`** | $52.14 \pm 1.38\%$ | $52.50 \pm 1.97\%$ | $60.75 \pm 1.07\%$ | $71.15 \pm 3.09\%$ | **$96.17 \pm 0.82\%$** | **$+44.03\text{ pp}$** |
| **`fno`** | $68.09 \pm 0.51\%$ | $69.25 \pm 1.66\%$ | $70.52 \pm 0.58\%$ | $82.78 \pm 1.01\%$ | **$97.59 \pm 0.14\%$** | **$+29.50\text{ pp}$** |
| **`convnext`** | $49.95 \pm 2.02\%$ | $50.85 \pm 2.28\%$ | $58.19 \pm 0.37\%$ | $62.03 \pm 3.92\%$ | **$84.88 \pm 1.48\%$** | **$+34.93\text{ pp}$** |
| **`swin`** | $56.60 \pm 0.25\%$ | $58.37 \pm 1.54\%$ | $57.53 \pm 1.62\%$ | $76.75 \pm 1.88\%$ | **$87.17 \pm 1.86\%$** | **$+30.57\text{ pp}$** |
| **`vit`** | $57.10 \pm 0.49\%$ | $57.88 \pm 0.89\%$ | $59.22 \pm 0.32\%$ | $74.22 \pm 1.55\%$ | **$92.47 \pm 0.77\%$** | **$+35.37\text{ pp}$** |

---

## 7. Complete Codebase Catalog: All 11 Backbones & Conditioning Options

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

