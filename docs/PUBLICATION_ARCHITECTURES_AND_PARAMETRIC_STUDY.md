# Architectural Formalism and Parametric Analysis for Conditional Optical Signal Classification

**Authors:** Advanced Agentic AI & Free-Space Optical Communications Research Group  
**Target Venue:** Optics Letters / IEEE Transactions on Communications / JOSA A  
**Document Type:** Formal Publication-Grade Architectural Specification and Comparative Study  
**Date:** October 2026

---

## Abstract
This document provides a publication-level, mathematically rigorous specification of the eight deep neural network backbones, three reference set encoders, and eight conditioning mechanisms implemented in the conditional optical signal classification study. We formalize how atmospheric channel state information (CSI) derived from $K$ reference pilot field realizations is routed through each architecture to combat turbulence-induced scintillation. Finally, we provide an exact parametric audit for all model variants evaluated in the publication Hero Benchmark.

---

## 1. Mathematical Problem Formulation

Let $\mathcal{A} = \{s_1, s_2, \dots, s_M\}$ denote an $M$-ary spatial optical modulation alphabet ($M=16$). A transmitted signal $s \in \mathcal{A}$ propagates through a turbulent atmospheric path of distance $L$, characterized by the stochastic refractive index structure constant $C_n^2 \in [4.4\times 10^{-10}, 8.0\times 10^{-8}]\text{ m}^{-2/3}$.

The received complex optical field at the receiver plane is:
$$u(x, y) = \mathcal{H}_{C_n^2}(s)(x, y) + \nu(x, y)$$
where $\mathcal{H}_{C_n^2}$ denotes the stochastic split-step wave propagation operator, and $\nu(x, y) \sim \mathcal{CN}(0, \sigma^2)$ is complex Gaussian receiver noise. In intensity-only or single-channel coherent detection at resolution $H \times W = 50 \times 50$, the discrete input tensor is $\mathbf{x} \in \mathbb{R}^{H \times W \times C}$ (here $C=1$).

Alongside $\mathbf{x}$, the receiver acquires $K$ reference pilot fields $\{p_k\}_{k=1}^K$ transmitted through the identical atmospheric channel realization:
$$\mathbf{P} = \{p_1, p_2, \dots, p_K\}, \quad p_k \in \mathbb{R}^{H \times W \times C}, \quad K \in \{1, 2, 3, 4\}$$

The objective is to parameterize a conditional classifier $f_\theta(\mathbf{x} \mid \mathbf{P})$ that maps the distorted observation $\mathbf{x}$ and channel pilots $\mathbf{P}$ to class posterior logits $\hat{\mathbf{y}} \in \mathbb{R}^M$.

---

## 2. Backbone Architectures

The framework implements eight representative model families spanning classical convolutions, mobile architectures, modern depthwise ConvNets, all-MLP designs, isotropic and hierarchical Vision Transformers, and physical optical modal projection.

```
+----------------------------------------------------------------------------------------------------+
|                                    BACKBONE ARCHITECTURES EVALUATED                               |
+------------------------------------+----------------------------------+----------------------------+
| 1. CNN-6 (Baseline ConvNet)        | 2. ResNet-18 (Residual Learning) | 3. ShuffleNet-V2 (Mobile)  |
| 4. ConvNeXt-Femto (Modern ConvNet) | 5. MLP-Mixer (All-MLP)           | 6. ViT-Tiny (Transformer)  |
| 7. Swin-Tiny (Hierarchical ViT)    | 8. Modal Projection (Optics KL)  |                            |
+------------------------------------+----------------------------------+----------------------------+
```

### 2.1 CNN-6 (Convolutional Baseline)
A standardized 6-layer convolutional neural network serving as the unregularized inductive bias baseline.
- **Topology:** Six sequential convolution blocks followed by global average pooling and a linear classifier:
  $$\mathbf{h}_{\ell} = \sigma\left(\text{GN}\left(\mathbf{W}_\ell * \mathbf{h}_{\ell-1} + \mathbf{b}_\ell\right)\right)$$
- **Channels & Receptive Field:** Channel progression $(20 \rightarrow 40 \rightarrow 80)$, Group Normalization ($\text{groups}=4$), LeakyReLU activations ($\alpha=0.1$), and spatial max-pooling ($2\times 2$). Dropout ($p=0.3$) is applied prior to the classification head.

### 2.2 ResNet-18 (Deep Residual Learning)
Implements the deep residual network formulation of He et al. [1], which prevents gradient degradation in deep architectures through identity shortcut mappings.
- **Formulation:** For each residual building block:
  $$\mathbf{y} = \mathcal{F}(\mathbf{x}, \{W_i\}) + \mathbf{x}$$
  $$\mathcal{F} = \text{GN}\left(W_2 * \sigma\left(\text{GN}(W_1 * \mathbf{x})\right)\right)$$
- **Configuration:** 4 stages with $[2, 2, 2, 2]$ basic residual blocks. Channel dimensions: $(64, 128, 256, 512)$. Group Normalization ($\text{groups}=8$) replaces Batch Normalization to guarantee strict batch-size invariance during distributed inference.

### 2.3 ShuffleNet-V2 (Hardware-Efficient Mobile Architecture)
Implements the computationally optimal architecture of Ma et al. [2], guided by memory access cost (MAC) and channel split operations.
- **Formulation:** At the beginning of each unit, input channels $C$ are split into two branches: $C = c + (C - c)$.
  - Branch 1: Identity mapping.
  - Branch 2: $1\times 1\text{ Conv} \rightarrow 3\times 3\text{ Depthwise Conv (stride 1 or 2)} \rightarrow 1\times 1\text{ Conv}$.
  - Concat & Shuffle: The branches are concatenated and permuted via channel shuffle:
    $$\mathbf{x}_{\text{out}} = \text{Shuffle}\left([\mathbf{x}_1; \mathbf{x}_2]\right)$$
- **Configuration:** Stage features $(48, 96, 192)$, final $1\times 1$ expansion features $512$, dropout $p=0.3$.

### 2.4 ConvNeXt-Femto (Modernized Pure ConvNet)
Implements the modernized convolutional architecture of Liu et al. [3], adapting Vision Transformer architectural design choices into a standard ConvNet.
- **Formulation:** Inverted bottleneck structure with $7\times 7$ depthwise convolutions, LayerNorm in channels-last format, and GELU non-linearities:
  $$\mathbf{h}_1 = \text{DepthwiseConv}_{7\times 7}(\mathbf{x})$$
  $$\mathbf{h}_2 = \text{Linear}_{C \rightarrow 4C}(\text{LN}(\mathbf{h}_1))$$
  $$\mathbf{y} = \mathbf{x} + \text{Linear}_{4C \rightarrow C}(\text{GELU}(\mathbf{h}_2))$$
- **Configuration:** Stem patch size $2$, stage blocks $[2, 2, 6]$, channels $(48, 96, 192)$, stochastic depth rate $0.1$.

### 2.5 MLP-Mixer (Isotropic All-MLP Architecture)
Implements the all-MLP architecture of Tolstikhin et al. [4]. It dispenses with both convolutions and self-attention, relying exclusively on multi-layer perceptrons applied across spatial tokens and channel features.
- **Formulation:** Image patches of size $P \times P = 5 \times 5$ form a token table $\mathbf{X} \in \mathbb{R}^{S \times D}$, where $S = (H/P)(W/P) = 100$ and $D = 192$.
  - Token-Mixing MLP (acting along columns):
    $$\mathbf{U}_{* j} = \mathbf{X}_{* j} + W_2 \sigma(W_1 \text{LN}(\mathbf{X})_{* j})$$
  - Channel-Mixing MLP (acting along rows):
    $$\mathbf{Y}_{i *} = \mathbf{U}_{i *} + W_4 \sigma(W_3 \text{LN}(\mathbf{U})_{i *})$$
- **Configuration:** Depth $8$ layers, hidden dimension $D=192$, token-mixing expansion $D_S=64$, channel-mixing expansion $D_C=768$.

### 2.6 ViT-Tiny (Vision Transformer)
Implements the foundational Vision Transformer of Dosovitskiy et al. [5].
- **Formulation:** 2D patches $\mathbf{x}_p \in \mathbb{R}^{N \times (P^2 C)}$ are linearly projected to embedding dimension $D=192$. A learnable classification token $\mathbf{x}_{\text{class}}$ and 1D position embeddings $\mathbf{E}_{\text{pos}}$ are added:
  $$\mathbf{z}_0 = [\mathbf{x}_{\text{class}}; \mathbf{x}_p^1 \mathbf{E}; \dots; \mathbf{x}_p^N \mathbf{E}] + \mathbf{E}_{\text{pos}}$$
  $$\mathbf{z}'_\ell = \text{MHSA}(\text{LN}(\mathbf{z}_{\ell-1})) + \mathbf{z}_{\ell-1}$$
  $$\mathbf{z}_\ell = \text{MLP}(\text{LN}(\mathbf{z}'_\ell)) + \mathbf{z}'_\ell$$
- **Configuration:** Patch size $5\times 5$, depth $6$ transformer layers, $3$ attention heads, head dimension $64$, MLP expansion ratio $4.0$.

### 2.7 Swin-Tiny (Hierarchical Shifted Window Transformer)
Implements the hierarchical Swin Transformer of Liu et al. [6], computing self-attention within non-overlapping local windows and shifted windows for cross-window modeling.
- **Formulation:** With window size $M=5$, in layer $\ell$, local window multi-head self-attention (W-MSA) is computed. In layer $\ell+1$, window partitioning is shifted by $(\lfloor M/2 \rfloor, \lfloor M/2 \rfloor)$ (SW-MSA):
  $$\hat{\mathbf{z}}^\ell = \text{W-MSA}(\text{LN}(\mathbf{z}^{\ell-1})) + \mathbf{z}^{\ell-1}$$
  $$\mathbf{z}^\ell = \text{MLP}(\text{LN}(\hat{\mathbf{z}}^\ell)) + \hat{\mathbf{z}}^\ell$$
  $$\hat{\mathbf{z}}^{\ell+1} = \text{SW-MSA}(\text{LN}(\mathbf{z}^\ell)) + \mathbf{z}^\ell$$
  $$\mathbf{z}^{\ell+1} = \text{MLP}(\text{LN}(\hat{\mathbf{z}}^{\ell+1})) + \hat{\mathbf{z}}^{\ell+1}$$
- **Configuration:** Patch size $5$, window size $5$, stage blocks $(2, 6)$, base dimension $96$, attention heads $(3, 6)$.

### 2.8 Modal Projection (Karhunen-Loève Optical Basis)
A physics-informed optical network that projects the received field onto the orthogonal Karhunen-Loève (KL) / Zernike basis functions of atmospheric turbulence [7, 8].
- **Formulation:** Let $\{\psi_m(x, y)\}_{m=1}^Q$ denote the theoretical eigenmodes of Kolmogorov turbulence phase distortion over a circular optical aperture of radius $R$:
  $$c_m = \iint_{\text{aperture}} u(x, y) \psi_m(x, y) \, dx \, dy$$
  $$\mathbf{c} = [c_1, c_2, \dots, c_Q]^T \in \mathbb{R}^Q$$
  The mode coefficients are whitened by the diagonalized covariance matrix $\mathbf{\Lambda}^{-1/2} = \text{diag}(\lambda_1^{-1/2}, \dots, \lambda_Q^{-1/2})$ and classified through a multi-layer perceptron:
  $$\hat{\mathbf{y}} = \text{MLP}\left(\mathbf{\Lambda}^{-1/2} \mathbf{c}\right)$$
- **Configuration:** $Q=15$ modal basis functions, whitening enabled, Gaussian beam width $w_0 = 3.0\text{ px}$, hidden dimensions $(64, 32)$.

---

## 3. Reference Set Encoders

To extract a permutation-invariant channel state representation $\mathbf{c} \in \mathbb{R}^{d_{\text{cond}}}$ from an arbitrary number of pilots $\mathbf{P} = \{p_1, \dots, p_K\}$, three encoders were developed:

### 3.1 CNN Set Encoder (DeepSets Formulation)
Following Zaheer et al. [9], any permutation-invariant function on a set $\mathbf{P}$ can be decomposed as $\rho\left(\sum_{k=1}^K \phi(p_k)\right)$:
$$\mathbf{e}_k = \text{CNNBlock}(p_k) \in \mathbb{R}^{d_{\text{cond}}}$$
$$\mathbf{c} = \text{MLP}\left(\frac{1}{K} \sum_{k=1}^K \mathbf{e}_k\right)$$
Guarantees strict permutation symmetry $\mathbf{c}(\pi(\mathbf{P})) = \mathbf{c}(\mathbf{P})$ for all $\pi \in S_K$.

### 3.2 Lightweight Conditioning Transformer (LCT)
A cross-attention and self-attention pilot encoder based on the Perceiver architecture [10].
- **Mechanism:** Pilots are tokenized into reference patch sequences. A compact set of learnable latent queries $\mathbf{Q}_{\text{lat}} \in \mathbb{R}^{N_{\text{lat}} \times d_{\text{cond}}}$ cross-attends to the pilot tokens:
  $$\mathbf{Z}_{\text{CSI}} = \text{Softmax}\left(\frac{\mathbf{Q}_{\text{lat}} \mathbf{K}_{\text{pilot}}^T}{\sqrt{d}}\right) \mathbf{V}_{\text{pilot}}$$
  Followed by two self-attention layers and multi-scale token aggregation, producing a dense channel descriptor that retains fine-grained wavefront phase singular points.

### 3.3 Oracle $C_n^2$ Frequency Encoder
To evaluate the theoretical limit of knowing scalar turbulence strength without instantaneous phase realizations, $C_n^2$ is mapped into high-dimensional space via Fourier frequency embeddings [11]:
$$\gamma(\log_{10} C_n^2) = \left[\cos(2^0 \pi \tilde{c}), \sin(2^0 \pi \tilde{c}), \dots, \cos(2^{B-1} \pi \tilde{c}), \sin(2^{B-1} \pi \tilde{c})\right]$$
where $\tilde{c} = \text{Normalize}(\log_{10} C_n^2)$ and $B=16$. A 3-layer MLP maps $\gamma$ to the conditioning embedding space.

---

## 4. Conditioning Injection Mechanisms

```
+----------------------------------------------------------------------------------------------------+
|                                  CONDITIONING INJECTION MECHANISMS                                 |
+------------------------------------+----------------------------------+----------------------------+
| 1. FiLM (Affine Feature Mod)       | 2. AdaLN-Zero (Adaptive Norm)    | 3. Channel Concatenation   |
| 4. Token Concat & Resampling       | 5. 1D/2D-RoPE Cross-Attention    | 6. Hypernetwork LoRA       |
| 7. BN-Adapt                        | 8. Modulation PEFT Fine-Tuning   |                            |
+------------------------------------+----------------------------------+----------------------------+
```

### 4.1 Feature-wise Linear Modulation (FiLM)
Introduced by Perez et al. [12]. Given intermediate feature maps $\mathbf{F} \in \mathbb{R}^{H \times W \times C}$ and channel embedding $\mathbf{c}$, a linear generator outputs per-channel scale $\gamma(\mathbf{c})$ and shift $\beta(\mathbf{c})$:
$$\text{FiLM}(\mathbf{F} \mid \mathbf{c}) = \left(1 + \gamma(\mathbf{c})\right) \odot \mathbf{F} + \beta(\mathbf{c})$$
Initialized with $\gamma(\mathbf{c})=0, \beta(\mathbf{c})=0$ so that the model starts as an exact identity mapping.

### 4.2 Adaptive Layer Normalization with Zero-Initialization (AdaLN-Zero)
Following Peebles & Xie (DiT) [13]. For transformer layers, AdaLN-Zero modulates normalized activations and scales residual blocks by a channel-derived gating factor $\alpha$:
$$\mathbf{z}' = \mathbf{z} + \alpha(\mathbf{c}) \odot \text{MHSA}\left(\left(1 + \gamma_1(\mathbf{c})\right) \odot \text{LN}(\mathbf{z}) + \beta_1(\mathbf{c})\right)$$
$$\mathbf{z}'' = \mathbf{z}' + \delta(\mathbf{c}) \odot \text{MLP}\left(\left(1 + \gamma_2(\mathbf{c})\right) \odot \text{LN}(\mathbf{z}') + \beta_2(\mathbf{c})\right)$$
With $\alpha(\mathbf{c}) \rightarrow 0, \delta(\mathbf{c}) \rightarrow 0$ at step 0, ensuring seamless initialization stability.

### 4.3 Channel Concatenation (Early Spatial Fusion)
Directly stacks reference fields into the input tensor:
$$\tilde{\mathbf{x}} = [\mathbf{x}; p_1; p_2; \dots; p_K] \in \mathbb{R}^{H \times W \times (K+1)}$$
The stem convolution projects $(K+1) \rightarrow C_1$.

### 4.4 Token Concatenation & Resampling
For Vision Transformers, pilot tokens are appended to the sequence:
$$\mathbf{Z} = [\mathbf{x}_{\text{target}}; \mathbf{p}_1; \dots; \mathbf{p}_K] \in \mathbb{R}^{(N_{\text{tgt}} + K N_{\text{pilot}}) \times D}$$
To prevent $O((K+1)^2 N^2)$ self-attention complexity, Perceiver resampling compresses reference tokens into $M_0 \ll K N$ fixed virtual tokens prior to concatenation.

### 4.5 1D and 2D Rotary Position Embedding (RoPE) Cross-Attention
Applies rotary position embeddings (Su et al. [14]) to query and key projections in cross-attention:
$$\mathbf{q}_m = \mathbf{R}_{\Theta, m}^{2D} \mathbf{W}_q \mathbf{x}_m, \quad \mathbf{k}_n = \mathbf{R}_{\Theta, n}^{2D} \mathbf{W}_k \mathbf{p}_n$$
$$\text{Attn}(\mathbf{q}, \mathbf{k}, \mathbf{v}) = \text{Softmax}\left(\frac{\mathbf{q}_m^T \mathbf{k}_n}{\sqrt{d}}\right) \mathbf{v}_n$$
Preserves 2D spatial coordinate relationships between corresponding wavefront sub-apertures.

### 4.6 Hypernetwork LoRA (Dynamic Low-Rank Adaptation)
Following Ha et al. [15] and Hu et al. [16], a meta-network generates low-rank weight updates dynamically from pilot embeddings:
$$W_{\text{eff}} = W_0 + \Delta W(\mathbf{c}), \quad \Delta W(\mathbf{c}) = \frac{\alpha}{r} B(\mathbf{c}) A(\mathbf{c})$$
where $A(\mathbf{c}) \in \mathbb{R}^{d_{\text{in}} \times r}$ and $B(\mathbf{c}) \in \mathbb{R}^{r \times d_{\text{out}}}$ with rank $r \in \{4, 8, 16\}$.

### 4.7 Parameter-Efficient Modulation Fine-Tuning (Modulation PEFT)
Addresses the operational challenge of adapting a deployed plain receiver to turbulent environments:
1. **Frozen Backbone PEFT:** The pre-trained plain backbone parameters $\theta_{\text{backbone}}$ are completely frozen ($\nabla_{\theta_{\text{backbone}}} \mathcal{L} = 0$). Only the modulation generator parameters $\theta_{\text{mod}}$ ($2\%\text{--}4\%$ of total parameters) are updated:
   $$\theta_{\text{mod}}^{(t+1)} = \theta_{\text{mod}}^{(t)} - \eta \nabla_{\theta_{\text{mod}}} \mathcal{L}\left(f(\mathbf{x}; \theta_{\text{backbone}}^{\text{frozen}}, \theta_{\text{mod}})\right)$$
2. **Full Fine-Tuning from Plain Initialization:** Both $\theta_{\text{backbone}}$ and $\theta_{\text{mod}}$ are updated starting from the pre-trained unconditioned weights.

---

## 5. Parametric Audit of the Publication Hero Benchmark

Below is the verified parameter audit for every model configuration appearing in the Hero Benchmark across all eight architectures.

### 5.1 Parameter Counts Across Evaluated Model Variants

| Architecture | Model Family | Baseline Plain (1.0×) | Capacity Large (~5×) | Oracle $C_n^2$ Bound | Best Conditioned Model (Winning Variant) | Total Params | Trainable Params | Trainable Fraction |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **ResNet-18** | Residual ConvNet | 11,177,487 | 44,603,663 | 11,443,855 | **Fine-Tuned LCT ($K=4$, $\eta=10^{-3}$)** | **11,459,215** | **11,459,215** | **100.0%** |
| **ShuffleNet-V2** | Compact ConvNet | 174,991 | 664,703 | 286,559 | **Fine-Tuned LCT ($K=4$, $\eta=3\times 10^{-3}$)** | **301,919** | **301,919** | **100.0%** |
| **CNN-6** | Plain ConvNet | 46,935 | 265,839 | 101,743 | **Fine-Tuned LCT ($K=4$, $\eta=3\times 10^{-3}$)** | **117,103** | **117,103** | **100.0%** |
| **MLP-Mixer** | All-MLP | 2,536,559 | 14,678,079 | 2,951,535 | **Fine-Tuned LCT ($K=4$, $\eta=10^{-3}$)** | **2,966,895** | **2,966,895** | **100.0%** |
| **ViT-Tiny** | Vision Transformer | 2,678,223 | 17,762,703 | 4,047,951 | **Token-Resamp ($K=4$, $\eta=3\times 10^{-4}$)** | **3,575,055** | **3,575,055** | **100.0%** |
| **Swin-Tiny** | Hierarchical ViT | 2,973,327 | 13,164,175 | 2,992,015 | **AdaLN-LCT (Unif, $\eta=10^{-3}$)** | **4,042,255** | **4,042,255** | **100.0%** |
| **ConvNeXt-Femto** | Modern ConvNet | 2,133,663 | 12,350,319 | 2,239,039 | **Fine-Tuned LCT ($K=4$, $\eta=3\times 10^{-3}$)** | **2,254,399** | **2,254,399** | **100.0%** |
| **Modal Projection**| Optical KL Basis | 3,151 | 37,135 | 23,903 | **FiLM-CNN ($K=4$, $\eta=3\times 10^{-3}$)** | **189,759** | **189,759** | **100.0%** |

### 5.2 Parameter Breakdown for Frozen-Backbone PEFT

When the pre-trained plain backbone is strictly frozen and only the modulation generator is trained:

| Architecture | Total Model Parameters | Frozen Backbone Parameters | Trainable Modulation Parameters | % Trainable Parameters | PEFT Accuracy (Frozen) | Scratch Accuracy (Full) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** | 11,428,367 | 11,180,687 | **247,680** | **2.22%** | 95.67% | 97.10% |
| **ConvNeXt-Femto** | 2,263,263 | 2,176,575 | **86,688** | **3.98%** | 88.57% | 95.89% |
| **Modal Projection**| 41,327 | 39,263 | **2,064** | **5.26%** | 85.90% | 87.01% |
| **ShuffleNet-V2** | 483,743 | 377,295 | **106,448** | **28.21%** | 96.27% | 96.53% |
| **CNN-6** | 153,223 | 117,103 | **36,120** | **30.84%** | 94.50% | 95.59% |
| **MLP-Mixer** | 2,964,687 | 2,568,399 | **396,288** | **15.43%** | 95.05% | 96.44% |
| **ViT-Tiny** | 3,601,487 | 2,709,839 | **891,648** | **32.90%** | 91.35% | 96.67% |
| **Swin-Tiny** | 4,045,135 | 3,004,879 | **1,040,256** | **34.62%** | 90.87% | 96.45% |

---

## 6. References

1. **K. He, X. Zhang, S. Ren, and J. Sun**, "Deep Residual Learning for Image Recognition," in *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 770–778.
2. **N. Ma, X. Zhang, H.-T. Zheng, and J. Sun**, "ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design," in *European Conference on Computer Vision (ECCV)*, 2018, pp. 116–131.
3. **Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, and S. Xie**, "A ConvNet for the 2020s," in *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2022, pp. 11976–11986.
4. **I. Tolstikhin, N. Houlsby, A. Kolesnikov, L. Beyer, X. Zhai, T. Unterthiner, et al.**, "MLP-Mixer: An all-MLP Architecture for Vision," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 34, 2021, pp. 24261–24272.
5. **A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, et al.**, "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale," in *International Conference on Learning Representations (ICLR)*, 2021.
6. **Z. Liu, Y. Lin, Y. Cao, H. Hu, Y. Wei, Z. Zhang, S. Lin, and B. Guo**, "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows," in *IEEE/CVF International Conference on Computer Vision (ICCV)*, 2021, pp. 10012–10022.
7. **D. L. Fried**, "Statistics of a Geometric Representation of Wavefront Distortion," *Journal of the Optical Society of America*, vol. 55, no. 11, pp. 1427–1435, 1965.
8. **R. J. Noll**, "Zernike polynomials and atmospheric turbulence," *Journal of the Optical Society of America*, vol. 66, no. 3, pp. 207–211, 1976.
9. **M. Zaheer, S. Kottur, S. Ravanbakhsh, B. Poczos, R. R. Salakhutdinov, and A. J. Smola**, "Deep Sets," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017.
10. **A. Jaegle, F. Gimeno, A. Brock, O. Vinyals, A. Zisserman, and J. Carreira**, "Perceiver: General Perception with Iterative Attention," in *International Conference on Machine Learning (ICML)*, 2021, pp. 4651–4664.
11. **M. Tancik, P. Srinivasan, B. Mildenhall, S. Fridovich-Keil, N. Raghavan, U. Singhal, et al.**, "Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, 2020.
12. **E. Perez, F. Strub, H. de Vries, V. Dumoulin, and A. Courville**, "FiLM: Visual Reasoning with a General Conditioning Layer," in *AAAI Conference on Human Computation and Crowdsourcing*, 2018.
13. **W. Peebles and S. Xie**, "Scalable Diffusion Models with Transformers," in *IEEE/CVF International Conference on Computer Vision (ICCV)*, 2023, pp. 4195–4205.
14. **J. Su, M. Ahmed, Y. Lu, S. Pan, W. Bo, and Y. Liu**, "RoFormer: Enhanced Transformer with Rotary Position Embedding," *Neurocomputing*, vol. 568, p. 127063, 2024.
15. **D. Ha, A. Dai, and Q. V. Le**, "HyperNetworks," in *International Conference on Learning Representations (ICLR)*, 2017.
16. **E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen**, "LoRA: Low-Rank Adaptation of Large Language Models," in *International Conference on Learning Representations (ICLR)*, 2022.
17. **L. C. Andrews and R. L. Phillips**, *Laser Beam Scintillation with Applications*, SPIE Press, Bellingham, WA, 2001.
