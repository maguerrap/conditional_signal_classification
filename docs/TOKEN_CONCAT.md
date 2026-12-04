# Token concatenation: pilots as extra tokens

This note documents **token concatenation**, the transformer/state-space analogue of channel concatenation, and the experiment that evaluates it. It is the reference for the implementation in `csc/models/backbones/vit.py`, `csc/models/backbones/funnel_vit.py`, `csc/models/backbones/swin.py`, and `csc/models/backbones/vmamba.py` and for the corresponding appendix section of the manuscript.

## 1. Idea

Channel concatenation (`channel_concat`) stacks the $K$ received pilot intensities with the signal as extra *input channels*. The pilots and the signal therefore share one pixel grid from the first layer onward, and the network can compare their distortions locally.

Token concatenation does the same in **token space**:

1. Each pilot image is tokenized by the **same** patch/stem embedding as the signal, so its tokens live in the same feature space.
2. Each pilot token receives
   - the **same positional encoding** as the signal token at the same location (so "same place in the beam" is explicit),
   - a learned **modality** vector (initialized to zero) marking it as a pilot token,
   - a learned **mode-label embedding** $e(k)$, `nnx.Embed(num_modes + 1, dim)` indexed by `cond_chars`, where index `num_modes` is reserved for padding. It is added to every token of pilot $k$. This is how the label enters; channel concatenation instead encodes it by slot order.
3. The pilot tokens are appended to the signal tokens. The backbone mixes them with its own token-mixing operator (attention or scan).
4. Masked pilot slots (`cond_mask == 0`, used when $K < K_{\max}$) cannot influence the output.
5. The classification head pools **only the signal tokens**.

Compared with global conditioning (set encoder → vector $\mathbf{z}$ → FiLM/AdaLN-Zero), token concatenation keeps **where** in the image each pilot feature is. Compared with channel concatenation, the pilots are processed by the full depth of token mixing rather than fused in the first convolution.

## 2. Per-backbone design

| Backbone | Mechanism name | How pilot tokens are mixed with signal tokens |
|---|---|---|
| ViT-Tiny | `token_concat` (existing) | Global self-attention over `[signal (N), pilot_1 (N), …, pilot_K (N)]` in **every** block. |
| ViT-Tiny | `token_concat_mid` (new) | Same, but pilot tokens are appended only at block `depth // 2`. The first half of the blocks sees the signal alone, and the second half runs joint attention. |
| Funnel-ViT | `token_concat` (new) | Each pilot is carried as its **own grid** alongside the signal grid. At every funnel stage, each pilot grid is pooled with the same `pool_grid` as the signal, so pilot and signal tokens stay spatially aligned. Joint self-attention runs over `[registers, signal grid, pilot grids]`. In pooled-query blocks, the queries are the pooled signal and pilot grids, and the keys/values are the unpooled joint sequence. |
| Swin-Tiny | `token_concat` (new) | **Window-joint attention.** Each pilot grid is windowed (and cyclically shifted) exactly like the signal. Inside each window, attention runs over the signal tokens of that window together with the tokens of the **co-located** window of every pilot: $(1+K)M^2$ tokens. Attention and MLP weights are shared across streams, and masked pilots are excluded as keys. Patch merging is applied to each pilot grid with the **shared** merging layer. This Swin implementation has no relative-position bias and no shifted-window mask, so there was nothing to tile. Instead, a **fixed** (parameter-free) radial–angular positional code is added to the signal tokens and identically to every pilot's tokens after patch embedding, for this arm only. A pilot token and the signal token at the same pixel therefore share a position code. |
| VMamba | `token_concat` (new) | **Width tiling.** The signal and the $K$ pilot token maps are placed side by side along the width, giving one map of size $h\times(1+K)w$ (this VMamba is isotropic, so the blocks stay aligned through the whole depth). SS2D's row-major scans visit row $i$ of the signal followed by row $i$ of each pilot, so co-located content is adjacent in the scan. A fixed radial–angular positional code is added identically to the signal and to every pilot block (this arm only; zero parameters). Masked pilot blocks are zeroed after embedding and **re-zeroed after every block**, so their content cannot reach the signal. The scan's input-independent decay still makes the output depend on the *number* of masked slots, which is irrelevant here since the study always uses $K=K_{\max}=4$. Only the signal block is pooled. |

The label embedding, modality vector and positional encoding are added once, at tokenization (after the patch embedding). ViT and Funnel-ViT reuse their own positional encoding. Swin and VMamba have none, so a fixed, parameter-free code is added to both streams in this arm. In every backbone the only new parameters are the modality vector (dim) and the label table ($(K_\max+1)\times$dim): +576 for Swin, +384 for VMamba and +1,152 for ViT/Funnel-ViT. No set encoder is built for this arm.

## 3. Correctness tests (per backbone)

Each implementation has tests (`tests/test_token_concat_funnel_vit.py`, `tests/test_token_concat_swin.py`, `tests/test_token_concat_vmamba.py`, `tests/test_token_concat_mid_vit.py`, and the existing ViT tests) that check:

1. **Runs.** The forward pass works with `k_max=4`, `scope="same_realization"`, `pilot_char_type="index"`, and returns logits of shape `(B, 15)`.
2. **Pilots matter.** Changing the content of a valid pilot changes the logits.
3. **Masked pilots do not matter.** Changing the content of a masked pilot leaves the logits unchanged (to numerical tolerance).
4. **Labels matter.** Changing `cond_chars` of a valid pilot changes the logits.
5. **Pooling.** Only signal tokens are pooled: the pooled feature dimension equals the plain model's.
6. **Shared embedding.** No extra patch-embedding parameters are created; the only new parameters are the modality vector and the label embedding.

## 4. Experiment

The protocol is the same as for the other conditioning arms of the paper.

- **Data:** uniform $1000\times 1000\times 200$ dataset `data/v2/study50_pilots_hrmix`, $K=4$ same-realization pilots, 13 $C_n^2$ levels.
- **Arms:** `same_real_token_concat` for ViT-Tiny, Funnel-ViT, Swin-Tiny and VMamba, and `same_real_token_concat_mid` for ViT-Tiny.
- **Training:** 10,000 steps, AdamW, warm-up 500 steps, 5 seeds. The peak learning rate is swept over $\{10^{-4}, 3\times10^{-4}, 10^{-3}, 3\times10^{-3}, 5\times10^{-3}, 10^{-2}\}$ and **selected on validation** per backbone and arm. That gives 30 runs per backbone and arm, 150 runs in total.
- **Outputs:** `runs/pilot_study/all_per_image_zscore_10k_hrmix_tok_lr<lr>/<backbone>/<arm>/seed<s>/`.
- **Analysis:** strong-turbulence accuracy ($C_n^2\in\{6.0,7.0,7.5,8.0\}\times10^{-8}$) and overall accuracy, mean ± sample std over 5 seeds, against the unconditioned, channel-concatenation and global-conditioning arms of the same backbones on the same data. The figure, table and appendix text are generated by `scripts/paper/plot_token_concat.py`.

## 5. Results ($1000\times 1000\times 200$, $K = 4$, validation-selected learning rate, 5 seeds)

Strong-turbulence test accuracy (overall accuracy in parentheses). Generated by `scripts/paper/plot_token_concat.py` (`optics_letters/figures/token_concat/`, `optics_letters/figures/tables/table_token_concat.tex`).

| Backbone | No pilots | Set encoder + AdaLN-Zero | Channel concat | Token concat | Token concat, mid-depth | LR (token) |
|---|---|---|---|---|---|---|
| ViT-Tiny | 47.8 ± 0.4 (75.2) | 79.5 ± 1.1 (90.4) | 96.9 ± 0.3 (97.8) | 94.4 ± 0.9 (97.2) | 78.7 ± 1.7 (89.0) | 1e-3 (mid: 3e-4) |
| Funnel-ViT | 48.7 ± 0.9 (75.8) | 80.9 ± 0.7 (91.0) | 96.9 ± 0.3 (97.8) | 89.3 ± 0.4 (94.6) | — | 3e-4 |
| Swin-Tiny | 48.9 ± 0.4 (76.1) | 81.1 ± 0.5 (91.8) | 94.2 ± 0.5 (96.4) | 95.9 ± 1.0 (98.0) | — | 1e-3 |
| VMamba | 49.6 ± 0.3 (75.4) | 75.4 ± 2.0 (88.2) | 95.7 ± 0.8 (97.5) | 89.0 ± 0.6 (95.1) | — | 1e-2 (edge of grid) |

- **Attention over co-located positions (ViT, Swin):** token concatenation matches or exceeds channel concatenation (`+1.7 pp` on Swin-Tiny, `-2.5 pp` on ViT-Tiny) and beats global conditioning by ~15 pp.
- **Funnel-ViT (pilot tokens pooled every stage) and VMamba (scan-based mixing):** it still beats global conditioning by 8–14 pp but stays below channel concatenation.
- **ViT mid-depth:** injecting the pilots only at $L/2$ falls back to roughly the global-conditioning level (`78.7%` vs. `79.5%`), so the pilot information should enter early.
- **VMamba learning rate:** the selected value (`1e-2`) lies at the upper edge of the swept grid.
