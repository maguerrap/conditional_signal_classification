# Real-Time Modulation-Only PEFT Sweep Status & Diagnostic Report
**Generated:** 2026-09-29 07:06:23 UTC  **Workdir:** `runs/modulation_peft_study`  **Progress:** 0 Done / 32 Running / 328 Pending / 0 Failed (Total: 360)
**Overall Completion:** `0/360` (0.0%)
## Parameter Efficiency Ratio by Backbone Architecture
| Backbone Architecture | Total Backbone Params | Trainable PEFT Modulation | PEFT Parameter Fraction (%) |
| :--- | :--- | :--- | :--- |
| **ResNet-18** | 11,180,687 | 247,680 | **2.21%** |
| **ConvNeXt-Femto** | 2,176,575 | 86,688 | **3.84%** |
| **Modal Projection** | 39,263 | 2,064 | **5.26%** |
| **MLP-Mixer** | 2,568,399 | 396,288 | **13.37%** |
| **ViT-Tiny** | 2,709,839 | 891,648 | **24.76%** |
| **Swin-Tiny** | 3,004,879 | 1,040,256 | **25.72%** |
| **ShuffleNetV2** | 377,295 | 106,448 | **22.00%** |
| **CNN Baseline** | 117,103 | 36,120 | **30.84%** |

## Active Training Snapshot (Sample of Running PEFT Cells)
| Backbone | Adaptation Arm | Learning Rate | Step / Total | Train Loss | Train Accuracy | Best Val Accuracy |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **modal_projection** | `peft_frozen_lct_uniform` | lr_3e-4 | 3,200 / 5,000 | N/A | N/A | **N/A** |
| **modal_projection** | `peft_frozen_lct_uniform` | lr_3e-4 | 2,700 / 5,000 | N/A | N/A | **N/A** |
| **modal_projection** | `peft_frozen_lct_k4` | lr_3e-4 | 2,600 / 5,000 | N/A | N/A | **N/A** |
| **cnn** | `peft_frozen_lct_k4` | lr_3e-4 | 2,300 / 5,000 | N/A | N/A | **N/A** |
| **cnn** | `peft_frozen_lct_uniform` | lr_3e-4 | 2,200 / 5,000 | N/A | N/A | **N/A** |
| **modal_projection** | `peft_frozen_lct_k4` | lr_3e-4 | 2,200 / 5,000 | N/A | N/A | **N/A** |
| **cnn** | `peft_frozen_lct_k4` | lr_3e-4 | 2,000 / 5,000 | N/A | N/A | **N/A** |
| **cnn** | `peft_frozen_lct_uniform` | lr_3e-4 | 2,000 / 5,000 | N/A | N/A | **N/A** |
| **modal_projection** | `peft_full_ft_lct_k4` | lr_3e-4 | 1,700 / 5,000 | N/A | N/A | **N/A** |
| **modal_projection** | `peft_full_ft_lct_k4` | lr_3e-4 | 1,700 / 5,000 | N/A | N/A | **N/A** |
| **shufflenet** | `peft_frozen_lct_uniform` | lr_3e-4 | 1,500 / 5,000 | N/A | N/A | **N/A** |
| **cnn** | `peft_full_ft_lct_k4` | lr_3e-4 | 1,400 / 5,000 | N/A | N/A | **N/A** |
| **cnn** | `peft_full_ft_lct_k4` | lr_3e-4 | 1,300 / 5,000 | N/A | N/A | **N/A** |
| **resnet** | `peft_frozen_lct_k4` | lr_3e-4 | 1,200 / 5,000 | N/A | N/A | **N/A** |
| **resnet** | `peft_frozen_lct_k4` | lr_3e-4 | 1,200 / 5,000 | N/A | N/A | **N/A** |
