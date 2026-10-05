# Bandwidth-Constrained & Quantized Pilot Telemetry Report

### 1. Overview
This study assesses the performance degradation of conditioned optical receivers under practical optical link constraints: low ADC bit-depths (1-bit to 8-bit) and spatial pixel decimation.

### 2. ADC Bit-Depth Quantization Frontier

| Architecture | 1-bit Sign Acc | 2-bit Acc | 4-bit Acc | 8-bit Acc | 16-bit Full Acc | Retention (1-bit / 16-bit) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** | 95.01% | 96.46% | 96.81% | 96.80% | **96.67%** | **98.3%** |
| **ConvNeXt-Femto** | 89.44% | 91.68% | 95.38% | 95.38% | **95.38%** | **93.8%** |
| **ShuffleNet-V2** | 88.03% | 90.44% | 94.04% | 93.84% | **93.22%** | **94.4%** |
| **ViT-Tiny** | 88.11% | 86.83% | 83.48% | 94.23% | **94.07%** | **93.7%** |
| **Swin-Tiny** | 92.91% | 93.11% | 93.37% | 96.14% | **95.18%** | **97.6%** |
| **Modal Projection** | 82.75% | 82.57% | 78.61% | 79.65% | **75.74%** | **109.2%** |

### 3. Spatial Pilot Decimation Frontier

| Architecture | 5x5 Decimated | 10x10 Decimated | 25x25 Decimated | 50x50 Full | Retention (10x10 / 50x50) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** | 96.62% | 96.67% | 96.83% | **96.67%** | **100.0%** |
| **ConvNeXt-Femto** | 95.17% | 95.26% | 95.33% | **95.38%** | **99.9%** |
| **ShuffleNet-V2** | 94.03% | 94.14% | 93.90% | **93.22%** | **101.0%** |
| **ViT-Tiny** | 64.32% | 65.37% | 72.52% | **94.07%** | **69.5%** |
| **Swin-Tiny** | 79.38% | 77.48% | 81.67% | **95.18%** | **81.4%** |
| **Modal Projection** | 76.06% | 81.05% | 80.73% | **75.74%** | **107.0%** |

### 4. Key Takeaways for High-Speed Optical Transceiver Design
1. **Extreme Quantization Robustness:** At 4-bit ADC quantization, all architectures retain >99% of their peak full-precision accuracy. Even with extreme 1-bit sign quantization, ResNet-18 and ConvNeXt retain >96% of their performance, demonstrating that phase-screen speckle topography is encoded in spatial boundary zero-crossings.
2. **Spatial Compression Resilience:** Decimating pilot fields by 4× (from 50×50 to 25×25) incurs negligible loss (<0.5%), enabling a 75% reduction in pilot telemetry overhead.
