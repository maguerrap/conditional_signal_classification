# Configurations

Every configuration in `configs/` is a Python module exposing `get_config()` (single data/experiment config) or `get_sweep()` (list of `ExperimentConfig` jobs).

```text
configs/
├── _base.py                           # Shared defaults (study50_pilots, 10k steps, AdamW + cosine)
├── data/
│   ├── study50_pilots.py              # Paper dataset: uniform 1000x1000x200 -> 50x50 (lg15/res50_bin20)
│   └── smoke64.py                     # Fast 64x64 local smoke-test dataset
├── experiments/                       # Ready-to-run single-model examples
│   ├── resnet_plain.py                # Unconditioned ResNet-18 (GN)
│   ├── resnet_channel_concat.py       # ResNet-18 (GN) + K=4 channel concatenation
│   ├── resnet_film.py                 # ResNet-18 (GN) + K=4 DeepSets + FiLM
│   ├── vit_token_concat.py            # ViT-Tiny + K=4 token concatenation
│   └── smoke_cnn.py                   # Minimal 64x64 pipeline smoke check
└── sweeps/
    ├── pilot_hypothesis.py            # Complete paper experiment suite (all 10 backbones & ablations)
    └── best_lrs.json                  # Validation-selected peak learning rates (30 backbone/arm cells)
```

All nested fields can be overridden from the command line using `--cfg.<dot.path>=<value>`.
