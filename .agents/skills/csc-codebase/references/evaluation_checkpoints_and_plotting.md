# Checkpoints, Evaluation, Results & Plotting Reference Manual

This guide details how to load Orbax checkpoints, run single or batch evaluations, read `results.h5` and `predictions.h5` offline via `csc.eval.io`, and create analysis plots and reports.

---

## 1. Run Directory Structure & Loading Checkpoints

Every training run produces a self-contained directory:
```text
runs/<experiment_path>/<run_id>/
├── config.py                # Copy of the Python config module (if launched via csc-train)
├── config.json              # Resolved ExperimentConfig JSON
├── config_hash.txt          # 8-hex-char content hash
├── metadata.json            # Git SHA, CLI args, hardware info, timestamps
├── STATUS                   # JSON {"status": "DONE", ...}
├── DONE                     # Marker file written only when training + post-train eval succeed
├── summary.json             # Final train/val metrics summary
├── artifacts/
│   ├── model_summary.txt    # Parameter count, architecture breakdown, and input source
│   └── norm_stats.json      # Dataset normalisation mean/std (if dataset_zscore)
├── logs/
│   ├── train_metrics.jsonl  # Step-by-step training loss, accuracy, grad_norm, lr
│   ├── eval_metrics.jsonl   # Validation metrics every eval_every_steps
│   └── curves.h5            # SWMR HDF5 training curves (readable while run is in progress)
├── checkpoints/
│   ├── best/                # Best validation checkpoint (model-only Orbax state + metric.json)
│   │   ├── metric.json      # {"step": 9500, "value": 0.9965, "metrics": {...}}
│   │   └── state/           # Orbax StandardCheckpointer directory (zstd-compressed OCDBT)
│   ├── final/               # Final step checkpoint (model-only Orbax state + metric.json)
│   └── steps/               # Rolling full training state (model + optimizer + iterator)
└── eval/
    ├── best/                # Default post-training evaluation
    │   ├── results.h5
    │   └── predictions.h5   # Present when save_predictions=True
    ├── best_k0/ .. best_k4/ # K-scaling evaluations (--k 0..4)
    └── best_shuffled/       # Shuffled-pilot null test (--shuffle-pilots)
```

### Restoring a Model Checkpoint in Python
Named checkpoints (`best` and `final`) store only the model state (`nnx.state(model)`):

```python
from pathlib import Path
import jax.numpy as jnp
from flax import nnx

from csc.configs.serialize import read_json
from csc.models.build import build_model
from csc.train.checkpoint import CheckpointManager

run_dir = Path("runs/pilot_study/all_per_image_zscore_10k_hrmix/shufflenet/same_real_spatial/seed0/<run_id>")

# 1. Reconstruct the exact ModelConfig from config.json
exp_cfg = read_json(run_dir / "config.json")
model = build_model(exp_cfg.model, rngs=nnx.Rngs(exp_cfg.train.seed))

# 2. Restore weights in-place from checkpoints/best
ckpt_mgr = CheckpointManager(run_dir / "checkpoints")
record = ckpt_mgr.restore_named(model, "best")
model.eval()

# 3. Run forward inference on a batch
out = model(x, cond=cond, cond_mask=cond_mask, cond_chars=cond_chars, train=False)
pred_class = jnp.argmax(out.logits, axis=-1)  # (B,) indices in 0..14
```

### Cross-Conditioning Warm-Start (`CheckpointManager.restore_named`)
When `train.pretrained_checkpoint` points to a `plain` (`mechanism="none"`) checkpoint and `model` is a conditioned model (`film`, `adaln_zero`, `channel_concat`), `CheckpointManager.restore_named`:
1. Restores the `plain` checkpoint into a temporary `plain` model template.
2. Copies all matching parameter tensors by flat path.
3. For `channel_concat`, copies the 1-channel `plain` stem kernel into channel `0` of the `(1 + K)`-channel stem kernel and scales pilot channels `1..K` by `init_scale`.
4. For `adaln` and `adaln_zero`, transfers trained `plain` `LayerNorm` scale/bias into the modulation generator biases so step 0 matches the pretrained `plain` network when `init_scale == 0`.

---

## 2. Running Evaluation (`csc-eval`, `csc-sweep-eval`)

### Single Run (`csc-eval`)
```bash
# Standard evaluation on the best checkpoint:
csc-eval \
    --run <run_dir> \
    --manifest data/v2/study50_pilots_hrmix/manifest.json \
    --checkpoint best

# Zero-shot evaluation at K=2 pilots (ALWAYS pass --name for diagnostic variants):
csc-eval \
    --run <run_dir> \
    --manifest data/v2/study50_pilots_hrmix/manifest.json \
    --checkpoint best \
    --k 2 \
    --name best_k2 \
    --register configs/sweeps/pilot_hypothesis.py

# Shuffled-pilot null test:
csc-eval \
    --run <run_dir> \
    --manifest data/v2/study50_pilots_hrmix/manifest.json \
    --checkpoint best \
    --shuffle-pilots \
    --shuffle-seed 0 \
    --name best_shuffled \
    --register configs/sweeps/pilot_hypothesis.py

# Zero-shot Poisson shot noise + Gaussian read noise (--name REQUIRED):
csc-eval \
    --run <run_dir> \
    --manifest data/v2/study50_pilots_hrmix/manifest.json \
    --checkpoint best \
    --photons 100 \
    --read-sigma 0.02 \
    --name best_phot1e2 \
    --register configs/sweeps/pilot_hypothesis.py
```

### Multi-GPU Batch Evaluation (`csc-sweep-eval` / `python -m csc.launch.sweep_eval`)
```bash
python -m csc.launch.sweep_eval \
    --workdir runs/pilot_study/all_per_image_zscore_10k_hrmix \
    --manifest data/v2/study50_pilots_hrmix/manifest.json \
    --register configs/sweeps/pilot_hypothesis.py \
    --gpus 0-7 \
    --jobs-per-gpu 4
```

---

## 3. Reading `results.h5` and `predictions.h5`

### HDF5 Layout of `results.h5` (`csc/eval/writer.py`)
- **Root attributes (`f.attrs`):** `run_id`, `experiment`, `config_hash`, `model`, `head`, `conditioning`, `scope`, `k_max`, `eval_k`, `seed`, `n_params`, `checkpoint`, `checkpoint_step`, `schema_version`.
- **`/table`:** Flat structured dataset with columns `dataset`, `cn2`, `metric`, `value`, `ci_low`, `ci_high`.
- **`/scalars/<dataset_key>/<metric>`:** `<dataset_key>` is a nested HDF5 path, e.g. `lg15/res50_bin20/test/cn2_8.0e-08` or `lg15/res50_bin20/test/all_cn2`. Metrics:
  - Classification: `accuracy`, `balanced_accuracy`, `macro_f1`, `micro_f1`, `weighted_f1`, `matthews_corrcoef`, `cohen_kappa`, `top2_accuracy`, `top3_accuracy`, `exact_match_ratio`, `hamming_accuracy`
  - Loss & Calibration: `nll` (cross-entropy), `ece`, `adaptive_ece`, `mce`, `brier`
  - Communications & Info: `ser`, `ber`, `mutual_information_bits`, `normalized_mutual_information`, `conditional_entropy_bits`, `source_entropy_bits`
  - Selective prediction: `aurc`, `eaurc`, `auroc_msp`, `auroc_entropy`, `accuracy_at_coverage_{50,80,90,95}`, `coverage_at_risk_{0.01,0.05}`
- **`/per_class/<dataset_key>/{precision,recall,f1,support}`:** Shape `(15,)`.
- **`/per_mode/<dataset_key>/{ber,accuracy,auroc}`:** Shape `(4,)` (marginalized over the 4 LG basis modes).
- **`/confusion/<dataset_key>/{counts,row_norm}`:** Shape `(15, 15)`.
- **`/curves/{reliability,risk_coverage,error_hamming}/<dataset_key>/`:** Calibration and selective-prediction curves.
- **`/aggregate/{auac,mean_accuracy,worst_accuracy,degradation_per_decade,cn2_at_ser_0.01,cn2_at_ser_0.1}`:** Summaries across the $C_n^2$ test levels.
- **`/meta/{class_labels,cn2,dataset_names,mode_pl,n_samples}`:** Class bit strings, $C_n^2$ grid, and sample counts.

### Offline Analysis API (`csc.eval.io` — No JAX Required)
`csc.eval.io` imports only `h5py` and `numpy`:
```python
from csc.eval.io import (
    scan,
    load_results,
    select,
    pivot,
    load_confusion,
    load_curve,
    load_per_class,
    load_per_mode,
    load_meta,
    load_predictions,
    paired_correctness,
)

runs = scan("runs/pilot_study/all_per_image_zscore_10k_hrmix")
table = load_results(list(runs["path"]))
acc = select(table, metric="accuracy", model=["cnn", "resnet18_gn"])
cn2, run_ids, acc_matrix = pivot(acc, index="cn2", column="run_id", value="value")

conf = load_confusion(runs["path"][0], "lg15/res50_bin20/test/cn2_8.0e-08")
```

---

## 4. Reporting & Plotting Workflows

```bash
# Build a committable markdown index + summary.json of all evaluated runs:
python scripts/build_results_index.py --runs runs/pilot_study/all_per_image_zscore_10k_hrmix --out results/index.md

# Regenerate all paper figures and tables on CPU:
STAGES=figures scripts/paper/reproduce_all.sh
```

For custom offline plots, follow `notebooks/01_offline_analysis.ipynb`: scan `results.h5` via `csc.eval.io`, exclude `all_cn2` when plotting curves vs. $C_n^2$, and aggregate mean ± std across seeds.
