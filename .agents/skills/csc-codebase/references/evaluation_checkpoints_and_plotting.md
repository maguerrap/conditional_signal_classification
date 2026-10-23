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
│   ├── model_summary.txt    # Parameter count, architecture breakdown, and input source (Memmap vs HDF5)
│   └── norm_stats.json      # Dataset normalisation mean/std (if dataset_zscore)
├── logs/
│   ├── train_metrics.jsonl  # Step-by-step training loss, accuracy, grad_norm, lr
│   ├── eval_metrics.jsonl   # Validation metrics every eval_every_steps
│   └── curves.h5            # SWMR HDF5 training curves (readable while run is in progress)
├── checkpoints/
│   ├── best/                # Best validation checkpoint (model-only Orbax state + metric.json)
│   │   ├── metric.json      # {"step": 9500, "value": 0.9412, "metrics": {...}}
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
Named checkpoints (`best` and `final`) store only the model state (`nnx.state(model)`), making them lightweight to restore without constructing an optimizer:

```python
from pathlib import Path
import jax.numpy as jnp
from flax import nnx

from csc.configs.serialize import read_json
from csc.models.build import build_model
from csc.train.checkpoint import CheckpointManager

run_dir = Path("runs/<experiment_path>/<run_id>")

# 1. Reconstruct the exact ModelConfig from the run's config.json
exp_cfg = read_json(run_dir / "config.json")
model = build_model(exp_cfg.model, rngs=nnx.Rngs(exp_cfg.train.seed))

# 2. Restore weights in-place from checkpoints/best
ckpt_mgr = CheckpointManager(run_dir / "checkpoints")
record = ckpt_mgr.restore_named(model, "best")
model.eval()

# 3. Run forward inference on a batch
# x: (B, H, W, C) normalized observable
# cond: (B, K, H, W, C) normalized reference/pilot observables (if conditioned)
# cond_mask: (B, K) bool mask, cond_chars: (B, K) int pilot indices [0..3]
out = model(
    x,
    cond=cond,
    cond_mask=cond_mask,
    cond_chars=cond_chars,
    train=False,
)
pred_class = jnp.argmax(out.logits, axis=-1)  # (B,) indices in 0..14
```

### How Cross-Conditioning Warm-Start Works (`CheckpointManager.restore_named`)
When `train.pretrained_checkpoint` points to a `plain` (`mechanism="none"`) checkpoint and `model` is a conditioned model (`film`, `adaln_zero`, `channel_concat`, etc.), `CheckpointManager.restore_named` automatically:
1. Restores the `plain` checkpoint into a temporary `plain` model template.
2. Copies all matching parameter tensors by flat path.
3. For `channel_concat`, copies the 1-channel `plain` stem kernel into channel `0` of the `(1 + K)`-channel stem kernel and scales the pilot channels `1..K` by `init_scale`.
4. For `adaln` and `adaln_zero`, transfers the trained `plain` `LayerNorm` `scale` and `bias` into the modulation generator biases so step 0 reproduces the pretrained `plain` network when `init_scale == 0`.

---

## 2. Running Evaluation (`csc-eval`, `eval_many.py`, `csc.launch.sweep_eval`)

### Single Run (`csc-eval`)
```bash
# Standard evaluation on the best checkpoint:
csc-eval \
    --run <run_dir> \
    --manifest data/v2/study/manifest.json \
    --checkpoint best

# Zero-shot evaluation at K=2 references (csc-eval overwrites eval/<subname>; always pass --name for variants):
csc-eval \
    --run <run_dir> \
    --manifest data/v2/study50_pilots_hrmix/manifest.json \
    --checkpoint best \
    --k 2 \
    --name best_k2 \
    --register configs/sweeps/pilot_hypothesis.py

# Shuffled-reference null test:
csc-eval \
    --run <run_dir> \
    --manifest data/v2/study50_pilots_hrmix/manifest.json \
    --checkpoint best \
    --shuffle-pilots \
    --shuffle-seed 0 \
    --name best_shuffled \
    --register configs/sweeps/pilot_hypothesis.py

# Zero-shot evaluation under Poisson shot noise + Gaussian read noise (--name is REQUIRED here,
# otherwise eval/best/results.h5 is overwritten):
csc-eval \
    --run <run_dir> \
    --manifest data/v2/study50_pilots_hrmix/manifest.json \
    --checkpoint best \
    --photons 100 \
    --read-sigma 0.02 \
    --name best_phot1e2 \
    --register configs/sweeps/pilot_hypothesis.py
```

### Multi-GPU Batch Evaluation
The `csc-sweep-eval` console script is declared in `pyproject.toml` but **not installed** in the `jax` env. Two working options:
```bash
# (a) The paper helper: skips runs that already have the result unless --overwrite.
#     Its default manifest is the OLD dataset -- always pass --manifest.
python scripts/paper/eval_many.py --runs 'runs/pilot_study/<study>/*/*/seed*/*' --name best_k2 \
    --manifest data/v2/study50_pilots_hrmix/manifest.json

# (b) The sweep evaluator as a module (scans --workdir for completed runs missing eval/<subname>):
python -m csc.launch.sweep_eval \
    --workdir runs/pilot_study \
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
- **`/scalars/<dataset_key>/<metric>`:** `<dataset_key>` is a **nested HDF5 path** (not `__`-flattened), e.g. `lg15/res50_bin10/test/cn2_8.0e-08` or `lg15/res50_bin10/test/all_cn2`. Metrics:
  - Classification: `accuracy`, `balanced_accuracy`, `macro_f1`, `micro_f1`, `weighted_f1`, `matthews_corrcoef`, `cohen_kappa`, `top2_accuracy`, `top3_accuracy`, `exact_match_ratio`, `hamming_accuracy`
  - Loss & Calibration: `nll` (cross-entropy), `ece`, `adaptive_ece`, `mce`, `brier`
  - Communications & Info: `ser`, `ber`, `mutual_information_bits`, `normalized_mutual_information`, `conditional_entropy_bits`, `source_entropy_bits`
  - Selective prediction: `aurc`, `eaurc`, `auroc_msp`, `auroc_entropy`, `accuracy_at_coverage_{50,80,90,95}`, `coverage_at_risk_{0.01,0.05}`
- **`/per_class/<dataset_key>/{precision,recall,f1,support}`:** Shape `(15,)`.
- **`/per_mode/<dataset_key>/{ber,accuracy,auroc}`:** Shape `(4,)` (marginalized over the 4 LG basis modes).
- **`/confusion/<dataset_key>/{counts,row_norm}`:** Shape `(15, 15)`.
- **`/curves/{reliability,risk_coverage,error_hamming}/<dataset_key>/`:** Stored arrays for calibration and selective-prediction curves.
- **`/aggregate/{auac,mean_accuracy,worst_accuracy,degradation_per_decade,cn2_at_ser_0.01,cn2_at_ser_0.1}`:** Summaries across the $C_n^2$ test levels.
- **`/meta/{class_labels,cn2,dataset_names,mode_pl,n_samples}`:** Labels (4-bit strings), level grid and per-dataset sample counts.

### HDF5 Layout of `predictions.h5`
- **`/datasets/<dataset_key>/logits`:** `(N, 15)` float16 unnormalised logits.
- **`/datasets/<dataset_key>/targets`:** `(N,)` int32 ground-truth class indices (`0..14`).
- **`/datasets/<dataset_key>/pred`:** `(N,)` int32 argmax predicted class indices (`0..14`).
- **`/datasets/<dataset_key>/{log_cn2,shard_id,realization_id}`:** Per-sample provenance metadata.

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

# 1. Discover all results.h5 under a directory
runs = scan("runs/pairs")

# 2. Load a tidy table of all (run, dataset, metric) entries
table = load_results(list(runs["path"]))

# 3. Filter rows by equality (pass a single value or a list/tuple of values)
acc = select(table, metric="accuracy", model=["cnn", "resnet18_gn"])

# 4. Pivot into a 2D numpy array: (unique_cn2_levels, unique_run_ids)
cn2, run_ids, acc_matrix = pivot(acc, index="cn2", column="run_id", value="value")

# 5. Load confusion matrix or reliability curve for a single run & dataset
conf = load_confusion(runs["path"][0], "lg15/res50_bin10/test/cn2_8.0e-08")
# conf["counts"] -> (15, 15) int, conf["row_norm"] -> (15, 15) float

# 6. Paired McNemar correctness comparison on predictions.h5
from csc.eval.metrics.bootstrap import mcnemar_test
corr_a, corr_b = paired_correctness(pred_path_a, pred_path_b, dataset_key)
p_value = mcnemar_test(corr_a, corr_b)
```

---

## 4. Built-in Reporting & Plotting Workflows

### Generating Markdown Reports (`scripts/build_results_index.py` & `scripts/compare_pairs.py`)
```bash
# Build a committable markdown index + summary.json of all evaluated runs under runs/:
python scripts/build_results_index.py --runs runs --out results/index.md

# Run paired McNemar tests per turbulence level and binomial sign tests across architectures:
python scripts/compare_pairs.py --runs runs/pairs --out results/conditioning.md
```

### Adding Custom Plots (`notebooks/01_offline_analysis.ipynb` Pattern)
When writing a new plotting script or notebook cell:
1. Use `csc.eval.io.scan()` and `load_results()` to load all relevant `results.h5` files without importing JAX.
2. Exclude the aggregate `all_cn2` dataset row when plotting curves against $C_n^2$:
   ```python
   import numpy as np
   import matplotlib.pyplot as plt
   from csc.eval.io import scan, load_results, select, pivot

   runs = scan("runs/my_study", pattern="**/eval/best/results.h5")
   table = load_results(list(runs["path"]))
   rows = select(table, metric="accuracy")
   keep = np.array(["all_cn2" not in d for d in rows["dataset"]], dtype=bool)
   per_cn2 = {k: v[keep] for k, v in rows.items()}

   # Group across seeds by (model, conditioning, scope)
   for cond in sorted(set(per_cn2["conditioning"])):
       sub = select(per_cn2, model="shufflenet", conditioning=cond)
       cn2, seeds, mat = pivot(sub, index="cn2", column="seed", value="value")
       mean = np.nanmean(mat, axis=1)
       std = np.nanstd(mat, axis=1, ddof=1) if mat.shape[1] > 1 else np.zeros_like(mean)
       plt.semilogx(cn2, mean, marker="o", label=str(cond))
       plt.fill_between(cn2, mean - std, mean + std, alpha=0.2)
   plt.xlabel(r"$C_n^2\ (\mathrm{m}^{-2/3})$")
   plt.ylabel("Accuracy")
   plt.legend()
   plt.tight_layout()
   plt.savefig("figures/shufflenet_accuracy_vs_cn2.pdf")
   ```
3. To plot training curves (`train/loss`, `train/accuracy`, `val/accuracy` vs. `step`), read `<run_dir>/logs/train_metrics.jsonl` and `<run_dir>/logs/eval_metrics.jsonl` (one JSON object per line) or `<run_dir>/logs/curves.h5`.
