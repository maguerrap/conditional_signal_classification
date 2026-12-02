# Results format

`csc-eval` writes two files per evaluation, under `<run>/eval/<name>/`:

```text
results.h5       every metric, plus the curves and matrices behind them
predictions.h5   per-sample logits and targets
```

## `results.h5`

A group hierarchy for browsing, and a **flat table** for analysis. Both hold the same numbers.

```text
/table                        one row per (dataset, metric): the analysis interface
/meta/                        class labels, mode (p, ℓ) pairs, dataset names, Cn², sample counts
/scalars/<dataset>/<metric>   the same values, with ci_low / ci_high / n_bootstrap as attributes
/per_class/<dataset>/         precision, recall, f1, support -- one entry per symbol
/per_mode/<dataset>/          ber, accuracy, auroc -- one entry per transmitted mode
/confusion/<dataset>/         counts and row_norm
/curves/reliability/<dataset>/
/curves/risk_coverage/<dataset>/
/curves/error_hamming/<dataset>/
/aggregate/                   numbers that summarise the whole Cn² sweep
```

The flat `/table` exists because comparing thirty runs should be a mask over an array, not thirty
traversals of a group hierarchy. Run-identifying attributes — `run_id`, `model`, `conditioning`,
`scope`, `k_max`, `seed`, `n_params`, `checkpoint_step`, `git_sha` — live on the file root, so
`scan()` can describe a directory of runs without opening any datasets.

## Reading it

`csc.eval.io` imports **only** `h5py` and `numpy`. No JAX, no flax, no grain, no pandas — so the
analysis runs on a laptop against a synced `runs/` directory, and
`test_the_offline_reader_never_imports_jax` asserts that in a fresh interpreter.

```python
from csc.eval.io import load_results, pivot, scan, select

runs = scan("runs")  # one row per results.h5
table = load_results(list(runs["path"]))  # tidy: dataset, cn2, metric, value, ci_low, ci_high
acc = select(table, metric="accuracy")  # filter by equality
cn2, run_ids, matrix = pivot(acc)  # turbulence down, runs across
```

Tables are `dict[str, np.ndarray]` — equal-length columns keyed by name. `pd.DataFrame` accepts one
directly if you want a frame, but nothing in the project needs one. `pivot` groups floating-point
index columns with a relative tolerance: Cn² reaches the table through several code paths, and
grouping on exact bits splits one physical level into two half-empty rows.

## `predictions.h5`

```text
/datasets/<dataset>/logits          (N, C) float16
/datasets/<dataset>/targets         (N,)   int
/datasets/<dataset>/pred            (N,)   int
/datasets/<dataset>/log_cn2, shard_id, realization_id
```

Float16 is deliberate: enough to recompute a softmax, half the disk. Keeping the logits means a new
metric, a new figure, or a significance test between two runs never requires re-running the model.

`paired_correctness(a, b, dataset)` returns per-sample correctness for two runs, ready for McNemar —
and **refuses** to compare runs scored on different samples. A paired test on unpaired data returns
a confident, meaningless p-value.

## What is measured, and why

| Family | Metrics |
|---|---|
| Classification | accuracy, balanced accuracy, macro/micro/weighted F1, per-class P/R/F1, Cohen's κ, MCC, top-k |
| Communications | SER, BER, per-mode BER and detection AUROC, error Hamming distribution, Cn² at an SER threshold |
| Information | mutual information in bits (ceiling `log₂ C ≈ 3.907`), conditional entropy, normalised MI |
| Calibration | ECE, adaptive ECE, MCE, Brier, NLL, reliability curve, fitted temperature |
| Selective prediction | risk–coverage curve, AURC, eAURC, AUROC on MSP and entropy, accuracy at fixed coverage |

Headline metrics carry **stratified bootstrap** intervals; the full bootstrap of every scalar would
be dominated by the ones nobody reads.

Per-mode quantities are *marginalised from the symbol posterior* rather than predicted separately,
so every run reports them whatever its head. `mode_marginal_llr` gives the log-likelihood ratios an
outer error-correcting code would consume, carrying the correlations between modes that an
independent per-bit model structurally cannot represent.
