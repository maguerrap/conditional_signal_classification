# Implementation Plan: Paper Figures 1 & 2 Evaluation & Plotting

## Overview
This plan implements the evaluation and figure generation infrastructure to reproduce **Figure 1 and Figure 2** (CNN native and downsampled) and **Figure 3 and Figure 4** (ShuffleNet native and downsampled) from the paper draft (*"Notes on paraxial wave equation and turbulence through random media"*).

---

## Technical Specifications from the Paper Draft

### Figures to Reproduce

| Paper Figure | Architecture | Resolution | Subplots | Curves Compared |
|---|---|---|---|---|
| **Figure 1** | **CNN** | Native ($500\text{px}$) | (Left) Test Loss vs $C_n^2$<br>(Right) Test Accuracy vs $C_n^2$ | • Baseline CNN<br>• FiLM CNN ($1$ sample)<br>• FiLM CNN ($2$ samples) |
| **Figure 2** | **CNN** | Downsampled ($50\text{px}$) | (Left) Test Loss vs $C_n^2$<br>(Right) Test Accuracy vs $C_n^2$ | • Baseline CNN<br>• FiLM CNN ($1$ sample)<br>• FiLM CNN ($2$ samples) |
| **Figure 3** | **ShuffleNetV2** | Native ($500\text{px}$) | (Left) Test Loss vs $C_n^2$<br>(Right) Test Accuracy vs $C_n^2$ | • Baseline ShuffleNet<br>• FiLM ShuffleNet ($1$ sample)<br>• FiLM ShuffleNet ($2$ samples) |
| **Figure 4** | **ShuffleNetV2** | Downsampled ($50\text{px}$) | (Left) Test Loss vs $C_n^2$<br>(Right) Test Accuracy vs $C_n^2$ | • Baseline ShuffleNet<br>• FiLM ShuffleNet ($1$ sample)<br>• FiLM ShuffleNet ($2$ samples) |

* **X-Axis**: Turbulence strength $C_n^2\ (\text{m}^{-2/3})$ on a logarithmic scale across the 13 levels ($4.4\times 10^{-10}$ to $8.0\times 10^{-8}$).
* **Left Subplot (Test Loss)**: Negative Log-Likelihood (NLL / cross-entropy loss) on a logarithmic scale ($10^{-8}$ to $10^0$).
* **Right Subplot (Test Accuracy)**: Top-1 classification accuracy on a linear scale ($0.92$ to $1.00$).

---

## User Review Required

> [!IMPORTANT]
> **Evaluating Multi-Sample Conditioning ($K=1$ vs $K=2$)**:
> In the paper draft, the models are evaluated with 1 reference sample and 2 reference samples. Models trained with uniform $K$ sampling (`k_train="uniform"`, `k_max=4`) are mathematically capable of evaluating at any $K \in \{1, 2, 3, 4\}$.
> We propose adding a `--k` flag to `csc.launch.eval` (and supporting `k_sweep=(1, 2)` in evaluation) so that a single trained checkpoint can be evaluated with $K=1$ and $K=2$ without retraining separate networks.

---

## Proposed Changes

### Evaluation Engine

#### [MODIFY] [eval.py](file:///home/lzepedanunez_google_com/conditional_signal_classification/csc/launch/eval.py)
* Add `--k` argument (optional `int`) to allow overriding the evaluation reference sample count $K$ (e.g. `--k 1` or `--k 2`).
* When specified, replaces `config.model.conditioning.k_max = k` so the pipeline gives exactly $k$ reference images per test sample.
* Tag `results.h5` with `"eval_k": k` so downstream analysis can differentiate between $K=1$ and $K=2$ evaluations.

#### [MODIFY] [evaluator.py](file:///home/lzepedanunez_google_com/conditional_signal_classification/csc/eval/evaluator.py)
* When `config.eval.k_sweep` is populated (e.g. `k_sweep=(1, 2)`), evaluate the test datasets across each specified $K$, storing separate metric entries for each $K$ condition.

---

### Visualization & Figure Generation

#### [NEW] [plot_paper_figures.py](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/plot_paper_figures.py)
A publication-ready plotting script designed specifically to produce Figures 1, 2, 3, and 4:
* Ingests run results from a directory (e.g. `runs/exhaustive`, `runs/study`, or `runs/pairs`).
* Groups runs by architecture (`cnn`, `shufflenet`) and conditioning mode (`plain`, `film_k1`, `film_k2`).
* Generates a 2-panel figure:
  - Left panel: Test Loss vs $C_n^2$ (log-log / semilog-y).
  - Right panel: Test Accuracy vs $C_n^2$ (semilog-x).
* Formats axes, tick marks, legends, and styling matching the draft paper.
* Saves as vector PDF (and high-res PNG) in `figures/`.

---

## Verification Plan

### Automated Tests
* Run `pytest tests/test_launch_eval.py` to verify that `csc.launch.eval` handles the `--k` flag properly.
* Add unit tests in `tests/test_plot_paper_figures.py` validating that the plotting script parses `results.h5` and renders figures without error.

### Visual Verification
* Execute `scripts/plot_paper_figures.py` on finished CNN runs.
* Verify generated figure matches the visual presentation and scale of Figure 1 and Figure 2 in the paper draft.
