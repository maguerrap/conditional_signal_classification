# Conditional Signal Classification

Classification of optical signals — Laguerre-Gaussian modal superpositions — transmitted through
turbulent media, with neural networks that can **condition on a reference measurement of the
channel**.

Built on **JAX**, **Flax NNX**, **Optax**, **Orbax** and **Grain**.

> A config-driven JAX/Flax pipeline: one training entrypoint, one evaluation entrypoint,
> reproducible data generation and multi-GPU orchestration.

---

## Table of contents

- [The problem](#the-problem)
- [Physical model and signal encoding](#physical-model-and-signal-encoding)
- [Conditioning on the channel](#conditioning-on-the-channel)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [The conditioning study](#the-conditioning-study)
- [Repository layout](#repository-layout)
- [Design notes](#design-notes)
- [Development](#development)
- [Rebuild status](#rebuild-status)
- [License](#license)

---

## The problem

Free-space and underwater optical links that use orbital angular momentum and spatial-mode
division multiplexing degrade badly in turbulence. Random fluctuations of the refractive index
distort the spatial intensity and phase profile as the beam propagates, causing inter-modal
crosstalk that a receiver must undo to recover the transmitted symbol.

This repository studies deep-learning receivers across turbulence regimes from weak
($C_n^2 = 4.4\times10^{-10}\ \mathrm{m^{-2/3}}$) to very strong
($C_n^2 = 8\times10^{-8}\ \mathrm{m^{-2/3}}$), and asks a specific question: **does giving the
network a reference measurement of the current channel help, and if so, why?**

---

## Physical model and signal encoding

A symbol is a superposition of four Laguerre-Gaussian $\mathrm{LG}_{p,\ell}$ modes:

| Mode | $p$ | $\ell$ |
|---|---|---|
| 1 | 0 | 1 |
| 2 | 1 | 4 |
| 3 | 0 | −6 |
| 4 | 1 | 9 |

$$\psi_0(x, y) = \sum_{i=1}^{4} a_i \,\mathrm{LG}_{p_i, \ell_i}(x, y)$$

with binary coefficients $a_i \in \{0, 1\}$, so the alphabet is the non-empty subsets of the $M$
modes: $2^M - 1$ symbols, which is 15 for the four modes above. **A class is a bit pattern, not an
arbitrary label** — `csc/alphabet.py` is the single definition of that code, shared by generation,
the data pipeline, the losses, the metrics and the analysis notebook, and the alphabet size is
derived from `num_modes` everywhere rather than written down.

### Two tasks on one dataset

The data is generated once, as bit patterns over the $M$ modes. What is *optimised* is a flag,
because the same data admits two defensible learning problems that are optimal for **different**
reported metrics:

| `head.task` | Output | Minimises | Optimal for |
|---|---|---|---|
| `classification` (default) | softmax over $2^M-1$ symbols | 0/1 loss | **symbol error rate** |
| `multilabel` | $M$ sigmoids over mode bits | Hamming loss | **bit error rate** |

These are two problems, not two solutions to one. Reporting SER from a model fitted to Hamming
loss, or BER from one fitted to 0/1 loss, measures an estimator against a criterion it was not
trained for — a real result, and one `configs/sweeps/task_comparison.py` measures rather than
assumes. The prediction worth testing: turbulence causes crosstalk *between* modes, so bit errors
are correlated exactly where the problem is hard; a factorised posterior cannot represent that, so
the classification arm's SER advantage should *grow* with $C_n^2$.

Both emit symbol logits — the multilabel head decodes its own bits, scoring only the valid code
words so the all-zero transmission is excluded by construction — so losses, metrics, checkpoint
selection and the results writer never branch on the task.

Bit-level *reporting* needs neither flag: per-mode BER, detection AUROC, and the log-likelihood
ratios an outer error-correcting code consumes are marginalised from the symbol posterior for every
run (`mode_marginal_llr`), carrying the mode correlations an independent model discards.

### Alphabet

`csc/alphabet.py` is the single place a class's meaning is decided. It supplies the coefficient
vector the transmitter sends, so the choice changes the *data*, not just the labels:

| Construction | Symbols | Coefficients | BER defined? |
|---|---|---|---|
| `subsets` (default, what the note describes) | $2^M-1$ non-empty subsets | 0/1 bit patterns | yes |
| `dictionary` | one per entry | any complex vector | only if 0/1 |

```bash
csc-generate --alphabet subsets      ... # 15 superpositions, labels are bit patterns
csc-generate --alphabet single_mode  ... # 4 characters, one mode each — classical OAM demux
```

`single_mode` is the natural *easy control* for the superposition study: the same beams, channel and
network, but one mode on at a time. The gap between it and the subset code is the cost of having to
separate overlapping modes rather than recognise one.

`is_binary` is what gates bit-level reporting — a constellation carrying phase has no bit
interpretation, and BER for it would be inventing a code the transmitter is not using. Each shard
records its alphabet kind, class labels and coefficients, so a dictionary dataset can never be
mistaken for a subset one with a coincidentally equal class count.

Label strings read in **mode order**, matching Appendix B.2 of the note: `U(0,1)` is `1000`.

Propagation is simulated with
[`paraxial_wave_solver`](https://github.com/Forgotten/paraxial_wave_solver), a JAX solver for

$$2 i k_0 n_0 \frac{\partial \psi}{\partial z} + \nabla_\perp^2 \psi + k_0^2\left(n^2(x,y,z) - n_0^2\right)\psi = 0$$

using a split-step Fourier method, Von Kármán / Kolmogorov spectral turbulence with configurable
$C_n^2$, inner scale $\ell_0$ and outer scale $L_0$, and PML boundaries.

**Every $(\text{realization}, \text{class})$ pair gets its own turbulence realization.** The seed is
derived as $H(\text{split}, C_n^2, \text{realization}, \text{class bits})$ and written into the
dataset. Sharing one medium across every class of a realization — as the original generator did —
makes those samples strongly correlated and quietly reduces the channel diversity of a shard by the
number of classes.

---

## Conditioning on the channel

A **conditional** model additionally receives $K$ reference beams propagated through the *same*
medium as the symbol, and adapts its features to that measurement. This is the optical analogue of
a channel-estimation preamble.

The pipeline treats the conditioning *mechanism* as a free axis, composable with any backbone:

| | |
|---|---|
| **Backbones** | `cnn`, `shufflenet`, `resnet18_gn`, `convnext`, `vit`, `funnel_vit`, `swin`, `mixer`, `modal_projection` |
| **Mechanisms** | `none`, `film`, `adaln`, `adaln_zero`, `xattn`, `token_concat`, `token_concat_resampled`, `channel_concat`, `hypernet_lora`, `oracle_cn2`, `bn_adapt` |
| **Reference encoders** | `cnn_mean`, `cnn_deepsets`, `shared_backbone`, `perceiver_resampler` |
| **Scopes** | `same_realization`, `same_cn2`, `global`, `shuffled` |

Two of these exist to make the results interpretable rather than to win:

- **`oracle_cn2`** conditions on the *true* $\log C_n^2$. It is not deployable — it is the ceiling
  that answers whether learned conditioning does anything beyond estimating turbulence strength.
- **`bn_adapt`** normalises the input using the reference set's own statistics, with zero learnable
  parameters. If it matches FiLM, the learned conditioning is not earning its parameters.

`K` is sampled uniformly during training and padded with a mask, so **one model covers every `K`**
and evaluation produces an accuracy-vs-`K` curve directly.

---

## Installation

```bash
git clone https://github.com/maguerrap/conditional_signal_classification.git
cd conditional_signal_classification
pip install -e ".[dev,analysis]"
```

For GPU training, install JAX with CUDA support:

```bash
pip install -e ".[cuda,dev,analysis]"
```

Data *generation* additionally needs the solver:

```bash
pip install -e ../paraxial_wave_solver
```

Offline analysis needs neither JAX nor a GPU — `csc.eval.io` and the notebooks read HDF5 results
with `h5py` and `numpy` alone, so they run on a laptop.

---

## Quickstart

Generating data needs the [paraxial solver](https://github.com/Forgotten/paraxial_wave_solver);
training and evaluation do not.

```bash
# 1. Generate a dataset: one HDF5 shard per (split, Cn2), with pilot beams and recorded seeds.
#    The shell driver reads the seed layout from `--print-plan`, so the splits cannot overlap.
scripts/generate_dataset.sh small 20 6 6                # -> data/v2/small, minutes on a CPU
GPUS=0-15 scripts/generate_dataset.sh study 200 50 50   # the real thing, across a whole node

# 2. Train and evaluate in one go. Rebuilds the manifest, trains, scores the best checkpoint.
scripts/train_model.sh configs/experiments/small_cnn.py data/v2/small

# ...or drive the steps directly:
csc-generate --out data/v2/small/train/cn2-4.4e-09.h5 --preset small \
    --split train --cn2 4.4e-9 --realizations 20 --seed-start 600
csc-train --config configs/experiments/film_cnn.py --manifest data/v2/small/manifest.json
csc-eval --run runs/film_cnn/<run-id> --manifest data/v2/small/manifest.json --checkpoint best

# 3. Pack the dataset once, so concurrent jobs share one copy through the page cache.
python scripts/pack_memmap.py --manifest data/v2/study/manifest.json \
    --dataset lg15/res100_bin5/train/all_cn2 --out data/packs/study_train

# 4. Run many experiments concurrently across every GPU on the node.
csc-sweep --sweep configs/sweeps/conditioning_ablation.py --gpus 0-15 --jobs-per-gpu 2 --resume

# ...or hand the same sweep to a cluster.
csc-sweep --sweep configs/sweeps/conditioning_ablation.py --backend slurm \
    --partition a100 --setup "module load cuda/12.2" --resume
```

### Running a sweep

The pool is a fixed list of **slots**, sized once: `(devices // devices_per_job) * jobs_per_gpu`.
Sixteen cards with two jobs each is thirty-two slots, and there is no code path that hands out a
thirty-third — the alternative, deciding at launch time from free memory, is how a sweep ends up
with three jobs on one card at 3 a.m. Multi-device jobs get *contiguous* blocks, because NVLink
islands and NUMA domains follow the device order.

Each job gets its own `CUDA_VISIBLE_DEVICES` and a share of `XLA_PYTHON_CLIENT_MEM_FRACTION`
(JAX preallocates ~75% of a card by default, so two co-tenants would otherwise fail on the second
one's first allocation). Device selection belongs to the launcher: nothing inside `csc` reads or
writes `CUDA_VISIBLE_DEVICES`, so two sweeps can share a host without editing either.

Progress lives in `<workdir>/sweep.db`, so `--resume` is the normal way to invoke a sweep rather
than a recovery path. Jobs are keyed by `<name>-<config hash>`: reordering the sweep file changes
nothing, and editing one cell re-runs that cell alone. Failed cells are **not** retried by default —
a bad config is a more common cause than a flaky node, and retrying by default turns one typo into
an infinite loop — so use `--retry-failed` when you mean it.

Check the cost before committing a node to it:

```bash
csc-generate --estimate --preset study --train 200 --val 50 --test 50
```

| Preset | Grid | Samples | Field solves | On disk | Memmap pack |
|---|---|---|---|---|---|
| `study` | 500² × 100 | 58,500 | 58,500 | **117 GB** | 29 GB |
| `medium` | 250² × 100 | 58,500 | 58,500 | 29 GB | 7 GB |

**No pilot beams are stored by default**, and that is the single biggest reason those numbers are
what they are. A pilot is a *full propagated field*, the same size as the symbol, and because every
`(realization, class)` pair has its own medium they cannot be shared across a realization's classes.
Four of them would be four fifths of the dataset and five times the solves: 585 GB and 292,500
solves instead of 117 GB and 58,500.

They are not needed. The conditioning this study uses draws its references from **other samples at
the same Cn²** (`scope="same_cn2"`) — which is what the companion note describes and what the legacy
loader did — and those are already in the shard. Pilots buy only `scope="same_realization"`, which
conditions on the symbol's *own* channel: a stronger claim, and the one place the 5× is justified.
Generate with `--pilots 4` when you want to run that arm.

**Shards are written uncompressed**, and that is a speed decision rather than a space one. Speckle
is high-entropy: gzip measures 1.08× on it while writing at 46 MB/s, against 6 GB/s with no
filter. Paying 135× the write time to save 7% would be a poor trade anywhere; on the generator's
critical path, where sixteen shard writers are each holding a GPU, it is the difference between a
node that is busy solving and one that is busy deflating. `--compress gzip` restores it.

Rows stream to disk as they are produced, into a `.h5.partial` file renamed into place when the
shard is complete — so the write overlaps the propagation, peak memory is one row rather than a
whole 3 GB shard, and a `*.h5` file still means a finished shard.

What training actually reads is the memmap pack — one real float16 image per sample, no phase.

Set `GPUS` to generate in parallel. Shards are independent — separate solves writing separate
files — so the only shared state is the seed layout, and that is fixed up front by `plan_shards`
rather than negotiated between workers. The scheduler is the one that runs training sweeps, so the
concurrency bound and per-job device assignment behave identically, and a shard that already exists
is simply skipped: re-running *is* the resume.

Generated data lives under `data/` and is gitignored. Nothing is lost by not tracking it: every
shard records the seed of every sample, so `scripts/generate_dataset.sh` reproduces it byte for
byte.

### Generation presets

| Preset | Grid | `dx` | Path | Scintillates? | Cost |
|---|---|---|---|---|---|
| `study` | 500² × 100 | 1e-4 | 2.50 m | yes | the real dataset |
| `medium` | 250² × 100 | 1e-4 | 2.50 m | yes | minutes/shard on CPU |
| `small` | 256² × 40 | 1e-4 | 1.00 m | yes | seconds/shard on CPU |
| `smoke` | 64² × 8 | 8e-4 | 0.20 m | **no** | whole dataset in <1 min |

**`dx` is not free to coarsen.** Shrinking the grid while widening `dx` to keep the aperture also
coarsens the *medium*: at `dx = 8e-4` the 3 mm beam spans four points and the 1 mm inner scale spans
one, so the beam sees an essentially uniform refractive index — which is piston phase, and piston
phase does not change intensity. The scintillation index then comes out flat across four decades of
Cn², every turbulence level produces the same picture, and a model trained on it reports identical
accuracy at every level while looking perfectly healthy. `smoke` is deliberately in that regime and
is for checking plumbing only; the others keep the study's `dx` and shrink the aperture instead.
`test_the_small_preset_is_actually_in_a_scintillation_regime` guards the distinction.

**And the aperture has to hold the modes, not just the waist.** An `LG_{p,l}` ring sits at roughly
`w0·√(|l|/2 + p)`, so the highest mode in the set — `(1, 9)` — peaks 2.4 waists out. `small` was
first written at 128², chosen so the 3 mm waist was comfortably resolved; measured directly, that
grid keeps **49%** of the LG(1,9) power. The highest bit of every symbol was half-cut, and nothing
complained — a CNN trained on it and produced an entirely plausible accuracy curve.
`GenerateConfig` now refuses such a grid, and `test_the_aperture_must_hold_the_outermost_mode`
pins it.

Any config value can be overridden from the command line, type-checked against the dataclass field:

```bash
csc-train --config configs/experiments/vit_adaln.py \
    --cfg.optim.lr=3e-4 --cfg.train.batch_size=512 --cfg.model.conditioning.k_max=4
```

### What a run directory contains

```text
runs/film_cnn/20260904-141203-a1b2c3d4/
├── config.py                # the config file, copied verbatim
├── config.json              # the fully resolved config
├── metadata.json            # git sha, dirty patch, host, GPUs, library versions, argv
├── logs/
│   ├── train_metrics.jsonl
│   ├── curves.h5            # training curves, SWMR — readable while the run is in progress
│   └── stdout.log
├── checkpoints/{best,final,<step>}/
├── eval/<eval-name>/{results.h5, predictions.h5}
└── STATUS · DONE · summary.json
```

`predictions.h5` holds the logits, so a new metric or figure never requires re-running the model.

---

## The conditioning study

The claim under test is narrow: **giving a receiver a handful of other measurements taken through
the same turbulence strength makes it decode better.** The design is paired — eight architectures,
each trained twice, identical but for their conditioning — so the result is the sign of eight
differences rather than a ranking of eight numbers.

### Generate the dataset

```bash
GPUS=0-15 scripts/generate_dataset.sh study 200 50 50 data/v2/study
```

39 shards, one per `(split, Cn²)`, over the thirteen-level grid in `csc/cn2.py`. **117 GB and
58,500 field solves.** No detector binning and no pilot beams: shards are written at the solver's
own resolution with the phase intact, and a lower-resolution experiment coarsens on load rather
than getting its own dataset. `csc-generate --estimate --preset study --train 200 --val 50 --test
50` prints the cost before you commit a node to it.

Then pack the memmap once, so concurrent jobs share one resident copy:

```bash
python scripts/pack_memmap.py --manifest data/v2/study/manifest.json
```

### Run the pairs

```bash
scripts/study_conditioning/00_preflight.sh          # builds every cell, trains nothing
DATA_CONFIG=study500 DATA_DIR=data/v2/study GPUS=0-15 \
    scripts/study_conditioning/01_native.sh         # 16 runs: 8 pairs at 500px
```

`02_coarse_half.sh`, `03_coarse_quarter.sh` and `04_coarse_eighth.sh` are the same eight pairs at
250, 125 and 50 px. **Nothing is regenerated** — `csc.data.transforms.resize_area` box-averages each
frame, and each reference frame with the identical reduction, as it is loaded. Binning at generation
computes the same intensities to float32 rounding while destroying the phase, so the coarsening
lives where it can be changed.

`05_control_global.sh` is the control: the same conditioned models with references drawn from *any*
turbulence level. It separates "conditioning helps" from "extra images help".

Every script is resumable — the sweep state keys on each cell's resolved config hash, so re-running
skips what finished.

### Read the result

```bash
scripts/study_conditioning/06_report.sh
```

Writes `results/conditioning.md`: per pair and per turbulence level, the accuracy difference with
McNemar's test on the stored per-sample predictions, and a sign test across the eight architectures.
McNemar is the right test because both arms saw the same evaluation samples in the same order; the
sign test is the right summary because eight architectures are eight near-independent experiments.

To look at the data itself — the alphabet, the modes, symbols across turbulence levels, what
coarsening does to them — open `notebooks/02_dataset_explorer.ipynb`:

```bash
CSC_DATA=data/v2/study jupyter lab notebooks/02_dataset_explorer.ipynb
```

---

## Repository layout

```text
csc/
├── configs/     nested frozen dataclasses + the python config loader
├── models/      protocol · backbones/ · heads · conditioning/ · layers/
├── data/        format · manifest · sources · transforms · pipeline · mixture · registry
├── train/       trainer · steps · losses · optim · checkpoint · logging · workdir
├── eval/        predict · metrics/ · writer · io
├── generate/    lg · medium · simulate · coarsen · writer · registry
├── launch/      train.py · eval.py · generate.py · sweep.py
├── parallel/    scheduler · backends · mesh
└── utils/       git · env · timing · hdf5

configs/         experiments/ · data/ · sweeps/   (config instances, python)
notebooks/       offline analysis — no JAX import
scripts/         generation and training shell drivers, memmap packing
tests/           CPU-only, no real data required
legacy/          the superseded implementation, kept as a document (see legacy/README.md)
```

### Further reading

| Document | What it covers |
|---|---|
| [docs/data_format.md](docs/data_format.md) | The v2 shard layout, seed allocation, and the linearity invariant that checks it |
| [docs/results_format.md](docs/results_format.md) | `results.h5`, `predictions.h5`, and every metric the evaluator writes |
| [docs/adding_a_model.md](docs/adding_a_model.md) | Adding a backbone or a conditioning mechanism, and the five rules the tests enforce |
| [legacy/README.md](legacy/README.md) | What the superseded code is still for, and which bug each file documents |

Importing `csc` has **no side effects**: it does not import JAX, does not touch
`CUDA_VISIBLE_DEVICES`, and does not enumerate devices. Only `csc.launch` and `csc.parallel`
configure the process — which is what makes it possible for one sweep to fan out 32 jobs across 16
GPUs, each with a different device view.

---

## Design notes

**Metrics beyond accuracy.** Evaluation reports balanced accuracy, per-class precision/recall/F1,
MCC, Cohen's κ and confusion matrices; calibration (ECE, Brier, NLL, reliability, temperature
scaling); selective prediction (risk–coverage, AURC, accuracy at 90 % coverage); and
communications metrics — symbol and bit error rate, per-mode BER, error Hamming distribution, and
**mutual information $I(Y;\hat{Y})$ in bits**, the classifier's effective channel capacity against
a ceiling of $\log_2 15 = 3.907$ bits. Turbulence-resolved summaries include the area under the
accuracy-vs-$\log C_n^2$ curve and the $C_n^2$ at which SER crosses $10^{-2}$. Every scalar carries
a stratified bootstrap CI, and model pairs are compared with McNemar's test on paired predictions.

**One forward pass per batch.** Training metrics come from the gradient pass via `has_aux`, so
train accuracy costs zero extra FLOPs. Evaluation materialises logits once and computes every
metric from that array.

**Physically-honest augmentation.** Receiver-frame transforms (roll, translation, flip) and
detector effects (shot noise, read noise, gain, quantisation) are label-preserving and enabled by
default. Transmitter coefficient jitter is applied at *generation* time, because independent media
per sample mean a symbol cannot be re-synthesised after the fact. Mixup and CutMix are unphysical
here — fields superpose, intensities do not — so enabling them sets a flag in the run metadata that
marks the results as not comparable with physically clean runs.

**Resolution is three quantities.** `sim_resolution` (the solver grid), `sensor_pool` (detector
binning, which destroys information and is part of the dataset's identity) and `array_resolution`
(what the network receives) are tracked separately. Each model validates itself against the
resolution it will actually get, so a configuration that degenerates fails at config load rather
than after hours of training.

---

## Development

```bash
conda env create -f environment.yml && conda activate csc
pre-commit install

pytest                                        # CPU-only, no data needed
pytest -m "not slow and not gpu and not data" # what CI runs
ruff check csc tests && ruff format csc tests
```

Test markers: `slow` (needs the real solver), `gpu` (needs CUDA), `data` (needs real shards).

**On the Arrow segfault.** `grain` links `array_record` and the analysis stack links `pyarrow`. On
some builds — Anaconda's *base* environment in particular — the two Arrow copies conflict and the
interpreter segfaults the moment both are loaded, in either import order, with no traceback. The
environment above is not one of those, so `pytest` collects everything in one run. If you do hit it,
run the halves separately: `pytest --ignore=tests/analysis` then `pytest tests/analysis`.

**Nothing in the project uses pandas**, and it is not a dependency. `csc.eval.io` returns tidy
tables as plain arrays keyed by column name, and ships `select()` and `pivot()` — filter by
equality, then lay one metric out as runs against turbulence level. That is the whole query
language the analysis needs, and it keeps the reader importable anywhere numpy is.

Adding a backbone or a conditioning mechanism is a new file plus a `@MODELS.register(...)`
decorator; the parameterised shape, determinism and conditioning tests pick it up automatically.

---

## Rebuild status

The pipeline was built in small, individually tested steps. All fifteen groups are complete; what
remains is running the study itself, which needs the GPU host.

| Group | Steps | Status |
|---|---|---|
| A — Foundation: packaging, registry, provenance, HDF5 helpers, fixtures, CI | 1–6 | ✅ done |
| B — Config system: dataclasses, validation, serialization, python config loader | 7–13 | ✅ done |
| C — Model protocol, layers, heads, CNN and ShuffleNet ports | 14–23 | ✅ done |
| J — Transformer backbones: patch embedding, ViT, funnel transformer | 74–77 | ✅ done |
| K — Conditioning: FiLM, AdaLN-Zero, cross-attention, token-concat, oracle, BN-adapt | 81–87 | ✅ done |
| D — Grain data pipeline: manifest, sources, transforms, mixing, augmentation | 24–36 | ✅ done |
| E — Training loop, checkpointing, `csc-train` | 37–47 | ✅ done |
| F — Evaluation and `results.h5` | 48–57 | ✅ done |
| G — Offline analysis notebook | 58 | ✅ done |
| I — Data generation v2, `csc-generate` | 66–73 | ✅ done |
| H — Multi-GPU sweep scheduler, memmap packing, SLURM | 60–65 | ✅ done |

| J — Remaining backbones: ResNet-18-GN, ConvNeXt, Swin, Mixer, modal projection | 78–80 | ✅ done |
| K — Remaining conditioning: Perceiver resampler, hypernet-LoRA, shared-pool encoding | 88–90 | ✅ done |
| L — Study and cleanup | 91–95 | ✅ done |

The suite runs on CPU in about four minutes — no GPU, no real data — and covers the whole path:
generation, the grain pipeline, every registered backbone and conditioning mechanism, the trainer
with exact resume, the evaluator, the sweep scheduler and both analysis notebooks.

---

## License

MIT — see [LICENSE](LICENSE).
