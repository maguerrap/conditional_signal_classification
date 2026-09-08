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
- [Packing](#packing)
- [The conditioning study](#the-conditioning-study)
- [Repository layout](#repository-layout)
- [Design notes](#design-notes)
- [Development](#development)
- [What is here](#what-is-here)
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

A **conditional** model additionally receives $K$ reference measurements of the channel and adapts
its features to them. This is the optical analogue of a channel-estimation preamble.

**Where the references come from is the experiment.** The `scope` decides it, and the two options
are not the same claim:

| Scope | What a reference is | Cost |
|---|---|---|
| `same_cn2` | another realization at the symbol's own turbulence **strength** | free — already in the shard |
| `same_realization` | a pilot beam through the symbol's **own medium** | needs `--pilots`, 5× the dataset and 5× the solves |
| `global` | any shard at all — the control that should destroy the benefit | free |

`same_cn2` is the default and what the study runs: a model conditioned this way can learn to
estimate turbulence strength, which is a weaker claim than inverting a particular channel and the
one this data supports. `same_realization` is the stronger claim and the expensive one; generate
with `--pilots 4` to run that arm. (`shuffled` exists in the enum as an evaluation-time null test
and is rejected as a training scope.)

The conditioning *mechanism* is a free axis, composable with any backbone that declares it:

| | |
|---|---|
| **Backbones** | `cnn`, `shufflenet`, `resnet18_gn`, `convnext`, `vit`, `funnel_vit`, `swin`, `mixer`, `modal_projection` |
| **Mechanisms** | `none`, `film`, `adaln`, `adaln_zero`, `xattn`, `token_concat`, `token_concat_resampled`, `channel_concat`, `hypernet_lora`, `oracle_cn2`, `bn_adapt` |
| **Reference encoders** | `cnn_mean`, `cnn_deepsets`, `set_transformer`, `shared_backbone`, `perceiver_resampler` |

Two mechanisms exist to make the results interpretable rather than to win:

- **`oracle_cn2`** conditions on the *true* $\log C_n^2$. It is not deployable — it is the ceiling
  that answers whether learned conditioning does anything beyond estimating turbulence strength.
- **`bn_adapt`** normalises the input using the reference set's own statistics, with zero learnable
  parameters. If it matches FiLM, the learned conditioning is not earning its parameters.

`K` is sampled uniformly during training and padded with a mask, so **one model covers every `K`**
and evaluation produces an accuracy-vs-`K` curve directly.

---

## Installation

```bash
git clone https://github.com/Forgotten/conditional_signal_classification.git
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

**A small dataset, trained and scored, in two commands.** Every experiment config names the
dataset it needs, so the two have to match: `small_cnn` reads `small256/*`, `smoke_cnn` reads
`smoke64/*`, and the `study_*` and shipped baseline configs read `lg15/res500_bin1/*`.

```bash
# 1. Generate: one HDF5 shard per (split, Cn2), each recording the seed of every sample.
#    The driver reads the seed layout from `--print-plan`, so the splits cannot overlap.
scripts/generate_dataset.sh small 20 6 6                # -> data/v2/small, minutes on a CPU

# 2. Train and evaluate in one go: rebuilds the manifest, trains, scores the best checkpoint.
scripts/train_model.sh configs/experiments/small_cnn.py data/v2/small
```

**The study dataset, end to end, in one.** Generate, verify, pack, train, evaluate — each stage
checking what the last produced, every stage skippable and resumable:

```bash
GPUS=0-15 scripts/run_study.sh                            # configs/experiments/study_cnn.py
STAGES=pack,train,eval RESOLUTION=50 scripts/run_study.sh # reuse the shards, repack smaller
```

Or drive the stages yourself:

```bash
# Generate. 39 shards, 58,500 solves, 117 GB. Check the cost first with `csc-generate --estimate`.
GPUS=0-15 scripts/generate_dataset.sh study 200 50 50 data/v2/study

# Pack the observable at the resolution the model receives -- this is what keeps the loader from
# being the bottleneck at 500px. See § Packing.
python scripts/pack_memmap.py --manifest data/v2/study/manifest.json \
    --dataset lg15/res500_bin1/train/all_cn2 --resolution 100 \
    --out data/packs/study_100/train

# Train, then score the best checkpoint.
csc-train --config configs/experiments/study_cnn.py --manifest data/v2/study/manifest.json \
    --cfg.data.array_resolution=100 \
    --cfg.data.memmap_dir=data/packs/study_100/train \
    --cfg.data.val_memmap_dir=data/packs/study_100/val
csc-eval --run runs/study/<run-id> --manifest data/v2/study/manifest.json --checkpoint best

# Run many experiments concurrently across every GPU on the node...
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

| Preset | Grid | Samples | Field solves | Shards on disk | Pack at 100px |
|---|---|---|---|---|---|
| `study` | 500² × 100 | 58,500 | 58,500 | **117 GB** | 1.2 GB |
| `medium` | 250² × 100 | 58,500 | 58,500 | 29 GB | 1.2 GB |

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

What training actually reads is the pack — one real float16 image per sample, at the resolution
the network receives. See [§ Packing](#packing).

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
runs/study/20260904-141203-a1b2c3d4/
├── config.py                # the config file, copied verbatim, with anything it imports
├── config.json              # the fully resolved config
├── config_hash.txt          # what a sweep resumes on
├── overrides.json           # the --cfg. flags this run was given
├── metadata.json            # git sha, host, GPUs, library versions, argv
├── git.patch                # the uncommitted diff, when the tree was dirty
├── requirements.lock.txt    # every installed version, frozen
├── artifacts/
│   ├── model_summary.txt    # architecture, parameter count, and the input source it read
│   └── norm_stats.json      # the normalisation actually applied
├── logs/
│   ├── train_metrics.jsonl · eval_metrics.jsonl
│   └── curves.h5            # SWMR — readable while the run is in progress
├── checkpoints/{best,final,steps/}
├── eval/<eval-name>/{results.h5, predictions.h5}
└── STATUS · DONE · summary.json
```

`predictions.h5` holds the logits, so a new metric, a new figure or a McNemar test against another
run never requires re-running the model. `git.patch` and `requirements.lock.txt` mean a result
produced from uncommitted work is still reproducible, and `artifacts/model_summary.txt` records
whether the run read shards or a pack — which is otherwise unrecoverable afterwards.

---

## Packing

**Read this before training on a 500² dataset.** A shard holds the complex field at the solver's
own resolution, so feeding a 100px network from it means reading a 2 MB frame, squaring it, and
area-averaging 25 pixels into one — *per sample, per epoch, in every concurrent job*. Packing does
that reduction once and stores the result.

Measured on real pipeline builds, single worker, same 64px output:

| what the loader reads | samples/s |
|---|---|
| 256² shards → intensity → area-average to 64 | 104 |
| 64² packed float16 memmap | **5,439** |

52× — and the two agree to **4.3e-04** relative, which is float16 storage precision. At the 500→100
ratio the study uses, the per-sample cost is 0.809 ms against 0.001 ms. A GPU consuming a few
thousand samples per second will sit idle on the first path and busy on the second.

### Packing one resolution

```bash
for split in train val; do
    python scripts/pack_memmap.py \
        --manifest data/v2/study/manifest.json \
        --dataset "lg15/res500_bin1/${split}/all_cn2" \
        --resolution 100 --out "data/packs/study_100/${split}"
done
```

Train and validation get separate packs, because a pack is a cache of **one shard list** and they
are different lists. Reading the wrong one is refused, not silently mislabelled.

Both the packing and `--verify` report the geometry, and it is recorded in the pack's
`header.json`, so what a pack holds is never something to infer from its directory name:

```text
256px shards -> 64px pack (area average, 4:1), intensity, float16
...
data/packs/study_100/train
  39,000 samples at 100x100, float16, intensity, from 13 shards
  0.78 GB  (20.0 KB/sample)
```

The run directory records it too — `artifacts/model_summary.txt` carries an `input source` line
naming the source, its geometry and its observable, so a slow run and a fast one are
distinguishable afterwards.

### Packing several resolutions

`--resolution` must **divide** the shards' 500px, because the reduction is an area average; a
non-divisor is refused with the divisors named. That gives five useful sizes:

| `--resolution` | bytes/sample | train pack | val pack | pack time |
|---|---|---|---|---|
| 500 | 500 KB | 19.5 GB | 4.9 GB | ~4 min |
| 250 | 125 KB | 4.9 GB | 1.2 GB | ~4 min |
| 125 | 31 KB | 1.2 GB | 305 MB | ~4 min |
| **100** | 20 KB | **780 MB** | 195 MB | ~4 min |
| 50 | 5 KB | 195 MB | 49 MB | ~4 min |

The pack *time* barely moves because it is dominated by reading the 78 GB of shards; only the
output shrinks. So pack every resolution you intend to compare:

```bash
for res in 500 250 125 50; do
    for split in train val; do
        python scripts/pack_memmap.py \
            --manifest data/v2/study/manifest.json \
            --dataset "lg15/res500_bin1/${split}/all_cn2" \
            --resolution "${res}" \
            --out "data/packs/pairs/${res}/${split}"
    done
done
```

All four together are ~32 GB, against 117 GB of shards. Not every model needs every size — the
patch-based backbones need a resolution their patch size divides — but packing is cheap enough
that deciding later costs nothing.

**Packing runs one process per shard, up to one per core.** Each shard occupies a disjoint,
contiguous row range, so workers write the same file without coordinating, and each hashes the
shard it just read while those bytes are still in the page cache. Measured on six shards with six
workers: **11.7 s → 2.7 s**. `--workers N` caps it; `--workers 1` packs in-process. The result is
byte-identical either way, which `test_packing_in_parallel_gives_the_same_bytes` pins.

### Training from a pack

Two fields point at it, and `array_resolution` must **agree with the pack**: a pack is not resized
on load, so a disagreement would build the model for one size and feed it another. That is refused
at pipeline construction, naming both numbers.

```bash
csc-train --config configs/experiments/study_cnn.py \
    --manifest data/v2/study/manifest.json \
    --cfg.data.array_resolution=50 \
    --cfg.data.memmap_dir=data/packs/pairs/50/train \
    --cfg.data.val_memmap_dir=data/packs/pairs/50/val
```

For a resolution sweep, the same three flags vary together:

```bash
for res in 500 250 125 50; do
    csc-train --config configs/experiments/study_cnn.py \
        --manifest data/v2/study/manifest.json --workdir "runs/res${res}" \
        "--cfg.data.array_resolution=${res}" \
        "--cfg.data.memmap_dir=data/packs/pairs/${res}/train" \
        "--cfg.data.val_memmap_dir=data/packs/pairs/${res}/val"
done
```

To bake it into a config instead of passing flags, set the two fields on the data config:

```python
import dataclasses
import study500

from csc.configs.data import DataConfig


def get_config() -> DataConfig:
  return dataclasses.replace(
    study500.get_config(),
    array_resolution=50,
    memmap_dir="data/packs/pairs/50/train",
    val_memmap_dir="data/packs/pairs/50/val",
  )
```

`scripts/run_study.sh` does the whole sequence — generate, verify, pack, train, evaluate — with
`RESOLUTION` selecting which pack it builds and trains from:

```bash
GPUS=0-15 RESOLUTION=100 scripts/run_study.sh
STAGES=pack,train,eval RESOLUTION=50 scripts/run_study.sh   # reuse the shards, repack smaller
```

**The shards remain the source of truth.** A pack stores the observable — real, float16, already
coarsened — so it cannot reconstruct the phase and cannot serve `scope="same_realization"`, which
reads pilot beams; the pipeline refuses that combination rather than quietly returning something
else. Everything a pack *can* serve, it serves identically: the pipeline skips `ToObservable` and
`Resize` when reading one, because deriving an intensity from an intensity would square it.

Sizes for the study grid, and the time to build each pack at the 384 MB/s measured end to end:

| pack | samples | reads | writes | time |
|---|---|---|---|---|
| train | 39,000 | 78 GB | 780 MB | ~3.4 min |
| val | 9,750 | 19.5 GB | 200 MB | ~0.8 min |

A pack is also one file, so sixteen concurrent jobs share a single resident copy through the page
cache instead of each paging its own.

**A pack is a cache, and a stale cache is worse than none** — the run completes, the numbers look
plausible, and they describe data that no longer exists. `--verify` re-hashes every source shard:

```bash
python scripts/pack_memmap.py --manifest data/v2/study/manifest.json \
    --dataset lg15/res500_bin1/train/all_cn2 --out data/packs/pairs/500/train --verify
```

Evaluation reads the **shards**, not the pack: the test datasets are thirteen per-Cn² views a
training pack does not cover, and scoring is not throughput-bound. `DataConfig.for_eval` drops
`memmap_dir` for any dataset that is not the validation split, so this needs no flag.

To find out which regime a run is in, measure it:

```bash
python scripts/bench_pipeline.py --config configs/experiments/study_cnn.py \
    --manifest data/v2/study/manifest.json --variants
```

`--variants` rebuilds the pipeline with one stage removed at a time and reports what each costs, so
"should I drop the augmentation?" is a measurement rather than a guess. `--sweep-workers 0,4,8,16`
finds the worker count. Normalisation statistics are computed once outside the timed section, and
each configuration is timed twice with the faster reported — otherwise whichever ran first pays for
the cold page cache and looks worst.

---

## The conditioning study

**[docs/running_the_study.md](docs/running_the_study.md) is the runbook** — every command in order,
with the output each should produce and what to do when it does not.
[scripts/README.md](scripts/README.md) is the shorter tour. What follows is why it is shaped this
way.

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

Then pack the observable at each resolution the study cells will receive — see
[§ Packing](#packing) for why this is not optional at 500²:

```bash
for res in 500 250 125 50; do
    for split in train val; do
        python scripts/pack_memmap.py \
            --manifest data/v2/study/manifest.json \
            --dataset "lg15/res500_bin1/${split}/all_cn2" \
            --resolution "${res}" \
            --out "data/packs/pairs/${res}/${split}"
    done
done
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
├── alphabet.py  what a class is: the subset code, or a prescribed constellation
├── cn2.py       the turbulence grid, and the held-out levels, defined once
├── registry.py  the name → object tables (models, datasets)
├── configs/     base · data · model · experiment · loader · serialize
├── models/      protocol · build · heads · backbones/ · conditioning/ · layers/
├── data/        format · manifest · registry · sources · memmap · transforms
│                augment · conditioning · pipeline · stats · pool
├── train/       trainer · steps · losses · checkpoint · logging · workdir
├── eval/        predict · evaluator · metrics/ · writer · io
├── generate/    config · lg · medium · simulate · seeds · coarsen · writer · run
├── launch/      train.py · eval.py · generate.py · sweep.py
├── parallel/    scheduler · backends · slurm · state · sweep · mesh
├── testing/     fixtures shared by the tests
└── utils/       git · env · timing · hdf5

configs/         experiments/ · data/ · sweeps/   (config instances, python)
notebooks/       01 offline analysis of results · 02 dataset explorer — neither imports JAX
scripts/         generate_dataset.sh · pack_memmap.py · train_model.sh · run_study.sh
                 bench_pipeline.py · compare_pairs.py · build_results_index.py
                 study_conditioning/  the paired study, one script per cell
tests/           CPU-only, no real data required
legacy/          the superseded implementation, kept as a document (see legacy/README.md)
```

### Further reading

| Document | What it covers |
|---|---|
| [docs/conditioning_study_plan.md](docs/conditioning_study_plan.md) | The plan: three turbulence scenarios from one generation run, the packing matrix, and the run schedule |
| [docs/running_the_study.md](docs/running_the_study.md) | Step-by-step execution of the study, with expected output and failure modes at every stage |
| [scripts/README.md](scripts/README.md) | What each script is, and the study in five steps |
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

**Resolution is three quantities, and only one of them is a modelling choice.**
`sim_resolution` is the solver grid. `sensor_pool` is detector binning, applied at generation: it
destroys the phase, cannot be undone, and is therefore part of the dataset's identity — which is
why the study generates at `sensor_pool=1` and never uses it. `array_resolution` is what the
network receives, and it is free to change, because box-averaging a frame as it loads computes the
same intensities a coarser detector would measure (measured: 5.8e-07 relative). Each model
validates itself against the resolution it will actually get, so a configuration that degenerates
fails at config load rather than after hours of training.

That freedom has a cost, and [§ Packing](#packing) is how it is paid: coarsening per sample is
~800× slower than reading a frame already stored at the target resolution.

---

## Development

```bash
conda env create -f environment.yml && conda activate csc
pre-commit install

pytest                                        # CPU-only, no data needed
pytest -m "not slow and not gpu and not data" # what CI runs
ruff check . && ruff format .                 # configs, scripts and notebooks included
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

## What is here

| | |
|---|---|
| Backbones | CNN, ResNet-18-GN, ConvNeXt, ShuffleNetV2, MLP-Mixer, modal projection, ViT, Swin, funnel transformer |
| Conditioning | FiLM, AdaLN, AdaLN-Zero, cross-attention, token-concat (± resampler), channel-concat, hypernet-LoRA, oracle-Cn², BN-adapt |
| Reference encoders | CNN-mean, CNN-DeepSets, set transformer, shared backbone, Perceiver resampler |
| Tasks | symbol classification (softmax) and per-bit multilabel, on the same shards |
| Alphabets | the `2^M − 1` subset code, or a prescribed dictionary constellation |
| Entrypoints | `csc-generate`, `csc-train`, `csc-eval`, `csc-sweep`, local or SLURM |

The suite runs on CPU in about four minutes — no GPU, no real data — and covers the whole path:
generation, packing, the grain pipeline, every registered backbone and every conditioning mechanism
a backbone declares, the trainer with exact resume, the evaluator, the sweep scheduler and both
notebooks. A backbone added later inherits the shape, determinism and conditioning tests from
`MODELS.names()` without being listed anywhere.

What remains is running the study, which needs the GPU host: generating the 117 GB dataset and
working through `scripts/study_conditioning/`.

---

## License

MIT — see [LICENSE](LICENSE).
