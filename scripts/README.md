# Scripts

Shell and Python drivers. Everything here is a thin wrapper over `csc-generate`, `csc-train`,
`csc-eval` and `csc-sweep` — the logic lives in the package, and these decide *what* to run.

| | |
|---|---|
| `generate_dataset.sh` | generate a whole dataset, one shard per `(split, Cn²)`, in parallel across GPUs |
| `pack_memmap.py` | pack a dataset's observable into a memmap at a chosen resolution |
| `bench_pipeline.py` | measure how fast the input pipeline feeds a model, and where the time goes |
| `train_model.sh` | train one config and score the best checkpoint |
| `run_study.sh` | `study_cnn.py` end to end: generate → verify → pack → train → evaluate |
| `study_conditioning/` | **the conditioning study** — the runbook below |
| `compare_pairs.py` | the paired comparison the study is for |
| `build_results_index.py` | collect every evaluated run into one committable index |

---

# Does conditioning help?

For step-by-step execution — expected output at each stage, and what to do when it does not
appear — see [docs/running_the_study.md](../docs/running_the_study.md). This is the shorter tour.

The claim: **giving a receiver a handful of other measurements taken through the same turbulence
strength makes it decode better.**

The design is paired. Eight architectures, each trained **twice** — identical widths, optimiser,
schedule, batches, seed and data — differing only in whether the model is given a reference set.
`init_scale=0` makes the two numerically identical at step 0, so a gap that opens later is
attributable to the references and not to having added a second pathway. The result is the sign of
eight differences, not a ranking of sixteen numbers.

Run the four scripts in order. Each is resumable: the sweep state keys on every cell's resolved
config hash, so re-running skips what finished and retries what did not.

## 0. Before you start

```bash
conda activate csc
pip install -e ../paraxial_wave_solver     # generation only
```

Then rehearse the whole chain in about a minute, on data small enough to be disposable:

```bash
scripts/generate_dataset.sh smoke 4 2 2
DATA_DIR=data/v2/smoke DATA_CONFIG=smoke64 PACKS=/tmp/packs WORKDIR=/tmp/pairs \
    STEPS=25 CSC_PAIRS_BACKBONES=cnn \
    scripts/study_conditioning/01_native.sh
python scripts/compare_pairs.py --runs /tmp/pairs
```

That trains one pair rather than eight and proves the plumbing — generate, pack, train, evaluate,
compare — before a GPU host is committed to the real thing. The accuracies mean nothing: `smoke` is
deliberately not in a scintillation regime.

## 1. Generate

```bash
GPUS=0-15 scripts/generate_dataset.sh study 200 50 50 data/v2/study
```

39 shards over the thirteen-level Cn² grid in `csc/cn2.py`: **117 GB, 58,500 field solves.** Check
the cost first, and see what dropping to a cheaper preset would save:

```bash
csc-generate --estimate --preset study --train 200 --val 50 --test 50
```

Shards are written at the solver's own 500px resolution, uncompressed, with the phase intact and
**no pilot beams** — this study conditions on other samples at the same Cn², which are already in
the shard. (`--pilots 4` generates the `scope="same_realization"` arm instead: 585 GB and 292,500
solves, five times the cost, for references through the symbol's *own* medium.)

Generation is resumable at shard granularity — a shard that exists is finished, so re-running the
command is the resume. Verify what came out:

```bash
scripts/study_conditioning/00_preflight.sh
```

It rebuilds the manifest, which is where the invariants are checked: it **refuses** a dataset whose
splits share turbulence seeds, and reports any shard that records none. Then it builds all four
cells of the study without training anything, so a geometry that does not fit fails in seconds
rather than an hour in.

## 2. Pack, at each resolution you will compare

Sixteen runs read the training split sixteen times. Coarsening a 500px frame on load costs about
**0.8 ms per sample**; reading one already stored at the target resolution costs **0.001 ms**. At
this grid that is the difference between a GPU-bound sweep and a loader-bound one, so the study
scripts pack before they train.

**They do this for you** — `run_cell` packs the cell's resolution if it is not already there, and
skips it if it is. To pack ahead of time, or to control the worker count:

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

`data/packs/pairs/<resolution>/{train,val}` is the layout the scripts expect; `PACKS=` points
elsewhere, and `PACKS=` set to empty reads the shards instead.

`--resolution` must **divide** 500, because the reduction is an area average — a non-divisor is
refused with the divisors named. The useful sizes, and what each pack costs:

| resolution | train pack | val pack | note |
|---|---|---|---|
| 500 | 19.5 GB | 4.9 GB | the shards' own; the cell is named `native` |
| 250 | 4.9 GB | 1.2 GB | `02_coarse_half.sh` |
| 125 | 1.2 GB | 305 MB | `03_coarse_quarter.sh` |
| 50 | 195 MB | 49 MB | `04_coarse_eighth.sh` |

Packing runs **one process per shard**, up to one per core (`--workers N` caps it), and is
dominated by reading the shards rather than by the resolution — so packing four resolutions costs
roughly four passes over the data, not four times the arithmetic. Measured on six shards with six
workers: 11.7 s → 2.7 s. The output is byte-identical however many workers run.

A pack is a **cache**, and a stale cache is worse than none — the run completes, the numbers look
plausible, and they describe data that no longer exists. `--verify` re-hashes every source shard:

```bash
python scripts/pack_memmap.py --manifest data/v2/study/manifest.json \
    --dataset lg15/res500_bin1/train/all_cn2 --out data/packs/pairs/100/train --verify
```

## 3. Run the pairs

Four cells, sixteen runs each — eight pairs at four resolutions:

```bash
export DATA_DIR=data/v2/study DATA_CONFIG=study500 GPUS=0-15 JOBS_PER_GPU=2

scripts/study_conditioning/01_native.sh          # 500px
scripts/study_conditioning/02_coarse_half.sh     # 250px
scripts/study_conditioning/03_coarse_quarter.sh  # 125px
scripts/study_conditioning/04_coarse_eighth.sh   #  50px
```

Each cell packs what it needs, runs its sixteen trainings across the pool, and evaluates every run
that finished. The eight architectures are CNN, modal projection, ShuffleNetV2, MLP-Mixer,
ResNet-18-GN, ConvNeXt, ViT and Swin — cheap first, so a broken sweep fails in minutes rather than
after the first transformer. Conditioning is FiLM for the convolutional and MLP trunks and
AdaLN-Zero for the transformers, because that is what each declares support for; nothing is
compared *across* pairs, so the mechanism differing between families is not a confound.

Geometry per resolution is chosen against each model's own `validate_for_input`, not tabulated, so
a backbone that cannot be built at 50px is caught at config load.

## 4. Run the control

```bash
scripts/study_conditioning/05_control_global.sh
```

Eight runs, not sixteen: the same conditioned models with `scope="global"` — references drawn from
*any* turbulence level. They still get K reference frames, still pay for a reference encoder, still
have the same parameter count, but the references now carry no information about the channel the
symbol travelled. **This is what separates "conditioning helps" from "extra images help."** If the
gain in step 3 survives here, it was never about the channel.

The unconditional half of each pair is byte-identical to the one `01_native.sh` already trained, so
it is not retrained; the report compares against it.

## 5. Read the result

```bash
scripts/study_conditioning/06_report.sh
```

Writes `results/conditioning.md`:

- **Per pair, per turbulence level** — the accuracy difference, with **McNemar's test** on the
  stored per-sample predictions. McNemar is the right test because both arms saw the same
  evaluation samples in the same order; only the samples they disagree on carry information.
- **Per pair, overall** — the difference pooled across levels, which is the number to quote.
- **Across the eight pairs** — the **sign test**. Eight architectures are eight near-independent
  experiments, so "how many of eight improved" is a claim about the problem rather than about any
  one network, and it needs no assumption about how accuracy is distributed.

To look at the data behind it — the alphabet, the modes, symbols across turbulence levels, what
coarsening does to them:

```bash
CSC_DATA=data/v2/study jupyter lab notebooks/02_dataset_explorer.ipynb
```

---

## Knobs

Every script reads these from the environment; `_common.sh` holds the defaults.

| | | |
|---|---|---|
| `DATA_DIR` | `data/v2/small` | where the shards live |
| `DATA_CONFIG` | `small256` | the matching stem under `configs/data/` |
| `WORKDIR` | `runs/pairs` | where runs are written |
| `PACKS` | `data/packs/pairs` | pack root; empty reads the shards |
| `PACK_WORKERS` | one per core | processes to pack with |
| `GPUS` | `0` | devices, `0-7` or `0,1` |
| `JOBS_PER_GPU` | `1` | co-tenants per card |
| `STEPS` | `3000` | optimisation steps per run |
| `SEEDS` | `0` | comma-separated; more seeds means more pairs |
| `CSC_PAIRS_BACKBONES` | all eight | comma-separated subset, for rehearsals |
| `PYTHON` | `python` | interpreter |

## If it is slower than it should be

Measure before changing anything:

```bash
python scripts/bench_pipeline.py --config configs/experiments/study_cnn.py \
    --manifest data/v2/study/manifest.json --variants
```

`--variants` rebuilds the pipeline with one stage removed at a time and reports what each costs, so
"should I drop the augmentation?" is a measurement rather than a guess. `--sweep-workers 0,4,8,16`
finds the worker count. Compare the result against what the model consumes: the loop runs at
`min(model, loader)`, and a loader below a few thousand samples per second is the thing to fix.

`artifacts/model_summary.txt` in each run directory records an `input source` line naming what that
run actually read — `MemmapShardSource` or `HDF5ShardSource`, with its geometry — so a slow run and
a fast one are distinguishable afterwards rather than by stopwatch.
