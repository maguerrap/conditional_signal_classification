# Runbook: does conditioning help?

**Audience: an agent executing this end to end.** Every command is copy-pasteable. Every step
states what it should print and how to check it worked. Where a choice exists, this document makes
it — do not substitute your own.

**Do not improvise around a failure.** Each step has a *Failure modes* subsection. If you hit
something not listed there, stop and report it rather than working around it: most failures here
mean the data is wrong, and a workaround produces a plausible-looking result that is not about
turbulence.

---

## 0. What you are running, and how you will know it worked

**The claim.** Giving a receiver a handful of other measurements taken through the same turbulence
strength makes it decode better.

**The design.** Eight architectures, each trained **twice** — identical widths, optimiser,
schedule, batches, seed and data — differing only in whether the model receives a reference set.
Repeated at four resolutions. Plus a control that keeps the references but destroys their
information.

**The deliverable.** `results/conditioning.md`, containing per-pair accuracy differences with
McNemar p-values, and a sign test across the eight architectures, for each resolution.

**Success looks like:** most of the eight pairs improved at each resolution, with a sign-test
p-value that says so, and the control (step 6) showing a markedly smaller effect. **Failure to
reproduce is a valid outcome** — report the numbers you get, do not tune until they look better.

### Total cost

| | |
|---|---|
| Field solves | 58,500 |
| Shards on disk | 117 GB |
| Packs on disk | 32 GB (all four resolutions) |
| **Peak disk** | **~150 GB**, plus run outputs |
| Training runs | 72 (4 cells × 16, plus 8 control) |
| Wall clock | dominated by generation; hours on 16 GPUs, days on one |

---

## 1. Preconditions

Run these first. All four must pass before you continue.

```bash
cd /path/to/conditional_signal_classification
conda activate csc
python -c "import csc, jax; print('csc ok', jax.devices())"
python -c "import paraxial_wave_solver; print('solver ok')"
df -h .
nvidia-smi --query-gpu=index,name,memory.total --format=csv
```

**Required:**

- `jax.devices()` lists your GPUs. If it prints `[CpuDevice(id=0)]`, JAX has no CUDA build —
  `pip install -e ".[cuda,dev,analysis]"` and re-check. Generation on CPU is possible but will take
  days; do not start the full grid on CPU without saying so.
- `paraxial_wave_solver` imports. If not: `pip install -e ../paraxial_wave_solver`. Needed for
  step 2 only; steps 4–7 do not need it.
- **At least 200 GB free** on the filesystem holding `data/`.

Note how many GPUs you have. Everywhere below that says `GPUS=0-15`, substitute your actual range
(`0-7`, `0,1`, or `0` for a single card).

---

## 2. Generate the high-resolution dataset

This is the long step and everything else depends on it.

### 2a. Confirm the cost before starting

```bash
csc-generate --estimate --preset study --train 200 --val 50 --test 50
```

**Expected output** (must match; if it does not, the repo is not in the state this runbook assumes
— stop and report):

```text
preset study: 500^2 x 100 steps, 0 pilots, 15 classes
grid   13 Cn2 levels x (200 train + 50 val + 50 test) realizations

  shards                     39
  samples                58,500
  field solves           58,500   (one per sample)
  raw arrays           117.0 GB
  on disk              117.0 GB   (uncompressed; gzip saves 7%)
  memmap pack           29.2 GB   (float16 intensity, what training reads)
```

The two numbers that matter: **39 shards** and **117.0 GB**. `0 pilots` is correct and deliberate —
this study conditions on other samples at the same Cn², which are already in each shard.

### 2b. Generate

```bash
GPUS=0-15 scripts/generate_dataset.sh study 200 50 50 data/v2/study
```

Positional arguments are `<preset> <train> <val> <test> <outdir>` — do not reorder them. `GPUS`
schedules one shard per device at a time.

**Expected output:** a header naming the grid, then one line per shard as it finishes:

```text
=== generating 'study' into data/v2/study
    realizations: train=200 val=50 test=50
    cn2 grid:     4.4e-10 8e-10 1.4e-09 ... 8e-08
39 shards (0 already written) | 16 devices x 1 = 16 slots
[  1/39] ok   train_cn2-4.4e-10 gpu=0 12.3 min
...
39/39 shards written
```

**This is resumable.** A shard that exists is finished, because each is a separate file written
under a `.partial` name and renamed only when complete. If the job dies, **re-run the identical
command** — it skips what is done. Do not delete anything first.

**Run it under `nohup`, `tmux` or `screen`**; it outlives a login session.

### Failure modes

| Symptom | Cause | Action |
|---|---|---|
| `no dataset at ... run scripts/generate_dataset.sh first` | wrong working directory | `cd` to the repo root |
| `ModuleNotFoundError: paraxial_wave_solver` | solver not installed | `pip install -e ../paraxial_wave_solver` |
| A shard fails, others succeed | see `data/v2/study/logs/<name>.log` | fix the cause, re-run the same command |
| Disk full partway | under-provisioned | free space, re-run; finished shards are kept |
| `*.h5.partial` files remain | the run died mid-shard | expected; re-running overwrites them. Never rename one to `.h5` |

---

## 3. Verify the dataset

**Do not skip this.** The failure it catches — splits sharing turbulence realizations — is
train/test leakage that inflates every number downstream without ever looking wrong.

```bash
DATA_DIR=data/v2/study DATA_CONFIG=study500 scripts/study_conditioning/00_preflight.sh
```

**Expected output:**

```text
=== dataset
    39 shards, 13 turbulence levels, seeds verified disjoint
    study500: 500px native

=== cell 0: native
    16 runs
      cnn               CNNConfig              none | film (same_cn2, K<=4)
      ...
      swin              SwinConfig             none | adaln_zero (same_cn2, K<=4)
=== cell 1: 250
    16 runs
      ...
=== cell 2: 125
=== cell 3: 50

=== every cell builds.  Run 01_native.sh next.
```

**Check all four:**

1. `39 shards` and `13 turbulence levels`.
2. `seeds verified disjoint` — this line is only printed if the check passed.
3. `study500: 500px native`.
4. Four cells at **native, 250, 125, 50**, each listing **16 runs** and **8 backbones**.

This trains nothing and takes seconds.

### Failure modes

| Symptom | Meaning | Action |
|---|---|---|
| `splits overlap in seed range` | train/test leakage | **Stop.** Do not train on this data. Report it |
| `does not record [seed_start, seed_end]` | shards predate seed recording | regenerate; do not proceed |
| fewer than 39 shards | generation incomplete | re-run step 2b |
| `no cnn geometry fits 50px` | a backbone cannot be built that small | report; do not silently drop a cell |

---

## 4. Pack the observable at each resolution

### Why this step exists

A shard holds a 500×500 complex field: 2 MB. Feeding a 250px network from it means reading that
frame, squaring it, and area-averaging four pixels into one — **per sample, per epoch, in every one
of the sixteen concurrent runs.** Measured: **0.809 ms/sample** that way against **0.001 ms** to
read a frame already stored at the target resolution. Packing does the reduction once.

Skipping this step does not produce wrong numbers. It produces a study that takes an order of
magnitude longer and leaves the GPUs idle.

### 4a. Pack

A cell packs its own resolution if it does not find one, so this step is not strictly required —
but **do it anyway**. Packing all four up front lets you verify every one before committing 72 runs,
and a cell that packs mid-sweep does it while sixteen GPUs wait.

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

**The output directory layout is not negotiable.** `data/packs/pairs/<resolution>/{train,val}` is
exactly what the study scripts look for: the directory is named for the resolution the pack holds,
including `500` for the uncoarsened one. If a cell cannot find its pack it packs one itself, so a
wrong path costs time rather than correctness — but it costs it four times over.

**Expected output per pack:**

```text
packing 13 shards of lg15/res500_bin1/train/all_cn2 -> data/packs/pairs/250/train
  500px shards -> 250px pack (area average, 2:1), intensity, float16
  16 workers
  1/13 shards
  ...
data/packs/pairs/250/train
  39,000 samples at 250x250, float16, intensity, from 13 shards
  4.88 GB  (125.0 KB/sample)
```

**Expected sizes** — check each against this table:

| resolution | train | val | reduction |
|---|---|---|---|
| 500 | 19.50 GB | 4.88 GB | none (`1:1`) |
| 250 | 4.88 GB | 1.22 GB | `2:1` |
| 125 | 1.22 GB | 305 MB | `4:1` |
| 50 | 195 MB | 49 MB | `10:1` |

Total 32.2 GB. Each pack reads the full 78 GB (train) or 19.5 GB (val) of shards, so the *time* is
similar for every resolution; only the output shrinks.

Packing runs one process per shard, up to one per core. Add `--workers N` if you need to cap it
(a shared filesystem, or another job on the node).

### 4b. Verify each pack

```bash
for res in 500 250 125 50; do
  for split in train val; do
    python scripts/pack_memmap.py \
        --manifest data/v2/study/manifest.json \
        --dataset "lg15/res500_bin1/${split}/all_cn2" \
        --out "data/packs/pairs/${res}/${split}" --verify
  done
done
```

Each must end with **`pack is current`**. A pack is a cache; a stale one produces a run that
completes with plausible numbers describing data that no longer exists.

### 4c. Confirm all eight packs exist

```bash
for res in 500 250 125 50; do
  for split in train val; do
    d="data/packs/pairs/${res}/${split}"
    if [[ -f "${d}/header.json" ]]; then
      python -c "
import json,sys
h=json.load(open('${d}/header.json'))
print(f\"  ok   ${d}  {h['shape'][0]:,} samples at {h['resolution']}px {h['dtype']}\")"
    else
      echo "  MISSING ${d}"
    fi
  done
done
```

**All eight lines must say `ok`**, and the resolution in each must equal the directory name. Do not
start step 5 until they do.

### Failure modes

| Symptom | Cause | Action |
|---|---|---|
| `an area average needs an integral ratio. Use a divisor of 500` | resolution does not divide 500 | use only 500, 250, 125, 50 |
| `N shards changed since packing` | shards regenerated after packing | delete that pack directory and re-pack |
| `could not start worker processes` warning | caller's `__main__` not importable | harmless; it packed serially. Run from the shell as shown |
| Pack size differs from the table | wrong `--resolution` or `--dataset` | delete and re-pack; check the `-> Npx pack` line |
| `matched no shards in the manifest` | manifest missing or wrong dataset name | re-run step 3 |

---

## 5. Run the four resolution cells

Set the environment once, then run the four scripts **in order**. Each is a separate invocation;
do not background them concurrently — they share the GPU pool.

```bash
export DATA_DIR=data/v2/study
export DATA_CONFIG=study500
export PACKS=data/packs/pairs
export WORKDIR=runs/pairs
export GPUS=0-15
export JOBS_PER_GPU=2

scripts/study_conditioning/01_native.sh          # 500px — 16 runs
scripts/study_conditioning/02_coarse_half.sh     # 250px — 16 runs
scripts/study_conditioning/03_coarse_quarter.sh  # 125px — 16 runs
scripts/study_conditioning/04_coarse_eighth.sh   #  50px — 16 runs
```

**Expected output per cell:**

```text
    39 shards, 13 turbulence levels, seeds verified disjoint
--- data/packs/pairs/250/train exists, skipping
--- data/packs/pairs/250/val exists, skipping
=== 250 px, scope=same_cn2: 16 runs on GPUs 0-15
16 cells | 16 devices x 2 = 32 slots
[  1/16] ok   pairs_coarse250_cnn_plain_seed0-<hash> gpu=0 8.4 min
...
16/16 succeeded
--- evaluating runs/pairs/pairs/coarse250/cnn/cond/seed0/<run-id>
...
```

**Check after each cell — both of these:**

```bash
# 1. Every run produced results.
find runs/pairs -name results.h5 | wc -l      # 16 after cell 1, 32 after cell 2, ...

# 2. Every run read a PACK, not the shards.
grep -h "input source" $(find runs/pairs -name model_summary.txt) | sort | uniq -c
```

The second check must show **only `MemmapShardSource`** lines, one per resolution:

```text
  16 input source    MemmapShardSource(shards=13, samples=39000, resolution=500, observable=intensity)
  16 input source    MemmapShardSource(shards=13, samples=39000, resolution=250, observable=intensity)
```

If you see `HDF5ShardSource`, that cell read the 500px shards and coarsened every sample on load —
correct results, roughly an order of magnitude slower. It means `PACKS` was unset or its pack was
missing. Stop, fix it, and re-run that cell (delete the affected runs first so they are retrained,
since the sweep will otherwise skip them as finished).

**Each cell is resumable.** The sweep keys on each cell's resolved config hash: re-run the same
script and it skips what finished. Failed cells are *not* retried automatically — add
`--retry-failed` only after reading the log, because a bad config is a more common cause than a
flaky node.

Logs for a failed run: `runs/pairs/sweep_logs/<job-name>.log`.

### What each cell contains

Eight pairs, cheap architectures first so a broken sweep fails in minutes:

| order | backbone | mechanism |
|---|---|---|
| 1 | `cnn` | `film` |
| 2 | `modal_projection` | `film` |
| 3 | `shufflenet` | `film` |
| 4 | `mixer` | `film` |
| 5 | `resnet` | `film` |
| 6 | `convnext` | `film` |
| 7 | `vit` | `adaln_zero` |
| 8 | `swin` | `adaln_zero` |

Each appears twice, as `.../plain/...` and `.../cond/...`. The mechanism differs between
convolutional and transformer families because that is what each declares support for; nothing is
compared *across* pairs, so this is not a confound.

### Failure modes

| Symptom | Cause | Action |
|---|---|---|
| `data.array_resolution=X but the pack ... holds Ypx` | wrong pack for the cell | re-pack at X, or check `PACKS` |
| `the pack covers N shards and this dataset selects M` | pack built from a different split | re-pack that split |
| `does not store` pilot beams | a config asking for `same_realization` | not part of this study; report it |
| One cell's runs all fail immediately | usually a missing pack | check `data/packs/pairs/<res>/` exists |
| Out of memory on a card | `JOBS_PER_GPU` too high at 500px | set `JOBS_PER_GPU=1` and re-run the cell |

---

## 6. Run the control

**In the same shell as step 5**, so it inherits `DATA_DIR`, `DATA_CONFIG`, `PACKS`, `WORKDIR` and
`GPUS`. In a fresh shell, export them again first — otherwise this reads the `small` dataset, or
reads the study shards without a pack.

```bash
export DATA_DIR=data/v2/study DATA_CONFIG=study500 PACKS=data/packs/pairs \
       WORKDIR=runs/pairs GPUS=0-15 JOBS_PER_GPU=2

scripts/study_conditioning/05_control_global.sh
```

It reuses the 500px pack from step 4 — `data/packs/pairs/500/` — and should print
`--- data/packs/pairs/500/train exists, skipping`.

**Eight runs, not sixteen** — this is expected and correct. The unconditional half of each pair is
byte-identical to what `01_native.sh` already trained, so it is not retrained; the report compares
against it.

These are the same conditioned models with `scope="global"`: references drawn from *any* turbulence
level. They still receive K reference frames, still pay for a reference encoder, still have the same
parameter count — but the references carry no information about the channel the symbol travelled.

**This is the step that makes the result mean something.** If the gain measured in step 5 survives
here, it was never about the channel.

---

## 7. Produce the report

```bash
scripts/study_conditioning/06_report.sh
```

**In the same shell again**, or re-export as in step 6.

Evaluation reads the **shards**, not the packs, and that is deliberate: the test datasets are
thirteen per-Cn² views that a training pack does not cover, and scoring is one pass rather than
hundreds of epochs. `DataConfig.for_eval` drops `memmap_dir` for any dataset that is not the
validation split, so this needs no flag — and seeing `HDF5ShardSource` in the *evaluation* logs is
correct, unlike in step 5.

This evaluates anything left unscored, then writes two files:

- **`results/conditioning.md`** — the answer.
- `results/conditioning_index.md` — every run, for reference.

**Expected structure of `results/conditioning.md`:**

```text
# Does conditioning help?

## native

| backbone | seed | plain | conditioned | Δ | McNemar p |
|---|---|---|---|---|---|
| cnn | seed0 | 0.7412 | 0.8021 | +0.0609 | 1.2e-07 |
... eight rows ...

**7 of 8 pairs improved**, mean Δ accuracy +0.0512, sign-test p = 0.0703.

<details><summary>per turbulence level</summary> ... </details>

## coarse250
...
## coarse125
...
## coarse50
...
## native-global
...
```

**Read it as follows:**

- **Δ** is conditioned minus unconditional. Positive means conditioning helped that pair.
- **McNemar p** tests one pair on the same evaluation samples. Only the samples the two models
  disagree on carry information.
- **`N of 8 pairs improved` + sign-test p** is the headline: eight architectures are eight
  near-independent experiments.
- **`native-global`** is the control. Its Δ should be **much smaller** than `native`'s. If it is
  comparable, the gain is not coming from the channel information, and that is the finding.
- **Per turbulence level** matters: the benefit is expected to *grow* with Cn². A flat difference
  across four decades is a different result from one that grows, and worth reporting separately.

### Failure modes

| Symptom | Cause | Action |
|---|---|---|
| `no evaluated pair runs under runs/pairs` | nothing finished, or wrong `--runs` | check `find runs/pairs -name results.h5` |
| A cell shows `no complete pairs yet` | one arm of every pair failed | check `runs/pairs/sweep_logs/` |
| `McNemar p` is `n/a` | predictions not stored | ensure `eval.save_predictions=True`; re-evaluate |
| Fewer than 8 rows in a cell | some runs failed | re-run that cell's script; it resumes |

---

## 8. Report back

Include, verbatim:

1. The `csc-generate --estimate` output from step 2a.
2. The preflight output from step 3.
3. The pack size table you actually got in step 4a.
4. The full contents of `results/conditioning.md`.
5. Any failure-mode row you hit and what you did.

State the headline plainly: **how many of eight pairs improved at each resolution, the sign-test
p-values, and how the control compares.** Do not editorialise beyond what the numbers support, and
do not omit a resolution because its result was unfavourable.

---

## Appendix A: doing this on a smaller machine

The full grid needs a multi-GPU host. To rehearse the entire chain in about a minute, on data small
enough to throw away:

```bash
scripts/generate_dataset.sh smoke 4 2 2
DATA_DIR=data/v2/smoke DATA_CONFIG=smoke64 PACKS=/tmp/packs WORKDIR=/tmp/pairs \
    STEPS=25 CSC_PAIRS_BACKBONES=cnn \
    scripts/study_conditioning/01_native.sh
python scripts/compare_pairs.py --runs /tmp/pairs
```

This trains one pair instead of eight and proves every stage works. **The accuracies are
meaningless** — `smoke` is deliberately not in a scintillation regime, so its images barely change
with turbulence. Use it to validate the pipeline, never to draw a conclusion.

A middle option is the `small` preset (256px, 6 Cn² levels): `scripts/generate_dataset.sh small
20 6 6`, then `DATA_CONFIG=small256 DATA_DIR=data/v2/small`, whose cells are 256/128/64/32.

## Appendix B: every knob

| variable | default | meaning |
|---|---|---|
| `DATA_DIR` | `data/v2/small` | where the shards live |
| `DATA_CONFIG` | `small256` | matching stem under `configs/data/` |
| `PACKS` | `data/packs/pairs` | pack root; set empty to read shards directly |
| `PACK_WORKERS` | one per core | processes to pack with |
| `WORKDIR` | `runs/pairs` | where runs are written |
| `GPUS` | `0` | devices: `0-15`, `0,1`, `0-3,8-11` |
| `JOBS_PER_GPU` | `1` | co-tenants per card |
| `STEPS` | `3000` | optimisation steps per run |
| `SEEDS` | `0` | comma-separated; more seeds means more pairs |
| `CSC_PAIRS_BACKBONES` | all eight | comma-separated subset, for rehearsals only |
| `PYTHON` | `python` | interpreter |

## Appendix C: if it is slower than expected

```bash
python scripts/bench_pipeline.py --config configs/experiments/study_cnn.py \
    --manifest data/v2/study/manifest.json \
    --resolution 250 --memmap-dir data/packs/pairs/250/train --variants
```

`--variants` removes one pipeline stage at a time and reports what each costs. Compare the result
against what the model consumes — the loop runs at `min(model, loader)`.

Each run also records what it read, in `<run>/artifacts/model_summary.txt`:

```text
input source    MemmapShardSource(shards=13, samples=39000, resolution=250, observable=intensity)
```

`MemmapShardSource` means it read a pack. `HDF5ShardSource` means it read the shards and coarsened
per sample — which is the slow path, and means `PACKS` was not set or the pack was missing.
