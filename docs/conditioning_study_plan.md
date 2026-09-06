# Plan: what conditioning buys, and where

Three questions, one dataset, one generation run.

| | Question | Train on | Score on |
|---|---|---|---|
| **A. In-distribution** | Does conditioning help at a turbulence strength the model has seen? | all 13 Cn² levels | each of the 13 |
| **B. Extrapolation** | Does it help at turbulence *stronger* than anything it trained on? | the weakest 10 | the strongest 3, unseen |
| **C. Interpolation** | Does it help in gaps between levels it has seen? | 10, with 3 interior levels removed | those 3, unseen |

**B is the one conditioning should win most.** An unconditional model meeting 8×10⁻⁸ has only its
priors; a conditional one has a direct measurement of the channel it is decoding right now. If the
advantage does not grow from A to B, the references are being used as a turbulence-strength prior
rather than as channel information — which is a finding, and the reason C exists as the control on
that reading: interpolation asks the model to fill a gap it could plausibly have priored its way
across.

---

## 1. Generate once

All three scenarios read **the same 39 shards**. They differ only by a filter on Cn², which the
registry already expresses as named views:

```bash
GPUS=0-15 scripts/generate_dataset.sh study 200 50 50 data/v2/study   # 117 GB, 58,500 solves
```

| Scenario | train view | val view | levels |
|---|---|---|---|
| A | `lg15/res500_bin1/train/all_cn2` | `…/val/all_cn2` | 13 |
| B | `lg15/res500_bin1/train/cn2_extrap_holdout` | `…/val/cn2_extrap_holdout` | 10 |
| C | `lg15/res500_bin1/train/cn2_interp_holdout` | `…/val/cn2_interp_holdout` | 10 |

The held-out levels come from `csc/cn2.py` and are checked at import to be members of the generated
grid — an exclusion that matches nothing excludes nothing, and would silently turn a holdout into
the full training set:

```text
grid (13):      4.4e-10  8.0e-10  1.4e-09  2.5e-09  4.4e-09  8.0e-09  1.4e-08
                2.5e-08  4.4e-08  6.0e-08  7.0e-08  7.5e-08  8.0e-08
interp holdout: 1.4e-09  8.0e-09  2.5e-08        (interior, spread across the range)
extrap holdout: 7.0e-08  7.5e-08  8.0e-08        (contiguous, at the top)
```

The extrapolation holdout is a **contiguous block at the top**. Holding out 8.0e-08 while training
on 7.5e-08 would not be extrapolation.

---

## 2. Pack once per (scenario, resolution)

Training reads packs, not shards: coarsening a 500px frame on load costs ~0.8 ms/sample against
0.001 ms to read one already at the target resolution.

### Train and validation

```text
scenario          levels    train      val | train pack at 500 / 250 / 125 / 50
all_cn2               13   39,000    9,750 | 19.50 GB / 4.88 GB / 1.22 GB / 195 MB
extrap_holdout        10   30,000    7,500 | 15.00 GB / 3.75 GB / 938 MB / 150 MB
interp_holdout        10   30,000    7,500 | 15.00 GB / 3.75 GB / 938 MB / 150 MB
```

All four resolutions, all three scenarios, train and validation: **81.8 GB** — against
re-generating 117 GB per scenario, which is what a naive "one dataset per experiment" would cost.

### Test — and this is where packing pays most

Every run is scored on 13 per-level datasets plus the mixed split. Unpacked, that is **39 GB of
shard reads per run**:

| runs | shard reads if test sets are not packed |
|---|---|
| 48 (phase 1) | 1.9 TB |
| 192 (full matrix) | 7.5 TB |

A 125px test pack of all 13 levels is **305 MB** and stays in page cache across every run. The test
packs are **shared by all three scenarios** — the same shards, the same filter, scored identically —
so they are built once. All of them, at all four resolutions, are **15.9 GB**:

| test view | samples | pack at 500 / 250 / 125 / 50 |
|---|---|---|
| `test/all_cn2` | 9,750 | 4.88 GB / 1.22 GB / 305 MB / 49 MB |
| `test/cn2_interp_only` | 2,250 | 1.12 GB / 281 MB / 70 MB / 11 MB |
| `test/cn2_extrap_only` | 2,250 | 1.12 GB / 281 MB / 70 MB / 11 MB |
| `test/cn2_<level>` ×13 | 750 each | 375 MB / 94 MB / 23 MB / 4 MB each |

### Layout

```text
data/packs/pairs/<resolution>/<dataset view with "/" -> "_">/
    125/lg15_res500_bin1_train_all_cn2/
    125/lg15_res500_bin1_val_all_cn2/
    125/lg15_res500_bin1_train_cn2_extrap_holdout/   …and the interp pair
    125/lg15_res500_bin1_test_all_cn2/
    125/lg15_res500_bin1_test_cn2_extrap_only/       …and cn2_interp_only
    125/lg15_res500_bin1_test_cn2_4.4e-10/  … ×13
    500/…  250/…  50/…
```

One directory per `(resolution, dataset view)`, named for what it holds — the convention
`csc.data.memmap.pack_directory` implements, which is how evaluation finds a pack without being
told a dozen paths. The view is also recorded *inside* the pack and checked on read, so a pack of
the wrong filter is refused rather than scored. Packing is one pass over the shards per view,
parallel across shards.

---

## 3. The run matrix

A cell is **eight pairs — sixteen runs**: each of CNN, modal projection, ShuffleNetV2, Mixer,
ResNet-18-GN, ConvNeXt, ViT and Swin, trained with and without conditioning, identical in every
other respect.

### Phase 1 — the three scenarios at one resolution (48 runs)

Fix resolution at **125px**: enough to resolve the mode structure, cheap enough that 48 runs is a
day rather than a week, and already one of the coarsening ladder's cells
(`03_coarse_quarter.sh`), so no pack exists outside the layout above.

| cell | train view | scored on |
|---|---|---|
| `A/res125` | `train/all_cn2` | 13 per-level + `all_cn2` |
| `B/res125` | `train/cn2_extrap_holdout` | `cn2_extrap_only` (unseen) + the 10 seen |
| `C/res125` | `train/cn2_interp_holdout` | `cn2_interp_only` (unseen) + the 10 seen |

Packs needed: **4.6 GB** (3 train, 3 val, 16 test, all at 125px). **This is the headline** —
everything after it is a robustness check.

### Phase 2 — does the advantage survive coarser sensors? (48 more runs)

Scenario A only, at 500 / 250 / 50 px (125 is already done). Answers whether conditioning is
recovering information a coarser detector destroys, or something the detector never had.

### Phase 3 — controls (32 runs)

| control | what it rules out |
|---|---|
| `scope="global"`, all three scenarios at 125px, conditioned arm only — 8 runs each, 24 total | that the gain is "extra images" rather than "this channel" |
| `oracle_cn2` on A at 125px — 8 runs | it is the ceiling: if learned conditioning matches it, conditioning is estimating a scalar, not inverting a channel |

The unconditional arms are not retrained: they are byte-identical to phase 1's, and the report
compares against those.

### Phase 4 — seeds (96 runs, optional)

Repeat phase 1 with `SEEDS=1,2`. The sign test across eight architectures is already a
multi-experiment claim; seed replicates turn each pair's Δ from a point into an interval.

**Total: 48 + 48 + 32 = 128 runs core; 224 with two extra seeds on phase 1.**

---

## 4. What each scenario's report should say

`scripts/compare_pairs.py` already produces, per cell: per-pair Δ accuracy with McNemar on the
stored per-sample predictions, and a sign test across the eight architectures. On top of that:

**A (in-distribution).** Δ per turbulence level. The expected shape is a benefit that *grows* with
Cn²: at weak turbulence there is little to correct. A flat Δ across four decades means the
references are being used as something other than a channel estimate.

**B (extrapolation).** Two numbers per pair: Δ on the seen levels, and Δ on the three unseen
strongest. The claim conditioning is supposed to support is that the second exceeds the first. If
both models collapse equally on unseen turbulence, conditioning is not transferring.

**C (interpolation).** Same split, on interior gaps. Interpolation is the easier generalisation, so
a gain here that is absent in B says the model is interpolating a prior rather than reading the
channel.

**Across scenarios.** The headline table is nine numbers: mean Δ and sign-test p for each of A, B,
C. The single sentence the study is trying to earn is whether Δ(B) > Δ(A).

---

## 5. What this needed, and what it now does

The two blocking items are built. What follows is what they do, so the plan reads with them in it.

### 5.1 Evaluation reads packs — *done*

`DataConfig.memmap_root` names a tree of packs, and `for_eval` derives one per test view through
`pack_directory`. A run scores fourteen views — thirteen levels plus an aggregate — so naming a
directory for each would be fourteen chances to name one wrong.

A view with no pack under the root **raises**, naming the command to build it, rather than falling
back to the shards: that fallback is correct and an order of magnitude slower, which is not a
difference anyone notices in time.

### 5.2 Scenarios are a knob — *done*

`SCENARIO=all|extrap|interp` on the study scripts, `CSC_PAIRS_SCENARIO` underneath. It selects the
train and validation views and the scenario's own test aggregate; **every Cn² level is scored
separately regardless**, so the report can split the levels a holdout kept from the ones it
withheld. The scenario is in the cell name, so its runs land in their own directory and their own
report section.

`pack_cell` asks the *sweep* which views it needs rather than reconstructing the list, so the
train, validation and evaluation views cannot drift apart from what is packed.

`compare_pairs.py` gained the readout the holdout scenarios exist for:

```text
Levels withheld from training: 7.0e-08, 7.5e-08, 8.0e-08.

| backbone | seed | Δ on levels seen | Δ on levels withheld |
...
**Conditioning helped more on withheld levels in 7 of 8 pairs**, mean gap +0.031,
sign-test p = 0.070.
```

### 5.3 `configs/data/heldout_cn2_interp.py` is stale — *not blocking*

It names `lg15/res100_bin5/train/cn2_interp_holdout`, from the binned family the study no longer
generates:

```text
FAILS: dataset 'lg15/res100_bin5/train/cn2_interp_holdout' matched no shards in the manifest
```

Superseded by `SCENARIO=interp`. Either repoint it at `res500_bin1` or delete it; leaving it is a
trap.

---

## 6. Cost

| | |
|---|---|
| Generation | once — 117 GB, 58,500 solves |
| Train/val packs | 3 scenarios × 4 resolutions — 81.8 GB |
| Test packs | shared by all scenarios — 15.9 GB across all four resolutions |
| **Disk** | **215 GB** including the 117 GB of shards |
| Phase 1 alone | 4.6 GB of packs, 48 runs |
| Runs | 128 core, 224 with seed replicates |
| Re-generation | **none** — every scenario is a filter on the same shards |

---

## 7. Order of work

1. Fix or delete 5.3.
2. Generate (§1) and verify — `00_preflight.sh`.
3. Pack phase 1's views at 125px only: 3 train, 3 val, 16 test. **4.6 GB.**
4. Rehearse the whole chain on `smoke` with one backbone.
5. Run phase 1. Report the nine headline numbers before starting phase 2.
6. Phases 2–4 as the phase 1 result warrants: if conditioning shows nothing at 125px in any
   scenario, a resolution sweep of the same non-effect is not the next experiment to run.
