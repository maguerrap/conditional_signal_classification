# Paper experiments: run plan (hand-off document)

**Audience:** an LLM agent with shell access to this repo and its 16 GPUs.
**Goal:** produce the missing results for the Optics Letters manuscript (`optics_letters/main_optics.tex`) on the
*new* pilot study. **Nothing in `optics_letters/*.tex` should be edited by the agent running this plan.**
**Owner of the plan:** see the planning conversation in `paper_figures_plan.md` (Antigravity brain, conversation `eb205486`).

> [!IMPORTANT]
> **UPDATE 2026-10-19 21:00Z (from the plan owner). Read before doing anything.**
> 1. **Config-hash incident (fixed).** Adding `ConditioningConfig.pilot_subset` changed every config hash, so `csc-sweep --resume` started **re-training ~256 already-finished Wave-5 runs**. Separately, 30 genuinely missing E1 runs had failed on CUDA init.
>    - **Fix in `csc/configs/serialize.py`:** `HASH_TRANSPARENT_DEFAULTS` leaves a field out of the hash while it is at its default. **Any new optional config field must be added there with its default.**
>    - **Cleanup:** the 350 duplicate or failed run dirs were moved (not deleted) to `runs/_stale_hash/` by `scripts/paper/repair_hash_rename.py`.
>    - **Before launching new arms:** smoke-test that `config_hash` of an existing run's `config.json` still equals the hash in its directory name.
> 2. **`run_p0_queue.sh` is retired.** Use **`scripts/paper/run_p0_queue_v2.sh`** (already running, log in `logs/run_p0_queue_v2_*.log`).
>    - Training is limited to **GPUs 0–13**. GPUs 14–15 are reserved for data generation.
>    - Do **not** edit a queue script while it runs: bash reads scripts incrementally.
> 3. **E10 (new, highest priority): corrected strong-turbulence data.** E6 showed $r_0 \le \Delta x$ for $C_n^2 \ge 2.5\times10^{-8}$.
>    - **Regeneration:** `scripts/paper/regen_highres.py` regenerates those **6 levels** (2.5, 4.4, 6.0, 7.0, 7.5, 8.0 e-8) at $\Delta x = 0.05$ mm (1000² grid, PML 80, `sensor_pool` 20, i.e. the same 1 mm detector pixel), with the **same seed blocks**. Output goes to `data/v2/study50_pilots_hr/`.
>    - **Assembly:** it then builds `data/v2/study50_pilots_hrmix/manifest.json` (7 original + 6 regenerated levels; see `hrmix_notes.json`).
>    - **Queue v2 order:** E1 → E5 on the original data, then waits for the hrmix manifest, then runs **E10** (plain / same_real_global / same_real_spatial at the validation-best LR, tag `_10k_hrmix`), then **E2 and E3 on the hrmix data**. E4 stays on the original data, to match the warm-start runs.
>    - **Paper figures:** the main figures (hero, K, extrapolation) will be built from the `*_hrmix*` runs.
>    - **Memmap packs:** no `scripts/pack_memmap.py` step is needed for this study.
>      - Packs do not store pilot beams: `csc/data/pipeline.py` raises for `scope="same_realization"` with a pack. `configs/data/study50_pilots.py` sets `memmap_dir=None` for every arm, plain included.
>      - The loader memory-maps the HDF5 shards directly (`HDF5ShardSource._as_fast_view`). That fast path requires contiguous, uncompressed datasets.
>      - The regenerated shards were written with `--compress none` and have exactly the same layout as the originals (no chunks, same offsets; checked).
>      - **If packs are ever introduced for this study (e.g. for plain only), they must be rebuilt for `study50_pilots_hrmix`.** A pack is a cache of one shard list.
> 4. Do **not** overwrite `optics_letters/figures/hero/hero_data.json`; queue v2 reads its learning rates from it. `scripts/paper/plot_hero.py` (v3) writes `*_plot_data.json` instead. Please do not replace `plot_hero.py` with older copies (this happened once).

---

## 0. Ground rules (read first)

1. **Only the new study counts.**
   - Data: `data/v2/study50_pilots/manifest.json`.
   - Runs: `runs/pilot_study/`.
   - Everything from the old study500 / "13-shard" era is invalid (no shared turbulence, label leakage, wrong test normalization) and has been deleted.
2. **No hand-typed numbers.** Every number written to a doc must be read from `eval/*/results.h5` (key `scalars/lg15/res50_bin10/test/all_cn2/accuracy` and the `table` dataset for per-$C_n^2$ values) by a script committed to `scripts/paper/`.
   - Strong turbulence = the top 4 levels $\{6.0, 7.0, 7.5, 8.0\}\times10^{-8}$ (3,000 test samples).
3. **Selection on validation, never test.**
   - Choose LR, K, mechanism and so on with `summary.json["best_value"]` (best `val/accuracy`), averaged over seeds.
   - Report test numbers.
4. **N = 5 seeds (0–4) per cell.** Report mean ± *sample* std (`ddof=1`). Cells with fewer than 5 finished seeds must be flagged, not silently used.
5. **Schedule (identical for every run unless stated):**
   - 10,000 steps, `warmup_steps=500`, cosine decay, `grad_clip_norm=1.0`;
   - AdamW, wd 1e-4, batch 64, `per_image_zscore`.
6. **Do not delete** existing runs. Do not change `csc/` behavior for existing arms. New options must default to the current behavior.
7. **Commit after each experiment block**, one-line message. Update the status table in §9 of this file.

### Environment
```bash
cd /home/lzepedanunez_google_com/conditional_signal_classification
PY=/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python
SWEEP=/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/csc-sweep
EVAL=/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/csc-eval
CFG=configs/sweeps/pilot_hypothesis.py
MANIFEST=data/v2/study50_pilots/manifest.json
export CSC_PILOT_STEPS=10000 CSC_PILOT_WARMUP=500 CSC_PILOT_SEEDS=0,1,2,3,4
BB10=cnn,resnet,fno,convnext,shufflenet,mixer,vit,swin,funnel_vit,vmamba
```
- The sweep is configured through env vars read in `configs/sweeps/pilot_hypothesis.py` (`CSC_PILOT_*`, see lines ~477–560).
- Runs land in `runs/pilot_study/<scenario>_<norm><CSC_PILOT_TAG_SUFFIX>/<backbone>/<arm>/seed<s>/...`. `--resume` skips cells that already have a `DONE` file.
- One 10k run takes about 48 min on one GPU. Use `--gpus 0-15 --jobs-per-gpu 2`.

> [!WARNING]
> - `scripts/run_all_10k_sweeps.sh` calls `csc-sweep-eval`, **which does not exist** in the env. Use `csc-eval --run <dir> --manifest $MANIFEST --checkpoint best --name <eval_name> [--k K] --register $CFG` in a loop, or write a tiny parallel wrapper `scripts/paper/eval_many.py`.
> - The background runner was killed by a server restart. Check `pgrep -fa csc.launch.train` before launching anything.

### Validation-best learning rates (from-scratch, 10k, N=5)
These come from `optics_letters/figures/hero/hero_data.json`, written by `scripts/paper/plot_hero.py`. **Re-read that file rather than copying this table.**

| backbone | plain | same_cn2_spatial | same_real_global | same_real_spatial |
|---|---|---|---|---|
| cnn | 1e-2 | 1e-2 | 1e-3 | 5e-3 |
| resnet | 1e-2 | 1e-2 | 3e-3 | 5e-3 |
| convnext | 1e-2 | 5e-3 | 5e-3 | 5e-3 |
| shufflenet | 3e-3 | 3e-3 | 3e-3 | 5e-3 |
| fno | 3e-4 | 3e-4 | 3e-4 | 1e-3 |
| mixer | 5e-3 | 3e-3 | 3e-3 | 1e-3 |
| vit | 1e-3 | 3e-4 | 1e-3 | 3e-4 |
| swin | 1e-3 | 3e-4 | 1e-3 | 1e-3 |
| funnel_vit | 1e-3 | 3e-4 | 1e-3 | 3e-4 |
| vmamba | 3e-3 | 5e-3 | 3e-3 | 5e-3 |

Helper loop for "each backbone at its own best LR":
```bash
run_best_lr () {  # $1=arm  $2=tag-suffix-prefix  (extra env must be exported by caller)
  for bb in ${BB10//,/ }; do
    lr=$($PY -c "import json;d=json.load(open('optics_letters/figures/hero/hero_data.json'));print(d['$bb/$1']['lr'])")
    CSC_PILOT_LR=$lr CSC_PILOT_TAG_SUFFIX="${2}" CSC_PILOT_BACKBONES=$bb CSC_PILOT_ARMS=$1 \
      $SWEEP --sweep $CFG --manifest $MANIFEST --gpus 0-15 --jobs-per-gpu 2 --resume
  done
}
```

---

## 1. Priority P0: needed for the letter

### E1. Finish Wave 5 (mechanism and stage ablations, lr = 1e-3)
- **Status:** 32/50 runs per arm when last checked.
- **Purpose:** supplement figure on mechanisms (FiLM/AdaLN at all / first / mid / last stage, LoRA, BN-adapt, statistics-only global, xattn-RoPE and token-concat on ViT).
```bash
CSC_PILOT_LR=1e-3 CSC_PILOT_TAG_SUFFIX=_10k_lr1e-3 CSC_PILOT_BACKBONES=$BB10 \
CSC_PILOT_ARMS=same_cn2_global,same_cn2_spatial,same_real_lora,same_real_bn_adapt,same_real_global_first,same_real_global_mid,same_real_global_last \
  $SWEEP --sweep $CFG --manifest $MANIFEST --gpus 0-15 --jobs-per-gpu 2 --resume
CSC_PILOT_LR=1e-3 CSC_PILOT_TAG_SUFFIX=_10k_lr1e-3 CSC_PILOT_BACKBONES=vit \
CSC_PILOT_ARMS=same_real_xattn_rope,same_real_token_concat,same_cn2_xattn_rope \
  $SWEEP --sweep $CFG --manifest $MANIFEST --gpus 0-15 --jobs-per-gpu 2 --resume
```
- **Deliverable:** table (backbone × mechanism, overall and strong) plus a strip plot of strong accuracy per mechanism (one dot per backbone).

### E2. Number of pilots K (two complementary designs)
The paper needs **accuracy vs K ∈ {0, 1, 2, 3, 4}** for the two same-realization arms (`same_real_spatial` = concat and `same_real_global` = set encoder + FiLM/AdaLN), on all 10 backbones.

> [!IMPORTANT]
> **Pilot order caveat.** For `channel_concat` with K < 4, `csc/data/conditioning.py::_pilot_references` always takes the **first K pilots in fixed order** (LG₀,₁, then LG₁,₄, then LG₀,₋₆, then LG₁,₉). For the set-encoder arms with K < 4 it draws a *random* subset. So "K=1 concat" means "only the LG₀,₁ pilot". State this in every table and caption. E2c is the fix.

**E2a. Fixed-K models (main result).** Train one model per K, with K = `CSC_PILOT_K_MAX`.
- Each backbone runs at its validation-best LR for that arm (from the table above).
- 10 backbones × 2 arms × K∈{1,2,3} × 5 seeds = **300 runs**. K=4 already exists.
```bash
for K in 1 2 3; do
  export CSC_PILOT_K_MAX=$K CSC_PILOT_K_TRAIN=fixed
  run_best_lr same_real_spatial _10k_kfix${K}
  run_best_lr same_real_global  _10k_kfix${K}
done
unset CSC_PILOT_K_MAX
```
Before the full launch, check that `channel_concat` builds a stem with `1 + K` input channels when `k_max=K` (look at `csc/models/backbones/*` around `conditioning.mechanism == "channel_concat"`). Smoke-test one run with `CSC_PILOT_STEPS=50`.

**E2b. Variable-K model (Wave 6) evaluated at K = 0..4.**
- Train with `CSC_PILOT_K_TRAIN=uniform` at the validation-best LR: 10 × 2 arms × 5 seeds = **100 runs**. Optionally add `same_real_lora` and ViT `same_real_xattn_rope` as in the old Wave 6.
- Then evaluate every checkpoint with `csc-eval --k K --name best_k${K}` for K = 1..4.
- **K = 0** (a conditioned network with no pilots, all slots masked) has never been run. If `--k 0` is rejected (`_draw_k` raises on `limit < 1`), add an opt-in eval-only path that returns an all-zero mask, keeping training behavior unchanged. Then evaluate `--k 0 --name best_k0`.
```bash
export CSC_PILOT_K_TRAIN=uniform
run_best_lr same_real_spatial _10k_kuni
run_best_lr same_real_global  _10k_kuni
unset CSC_PILOT_K_TRAIN
for d in runs/pilot_study/all_per_image_zscore_10k_kuni/*/*/seed*/*/; do
  for K in 0 1 2 3 4; do $EVAL --run $d --manifest $MANIFEST --checkpoint best --name best_k$K --k $K --register $CFG --quiet; done
done
```

**E2c. Which single pilot matters (K = 1 identity), optional but cheap.**
- Add an opt-in config field `pilot_subset: tuple[int, ...] | None = None` (default `None` = current behavior) that selects specific pilot indices for both train and eval.
- Train concat and global with K=1 for each of the 4 pilots: 10 × 2 × 4 × 5 = 400 runs. **If GPU time is short, do only `resnet, vit, fno, vmamba`** (160 runs).
- Expectation to test: whether the high-|ℓ| LG₁,₉ pilot carries more channel information than LG₀,₁.

**Deliverable for E2:**
- Table: backbone × arm × K (overall and strong).
- Figure: accuracy vs K, one line per backbone (6 representative backbones; see §8) for concat and global, with K=0 = the plain baseline.

### E3. Extrapolation to unseen strong turbulence (Wave 7)
Train on the weak/moderate levels only and test on the held-out strongest levels (`CSC_PILOT_SCENARIO=extrap`; views in `_SCENARIO_VIEWS`; held-out set in `csc/cn2.py::HELDOUT_EXTRAP`). Use the validation-best LR per arm (selected on the `extrap` val view).
- To keep it affordable: run lr=1e-3 for all arms first (**250 runs**), then the best-LR runs for plain and concat only.
- **Check `HELDOUT_EXTRAP`.** It currently lists 3 levels (7.0, 7.5, 8.0e-8). The old 2k-step doc used 4 levels; state the actual set in the results.
```bash
CSC_PILOT_SCENARIO=extrap CSC_PILOT_LR=1e-3 CSC_PILOT_TAG_SUFFIX=_10k_lr1e-3 CSC_PILOT_BACKBONES=$BB10 \
CSC_PILOT_ARMS=plain,same_cn2_global,same_cn2_spatial,same_real_global,same_real_spatial \
  $SWEEP --sweep $CFG --manifest $MANIFEST --gpus 0-15 --jobs-per-gpu 2 --resume
```

### E4. 20k-step plain control (compute match for `warm_finetune`)
`warm_finetune` = 10k plain steps + 10k fine-tune steps (lr 1e-3), so it needs a plain baseline trained for 20k steps. Run plain for 20k steps (`CSC_PILOT_STEPS=20000`, `CSC_PILOT_WARMUP=1000`):
- **(a)** at lr = 1e-3, which matches the checkpoints `warm_*` started from;
- **(b)** at each backbone's validation-best plain LR.

That is 10 × 5 × 2 = **100 runs**, at roughly 1.6 h each.
```bash
export CSC_PILOT_STEPS=20000 CSC_PILOT_WARMUP=1000
CSC_PILOT_LR=1e-3 CSC_PILOT_TAG_SUFFIX=_20k_lr1e-3 CSC_PILOT_BACKBONES=$BB10 CSC_PILOT_ARMS=plain \
  $SWEEP --sweep $CFG --manifest $MANIFEST --gpus 0-15 --jobs-per-gpu 2 --resume
run_best_lr plain _20k_bestlr
export CSC_PILOT_STEPS=10000 CSC_PILOT_WARMUP=500
```
- **Deliverable:** for each backbone, a table of plain 10k / plain 20k / warm_frozen / warm_finetune / from-scratch concat and global.

### E5. Shuffled-pilot null test (evaluation only, no training)
- Evaluate the existing from-scratch 10k `same_real_spatial` and `same_real_global` checkpoints (best LR, 5 seeds, 10 backbones) with pilots **permuted across the batch**.
- `ConditioningConfig.scope="shuffled"` exists, but `csc/data/conditioning.py` says it is "applied by permuting an already-built batch at evaluation". Check whether `csc/launch/eval.py` / `csc/eval/evaluator.py` implements this. If not, add an opt-in `--shuffle-pilots` flag to `csc-eval` that permutes `cond` and `cond_mask` across the batch with a fixed seed.
- **Expected:** accuracy drops to about the plain level or below. **Deliverable:** one table row per backbone.

### E6. Validity of the turbulence simulation (CPU, before trusting the strong end)
Plain accuracy **rises** again from about 63 % at $4.4\times10^{-8}$ to about 74 % at $8\times10^{-8}$ on every backbone. This must be explained. Write `scripts/paper/turbulence_diagnostics.py`, which reads the test shards (`psi_symbol`, `psi_pilot` are complex fields at 50×50 after 10×10 binning). If needed, regenerate a handful of *unbinned* 500×500 fields with `csc-generate` using the same seeds. Compute per level:
- the scintillation index $\sigma_I^2 = \langle I^2\rangle/\langle I\rangle^2 - 1$ of a Gaussian (LG₀,₀) or LG₀,₁ beam, against the Rytov/Andrews strong-fluctuation prediction;
- the phase structure function $D_\phi(r)$ of one generated screen, against $6.88 (r/r_0)^{5/3}$ with von Kármán corrections;
- $r_0$, $r_0/\Delta x$, and the maximum adjacent-pixel phase difference per screen (the Nyquist criterion described in Supplement 1).

**Deliverables:**
- Table: $C_n^2$, $\sigma_R^2$, $r_0$, $r_0/\Delta x$, $\sigma_I^2$ (measured), $\sigma_I^2$ (theory).
- A short paragraph: is the strong end aliased or saturated?
- If aliased: propose a regeneration at `dx=5e-5` for the top 4 levels, but **do not regenerate without asking the owner**.

---

## 2. Priority P1: makes "pilots are useful" practical (needs new data)

### E7. Partial channel decorrelation ρ (most important new experiment)
- Add an opt-in generator option: pilots propagate through $\delta n_p = \rho\,\delta n + \sqrt{1-\rho^2}\,\delta n'$, where $\delta n'$ is an independent screen at the same $C_n^2$. Optionally add a frozen-flow lateral shift $\Delta x$ of the screens.
- Generate **test-only** shards for ρ ∈ {0, 0.25, 0.5, 0.75, 0.9, 0.95, 1}. Evaluate the existing concat and global models; no retraining at first.
- Then retrain concat at ρ ∈ {0.5, 0.9} on 4 backbones.
- **Deliverable:** accuracy vs ρ, which shows the channel coherence a pilot needs.

### E8. Photon budget / detector noise
- Evaluate (then train) with Poisson shot noise at {1e2, 3e2, 1e3, 3e3, 1e4} photons per frame plus Gaussian read noise (0.02).
- Include an **equal-total-photon** variant, where the K pilots take a share of the budget.
- Check the existing `CSC_PILOT_AUGMENT=detector` path first; it may already implement part of this.

### E9. Capacity / input-bandwidth control for plain (optional; the oracle is **out of scope**, do not run `oracle_cn2`)
- plain-large (about 3× parameters) for 4 backbones;
- plain fed the symbol frame repeated 1+K times (same input tensor size as concat).

---

## 3. Priority P2 (only if time remains)
- **E10. Pilot amortization:** M symbols share one pilot set.
- **E11. Data-size learning curve:** 50/100/200 realizations per level, plain vs concat, 4 backbones.
- **E12. `dataset_zscore` normalization ablation:** keeps the received power.

---

## 8. Figures to regenerate when results land
- `scripts/paper/plot_hero.py`: main-text hero (top-6 backbones by strong-turbulence gap) and supplement grids (`--backbones all`, `--metric xent`).
- New scripts to add under `scripts/paper/`, each reusing `select_curves()` from `plot_hero.py`: `plot_k_scaling.py` (E2), `plot_mechanisms.py` (E1), `plot_extrap.py` (E3), `table_warmstart.py` (E4), `table_null.py` (E5).
- Write every table as Markdown into `docs/PILOT_HYPOTHESIS_RESULTS.md` (new sections, marked "10k, N=5, val-selected") **and** as a LaTeX snippet into `optics_letters/figures/tables/*.tex`. Do not `\input` the snippets into the paper.

## 9. Status (keep updated)
| ID | Runs | Status | Commit |
|---|---|---|---|
| E1 Wave 5 | 515/515 runs completed (`lr=1e-3`, all 10 backbones + ViT `xattn_rope`/`token_concat`); `plot_mechanisms.py`, `table_mechanisms.tex`, `table_stages.tex`, and Section 12 of `PILOT_HYPOTHESIS_RESULTS.md` generated | ☑ | `7322de1` |
| E2a fixed K (`hrmix`) | 300/300 completed ($K=1$: 100/100 ☑; $K=2$: 100/100 ☑; $K=3$: 100/100 ☑; plus $K=0,4$ from E10 = 500/500 total cells ☑; `plot_k_scaling.py`, `k_scaling.pdf`, `table_k_fixed.tex`, and Section 13.1 of `PILOT_HYPOTHESIS_RESULTS.md` generated) | ☑ | `c7e111e` |
| E2b variable K + K=0 eval (`hrmix`) | 100/100 models trained & 500/500 evaluations across $K \in \{0,1,2,3,4\}$ completed ☑ (`k_scaling.pdf`, `table_k_variable.tex`, and Section 13.2 of `PILOT_HYPOTHESIS_RESULTS.md` generated) | ☑ | `c7e111e` |
| E2c pilot identity (`hrmix`) | 160/160 runs completed across all 4 LG modes $p \in \{0,1,2,3\}$ $\times$ 4 backbones $\times$ 2 arms $\times$ 5 seeds ☑ (`table_k_identity.tex` and Section 13.3 of `PILOT_HYPOTHESIS_RESULTS.md` generated) | ☑ | `c7e111e` |
| E3 extrapolation (`hrmix`) | 350/350 runs completed (250 at `lr=1e-3` + 100 at `best-LR`) ☑ (`plot_extrap.py`, `extrap.pdf`, `table_extrap.tex`, and Section 14 of `PILOT_HYPOTHESIS_RESULTS.md` generated) | ☑ | `c7e111e` |
| E4 20k plain | 100/100 runs completed (50 at `lr=1e-3` + 50 at `best-LR`) ☑ (`table_warmstart.py`, `table_warmstart.tex`, and Section 15 of `PILOT_HYPOTHESIS_RESULTS.md` generated) | ☑ | `8e8b37a` |
| E5 shuffled null | 100/100 best-LR checkpoint evals completed (`table_null.py`, `table_null.tex`, and Section 11 of `PILOT_HYPOTHESIS_RESULTS.md`) | ☑ | `038f910` |
| E6 turbulence diagnostics | CPU (`turbulence_diagnostics.py`, `turbulence_diagnostics.tex`, Section 10 of `PILOT_HYPOTHESIS_RESULTS.md`) | ☑ | `bd65d58` |
| E7 ρ sweep | **100% COMPLETE ☑:** 78/78 test shards ($\rho \in \{0, 0.25, 0.5, 0.75, 0.9, 0.95\}$) + 52/52 train/val shards ($\rho \in \{0.5, 0.9\}$) + 600/600 zero-shot evals + 80/80 retrained runs (`gen_e7_rho_data.py`, `eval_e7_e8.py`, `plot_e7_rho.py`, `rho_coherence.pdf`, `table_rho.tex`, Section 17 of `PILOT_HYPOTHESIS_RESULTS.md`, and Sec.~\ref{sec:rho} of `optics_letters/main_optics.tex`) | ☑ | |
| E8 photons | **E8a (1,250/1,250 zero-shot evals) + E8b (`plain` & `same_real_spatial` per-frame & equal-total 300/300 retrained runs) complete ☑** (`eval_e7_e8.py`, `plot_e8_photons.py`, `photon_budget.pdf`, `table_photons.tex`, Section 18 of `PILOT_HYPOTHESIS_RESULTS.md`, and Sec.~\ref{sec:photons} of `optics_letters/main_optics.tex`) | ☑ | |
| E9 capacity | ~40 | ☐ | |
| **E10 corrected strong-turbulence data** | **18/18 shards generated & `study50_pilots_hrmix/manifest.json` assembled ☑**; **150/150 runs completed ☑** (`plain`, `same_real_global`, `same_real_spatial`); `table_hrmix.py`, `table_hrmix.tex`, and Section 16 of `PILOT_HYPOTHESIS_RESULTS.md` generated | ☑ | `7322de1` |
| E11 same-$C_n^2$ global control at all LRs (optional, appendix) | ~250 | ☐ | |



