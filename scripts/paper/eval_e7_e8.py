#!/usr/bin/env python3
"""Fast parallel evaluation for Experiments E7a (rho decorrelation) and E8a (photon budget).

Loads each checkpoint in `runs/pilot_study/all_per_image_zscore_10k_hrmix` ONCE and evaluates:
  1. E7a (for conditioned arms `same_real_spatial`, `same_real_global`):
     - rho in {0, 0.25, 0.5, 0.75, 0.9, 0.95} against `data/v2/study50_pilots_hrmix_rho<rho>/manifest.json`
     - Writes `<run>/eval/best_rho<rho>/results.h5`
  2. E8a (for `plain`, `same_real_spatial`, `same_real_global`):
     - Per-frame photon budgets P in {1e2, 3e2, 1e3, 3e3, 1e4} + Gaussian read noise (0.02):
       Writes `<run>/eval/best_phot<P>/results.h5`
     - Equal-total-photon budgets P in {1e2, 3e2, 1e3, 3e3, 1e4} + Gaussian read noise (0.02),
       where K=4 pilots share the total photon budget with the symbol so each of the 1+K=5 frames
       receives P / (1 + K) = P / 5 photons:
       Writes `<run>/eval/best_eqphot<P>/results.h5`
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "configs"))

PY = sys.executable
HRMIX_MANIFEST = ROOT / "data" / "v2" / "study50_pilots_hrmix" / "manifest.json"
RUNS_HRMIX = ROOT / "runs" / "pilot_study" / "all_per_image_zscore_10k_hrmix"
RUNS_E8CLEAN_1E6 = ROOT / "runs" / "pilot_study" / "all_per_image_zscore_10k_hrmix_e8clean_phot1e6"

TEST_RHOS = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95)
PHOTON_TAGS = ("1e2", "3e2", "1e3", "3e3", "1e4")
PHOTON_TAGS_EQ_CLEAN = ("1e2", "3e2", "1e3", "3e3", "1e4", "1e6")
READ_SIGMA = 0.02


def rho_tag(rho: float) -> str:
  return f"{rho:g}"


def latest_finished_runs(arm_dir: Path) -> list[Path]:
  out = []
  if not arm_dir.exists():
    return out
  for seed_dir in sorted(arm_dir.glob("seed*")):
    cands = [
      p
      for p in seed_dir.iterdir()
      if (p / "DONE").exists()
      and (p / "eval" / "best" / "results.h5").exists()
      and (p / "summary.json").exists()
    ]
    if cands:
      out.append(max(cands, key=lambda p: p.stat().st_mtime))
  return out


def run_Needs_work(run_root: Path, mode: str) -> bool:
  is_cond = "/plain/" not in str(run_root)
  if mode in ("all", "e7") and is_cond:
    for r in TEST_RHOS:
      m_path = ROOT / "data" / "v2" / f"study50_pilots_hrmix_rho{rho_tag(r)}" / "manifest.json"
      if (
        m_path.exists()
        and not (run_root / "eval" / f"best_rho{rho_tag(r)}" / "results.h5").exists()
      ):
        return True
  if mode in ("all", "e8"):
    for p_tag in PHOTON_TAGS:
      if not (run_root / "eval" / f"best_phot{p_tag}" / "results.h5").exists():
        return True
      if is_cond and not (run_root / "eval" / f"best_eqphot{p_tag}" / "results.h5").exists():
        return True
  if mode == "e8_clean":
    for p_tag in PHOTON_TAGS:
      if not (run_root / "eval" / f"best_photclean{p_tag}" / "results.h5").exists():
        return True
    if is_cond:
      for p_tag in PHOTON_TAGS_EQ_CLEAN:
        if not (run_root / "eval" / f"best_eqphotclean{p_tag}" / "results.h5").exists():
          return True
  return False


SHM_CACHE_ROOT = Path("/dev/shm/csc_eval_cache")


def build_cache_worker(
  cache_tag: str, manifest_path: str, photons: float, read_sigma: float
) -> int:
  import numpy as np

  from csc.configs.data import AugmentConfig, DataConfig, NormaliseConfig
  from csc.configs.loader import replay_for_side_effects
  from csc.configs.model import ConditioningConfig
  from csc.data.manifest import DatasetManifest
  from csc.data.pipeline import build_pipeline
  from csc.data.registry import resolve_dataset

  out_dir = SHM_CACHE_ROOT / cache_tag
  if (out_dir / "DONE").exists():
    return 0
  out_dir.mkdir(parents=True, exist_ok=True)

  replay_for_side_effects([ROOT / "configs" / "sweeps" / "pilot_hypothesis.py"])
  manifest = DatasetManifest.load(manifest_path)
  all_name = "lg15/res50_bin20/test/all_cn2"
  all_shards = tuple(resolve_dataset(all_name, manifest))

  aug = AugmentConfig(
    roll_deg=(0.0, 0.0),
    rotate_deg=None,
    shift_px=(0.0, 0.0),
    crop_frac=None,
    shot_noise_photons=photons if photons > 0 else None,
    read_sigma=read_sigma if photons > 0 else 0.0,
  )
  data_cfg = DataConfig(
    dataset=all_name,
    observable="intensity",
    normalise=NormaliseConfig(kind="per_image_zscore"),
    augment=aug,
    eval_detector_noise=(photons > 0),
    workers=0,
    prefetch=0,
    device_prefetch=0,
    drop_remainder=False,
  )
  cond_cfg = ConditioningConfig(
    mechanism="channel_concat",
    scope="same_realization",
    k_max=4,
    k_train="fixed",
    k_eval=4,
  )
  pipeline = build_pipeline(
    data_cfg.for_eval(all_name),
    manifest=manifest,
    shards=all_shards,
    conditioning=cond_cfg,
    seed=0,
    batch_size=256,
    training=False,
    num_epochs=1,
  )

  keys = (
    "x",
    "y",
    "y_modes",
    "log_cn2",
    "cond",
    "cond_chars",
    "cond_mask",
    "cond_realization_ids",
    "shard_id",
    "realization_id",
  )
  chunks: dict[str, list[np.ndarray]] = {k: [] for k in keys}
  for batch in pipeline:
    for k in keys:
      chunks[k].append(np.asarray(getattr(batch, k)))

  for k in keys:
    np.save(out_dir / f"{k}.npy", np.concatenate(chunks[k], axis=0))
  (out_dir / "DONE").write_text("ok\n")
  print(f"  cached {cache_tag} in {out_dir}", flush=True)
  return 0


def ensure_shm_caches(mode: str) -> None:
  if mode in ("all", "e7"):
    from scripts.paper.gen_e7_rho_data import assemble_manifests

    assemble_manifests()
  tasks: list[tuple[str, str, float, float]] = []
  if mode in ("all", "e7"):
    for r in TEST_RHOS:
      m_path = ROOT / "data" / "v2" / f"study50_pilots_hrmix_rho{rho_tag(r)}" / "manifest.json"
      if m_path.exists():
        tag = f"rho_{rho_tag(r)}"
        if not (SHM_CACHE_ROOT / tag / "DONE").exists():
          tasks.append((tag, str(m_path), 0.0, 0.0))
  if mode in ("all", "e8"):
    eff_photons = sorted({float(p) for p in PHOTON_TAGS} | {float(p) / 5.0 for p in PHOTON_TAGS})
    for p_val in eff_photons:
      tag = f"phot_{p_val:g}"
      if not (SHM_CACHE_ROOT / tag / "DONE").exists():
        tasks.append((tag, str(HRMIX_MANIFEST), p_val, READ_SIGMA))
  if mode == "e8_clean":
    eff_photons = sorted(
      {float(p) for p in PHOTON_TAGS} | {float(p) / 5.0 for p in PHOTON_TAGS_EQ_CLEAN}
    )
    for p_val in eff_photons:
      tag = f"photclean_{p_val:g}"
      if not (SHM_CACHE_ROOT / tag / "DONE").exists():
        tasks.append((tag, str(HRMIX_MANIFEST), p_val, 0.0))

  if not tasks:
    return
  print(f"Building {len(tasks)} evaluation caches in {SHM_CACHE_ROOT} in parallel...", flush=True)
  procs = []
  for tag, m_path, p_val, r_sig in tasks:
    cmd = [
      PY,
      str(Path(__file__).resolve()),
      "--build-cache",
      tag,
      "--cache-manifest",
      m_path,
      "--cache-photons",
      repr(p_val),
      "--cache-read-sigma",
      repr(r_sig),
    ]
    procs.append((tag, subprocess.Popen(cmd, cwd=ROOT)))
  for tag, p in procs:
    if p.wait() != 0:
      raise RuntimeError(f"Failed building cache {tag}")


def evaluate_checkpoint_fast(
  config,
  model,
  *,
  manifest,
  cache_tag: str,
  output_dir: Path,
  attrs: dict,
) -> None:
  """Evaluate `all_cn2` from `/dev/shm` cache once and slice per-Cn2 datasets by `shard_id`."""
  import jax
  import numpy as np

  from csc.alphabet import class_labels
  from csc.data.registry import resolve_dataset
  from csc.eval.evaluator import _aggregate, score_predictions
  from csc.eval.metrics.classification import row_normalise
  from csc.eval.predict import Predictions
  from csc.eval.writer import ResultsWriter
  from csc.models.protocol import Batch
  from csc.train.steps import predict_step

  names = config.eval.datasets
  resolved_shards = {name: tuple(resolve_dataset(name, manifest)) for name in names}
  all_name = next(n for n, s in resolved_shards.items() if len(s) > 1)
  all_shards = resolved_shards[all_name]
  path_to_sid = {s.path: idx for idx, s in enumerate(all_shards)}

  cdir = SHM_CACHE_ROOT / cache_tag
  x_all = np.load(cdir / "x.npy", mmap_mode="r")
  y_all = np.load(cdir / "y.npy", mmap_mode="r")
  ym_all = np.load(cdir / "y_modes.npy", mmap_mode="r")
  lcn2_all = np.load(cdir / "log_cn2.npy", mmap_mode="r")
  sid_all = np.load(cdir / "shard_id.npy", mmap_mode="r")
  rid_all = np.load(cdir / "realization_id.npy", mmap_mode="r")

  is_cond = config.model.requires_conditioning
  if is_cond:
    cond_all = np.load(cdir / "cond.npy", mmap_mode="r")
    cchars_all = np.load(cdir / "cond_chars.npy", mmap_mode="r")
    cmask_all = np.load(cdir / "cond_mask.npy", mmap_mode="r")
    crids_all = np.load(cdir / "cond_realization_ids.npy", mmap_mode="r")

  n_total = x_all.shape[0]
  bs = 256
  logits_chunks = []
  cn2_pred_chunks = []
  for start in range(0, n_total, bs):
    end = min(start + bs, n_total)
    batch = Batch(
      x=np.asarray(x_all[start:end]),
      y=np.asarray(y_all[start:end]),
      y_modes=np.asarray(ym_all[start:end]),
      log_cn2=np.asarray(lcn2_all[start:end]),
      cond=np.asarray(cond_all[start:end]) if is_cond else None,
      cond_chars=np.asarray(cchars_all[start:end]) if is_cond else None,
      cond_mask=np.asarray(cmask_all[start:end]) if is_cond else None,
      cond_realization_ids=np.asarray(crids_all[start:end]) if is_cond else None,
      shard_id=np.asarray(sid_all[start:end]),
      realization_id=np.asarray(rid_all[start:end]),
    )
    out = predict_step(model, batch)
    logits_chunks.append(np.asarray(jax.device_get(out.logits), dtype=np.float32))
    if out.cn2_pred is not None:
      cn2_pred_chunks.append(np.asarray(jax.device_get(out.cn2_pred), dtype=np.float32))

  all_preds = Predictions(
    logits=np.concatenate(logits_chunks, axis=0),
    targets=np.asarray(y_all, dtype=np.int32),
    target_modes=np.asarray(ym_all, dtype=np.int8),
    log_cn2=np.asarray(lcn2_all, dtype=np.float32),
    shard_id=np.asarray(sid_all, dtype=np.int32),
    realization_id=np.asarray(rid_all, dtype=np.int32),
    cn2_pred=np.concatenate(cn2_pred_chunks, axis=0) if cn2_pred_chunks else None,
  )

  by_dataset = {all_name: all_preds}
  for name, shards in resolved_shards.items():
    if name == all_name:
      continue
    sid = path_to_sid[shards[0].path]
    by_dataset[name] = all_preds.subset(all_preds.shard_id == sid)

  num_classes = config.model.num_classes
  num_modes = config.model.num_modes
  scored = {}
  cn2_by_dataset = {}
  sample_counts = {}
  shard_counts = {}
  for name, shards in resolved_shards.items():
    preds = by_dataset[name]
    scored[name] = score_predictions(
      preds,
      num_classes=num_classes,
      num_modes=num_modes,
      bootstrap=0,
      bootstrap_seed=config.eval.bootstrap_seed,
    )
    levels = np.array([shard.cn2 for shard in shards], dtype=np.float64)
    weights = np.array(
      [shard.n_realizations * shard.num_classes for shard in shards], dtype=np.float64
    )
    cn2_by_dataset[name] = float(np.exp(np.average(np.log(levels), weights=weights)))
    sample_counts[name] = len(preds)
    shard_counts[name] = len(shards)

  evaluated_names = list(scored.keys())
  aggregate = _aggregate(scored, cn2_by_dataset, shard_counts)
  results_path = output_dir / "results.h5"
  with ResultsWriter(results_path, attrs=attrs) as writer:
    writer.write_meta(
      class_labels=class_labels(num_modes),
      mode_pl=np.array([[0, 1], [1, 4], [0, -6], [1, 9]][:num_modes]),
      dataset_names=evaluated_names,
      cn2=np.array([cn2_by_dataset[n] for n in evaluated_names]),
      n_samples=np.array([sample_counts[n] for n in evaluated_names]),
    )
    for name in evaluated_names:
      entry = scored[name]
      writer.write_scalars(name, cn2_by_dataset[name], entry["scalars"])
      writer.write_per_class(name, entry["per_class"])
      writer.write_per_mode(name, entry["per_mode"])
      writer.write_confusion(name, entry["confusion"], row_normalise(entry["confusion"]))
      writer.write_curve("reliability", name, entry["reliability"])
      writer.write_curve("risk_coverage", name, entry["risk_coverage"])
      writer.write_curve("error_hamming", name, entry["error_hamming"])
    writer.write_aggregate(aggregate)


def evaluate_arm_dir(arm_dir: Path, mode: str) -> int:
  arm_dir = arm_dir.resolve()
  os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
  import jax

  cache_dir = Path.home() / ".cache" / "jax_nv_cache"
  with contextlib.suppress(Exception):
    cache_dir.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(cache_dir))

  from flax import nnx

  from csc.configs.loader import replay_for_side_effects
  from csc.configs.serialize import read_json
  from csc.data.manifest import DatasetManifest
  from csc.models.build import build_model, parameter_count
  from csc.train.checkpoint import CheckpointManager

  runs = [r for r in latest_finished_runs(arm_dir) if run_Needs_work(r, mode)]
  if not runs:
    return 0

  replay_for_side_effects([ROOT / "configs" / "sweeps" / "pilot_hypothesis.py"])
  first_cfg = read_json(runs[0] / "config.json")
  model = build_model(first_cfg.model, rngs=nnx.Rngs(0))
  n_params = parameter_count(model)
  is_cond = first_cfg.model.requires_conditioning
  k_max = first_cfg.model.conditioning.k_max if is_cond else 0

  manifest_hr = DatasetManifest.load(HRMIX_MANIFEST) if mode in ("all", "e8", "e8_clean") else None
  manifests_rho = {}
  if mode in ("all", "e7") and is_cond:
    for r in TEST_RHOS:
      m_path = ROOT / "data" / "v2" / f"study50_pilots_hrmix_rho{rho_tag(r)}" / "manifest.json"
      if m_path.exists():
        manifests_rho[r] = DatasetManifest.load(m_path)

  for run_root in runs:
    base_cfg = read_json(run_root / "config.json")
    base_cfg = dataclasses.replace(
      base_cfg,
      eval=dataclasses.replace(base_cfg.eval, bootstrap=0, save_predictions=False),
    )
    manager = CheckpointManager(run_root / "checkpoints")
    ckpt_name = "best" if (run_root / "checkpoints" / "best").exists() else "final"
    record = manager.restore_named(model, ckpt_name)
    step = int(record.get("step", -1))
    model.eval()

    base_attrs = {
      "run_id": run_root.name,
      "experiment": base_cfg.name,
      "config_hash": base_cfg.config_hash,
      "model": base_cfg.model.name,
      "head": base_cfg.model.head.kind,
      "conditioning": base_cfg.model.conditioning.mechanism,
      "scope": base_cfg.model.conditioning.scope if is_cond else "-",
      "k_max": k_max,
      "eval_k": k_max,
      "seed": base_cfg.train.seed,
      "n_params": n_params,
      "checkpoint": ckpt_name,
      "checkpoint_step": step,
    }

    # 1. E7a: rho sweep
    if mode in ("all", "e7") and is_cond:
      for r, manifest_r in manifests_rho.items():
        sub = f"best_rho{rho_tag(r)}"
        out_dir = run_root / "eval" / sub
        if (out_dir / "results.h5").exists():
          continue
        out_dir.mkdir(parents=True, exist_ok=True)
        evaluate_checkpoint_fast(
          base_cfg,
          model,
          manifest=manifest_r,
          cache_tag=f"rho_{rho_tag(r)}",
          output_dir=out_dir,
          attrs={**base_attrs, "pilot_rho": float(r)},
        )
        print(f"  wrote {out_dir.relative_to(ROOT)}/results.h5", flush=True)

    # 2. E8a: photon budget sweep (per-frame and equal-total-photon)
    if mode in ("all", "e8") and manifest_hr is not None:
      for p_tag in PHOTON_TAGS:
        p_val = float(p_tag)
        # (a) Equal per-frame photons
        sub_pf = f"best_phot{p_tag}"
        out_pf = run_root / "eval" / sub_pf
        if not (out_pf / "results.h5").exists():
          out_pf.mkdir(parents=True, exist_ok=True)
          evaluate_checkpoint_fast(
            base_cfg,
            model,
            manifest=manifest_hr,
            cache_tag=f"phot_{p_val:g}",
            output_dir=out_pf,
            attrs={
              **base_attrs,
              "shot_noise_photons": p_val,
              "read_sigma": READ_SIGMA,
              "equal_total_photons": 0,
            },
          )
          print(f"  wrote {out_pf.relative_to(ROOT)}/results.h5", flush=True)

        # (b) Equal total photons (each of the 1+K frames gets P / (1+K) photons)
        if is_cond:
          sub_eq = f"best_eqphot{p_tag}"
          out_eq = run_root / "eval" / sub_eq
          if not (out_eq / "results.h5").exists():
            out_eq.mkdir(parents=True, exist_ok=True)
            eff_p = p_val / (1.0 + k_max)
            evaluate_checkpoint_fast(
              base_cfg,
              model,
              manifest=manifest_hr,
              cache_tag=f"phot_{eff_p:g}",
              output_dir=out_eq,
              attrs={
                **base_attrs,
                "shot_noise_photons": eff_p,
                "total_photons": p_val,
                "read_sigma": READ_SIGMA,
                "equal_total_photons": 1,
              },
            )
            print(f"  wrote {out_eq.relative_to(ROOT)}/results.h5", flush=True)

    # 3. E8_clean: pure Poisson shot-noise (read_sigma=0.0) protocol-matched zero-shot sweep
    if mode == "e8_clean" and manifest_hr is not None:
      for p_tag in PHOTON_TAGS:
        p_val = float(p_tag)
        sub_pf = f"best_photclean{p_tag}"
        out_pf = run_root / "eval" / sub_pf
        if not (out_pf / "results.h5").exists():
          out_pf.mkdir(parents=True, exist_ok=True)
          evaluate_checkpoint_fast(
            base_cfg,
            model,
            manifest=manifest_hr,
            cache_tag=f"photclean_{p_val:g}",
            output_dir=out_pf,
            attrs={
              **base_attrs,
              "shot_noise_photons": p_val,
              "read_sigma": 0.0,
              "equal_total_photons": 0,
            },
          )
          print(f"  wrote {out_pf.relative_to(ROOT)}/results.h5", flush=True)

      if is_cond:
        for p_tag in PHOTON_TAGS_EQ_CLEAN:
          p_val = float(p_tag)
          sub_eq = f"best_eqphotclean{p_tag}"
          out_eq = run_root / "eval" / sub_eq
          if not (out_eq / "results.h5").exists():
            out_eq.mkdir(parents=True, exist_ok=True)
            eff_p = p_val / (1.0 + k_max)
            evaluate_checkpoint_fast(
              base_cfg,
              model,
              manifest=manifest_hr,
              cache_tag=f"photclean_{eff_p:g}",
              output_dir=out_eq,
              attrs={
                **base_attrs,
                "shot_noise_photons": eff_p,
                "total_photons": p_val,
                "read_sigma": 0.0,
                "equal_total_photons": 1,
              },
            )
            print(f"  wrote {out_eq.relative_to(ROOT)}/results.h5", flush=True)

  return 0


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--gpus", default=",".join(str(i) for i in range(16)))
  ap.add_argument("--jobs-per-gpu", type=int, default=1)
  ap.add_argument("--mode", choices=("all", "e7", "e8", "e8_clean"), default="all")
  ap.add_argument("--worker-arm-dir", default="")
  ap.add_argument("--build-cache", default="")
  ap.add_argument("--cache-manifest", default="")
  ap.add_argument("--cache-photons", type=float, default=0.0)
  ap.add_argument("--cache-read-sigma", type=float, default=0.0)
  args = ap.parse_args()

  if args.build_cache:
    return build_cache_worker(
      args.build_cache,
      args.cache_manifest,
      args.cache_photons,
      args.cache_read_sigma,
    )

  if args.worker_arm_dir:
    return evaluate_arm_dir(Path(args.worker_arm_dir), args.mode)

  todo: list[Path] = []
  runs_root = RUNS_E8CLEAN_1E6 if args.mode == "e8_clean" else RUNS_HRMIX
  for bb_dir in sorted(runs_root.iterdir()):
    if not bb_dir.is_dir():
      continue
    for arm in ("plain", "same_real_global", "same_real_spatial"):
      arm_dir = bb_dir / arm
      if any(run_Needs_work(r, args.mode) for r in latest_finished_runs(arm_dir)):
        todo.append(arm_dir)

  if not todo:
    print(f"All evaluations already complete (mode={args.mode}).", flush=True)
    return 0

  ensure_shm_caches(args.mode)

  gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
  slots = [(g, s) for g in gpus for s in range(args.jobs_per_gpu)]
  print(
    f"Evaluating {len(todo)} (backbone, arm) groups (mode={args.mode}) across {len(slots)} GPU slots",
    flush=True,
  )

  log_dir = ROOT / "logs" / "eval_e7_e8"
  log_dir.mkdir(parents=True, exist_ok=True)
  running: dict[tuple[str, int], tuple[subprocess.Popen, Path, float]] = {}
  done = 0
  total = len(todo)
  rc_all = 0

  while todo or running:
    for slot in slots:
      if slot not in running and todo:
        arm_dir = todo.pop(0)
        gpu, _ = slot
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, XLA_PYTHON_CLIENT_PREALLOCATE="false")
        cmd = [
          PY,
          str(Path(__file__).resolve()),
          "--worker-arm-dir",
          str(arm_dir),
          "--mode",
          args.mode,
        ]
        tag = f"{arm_dir.parent.name}_{arm_dir.name}"
        log_f = open(log_dir / f"{tag}.log", "w")
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, cwd=ROOT)
        running[slot] = (proc, arm_dir, time.time())
    time.sleep(2)
    for slot, (proc, arm_dir, t0) in list(running.items()):
      if proc.poll() is not None:
        done += 1
        dt = time.time() - t0
        tag = f"{arm_dir.parent.name}/{arm_dir.name}"
        if proc.returncode == 0:
          print(f"[{done:>2}/{total}] ok   {tag:<32s} gpu={slot[0]} ({dt:.1f}s)", flush=True)
        else:
          print(
            f"[{done:>2}/{total}] FAIL {tag:<32s} gpu={slot[0]} rc={proc.returncode} ({dt:.1f}s)",
            flush=True,
          )
          rc_all = 1
        del running[slot]

  return rc_all


if __name__ == "__main__":
  raise SystemExit(main())
