#!/usr/bin/env python3
"""Plan and execute targeted re-runs for every `(backbone, arm)` whose validation-best LR
changed in `optics_letters/figures/hrmix_lr_sweep.json`.

Usage:
  # 1. Dry-run: print exact archive & re-run plan and job counts
  python scripts/paper/rerun_changed_lrs.py --dry-run

  # 2. Execute: archive superseded runs, update best_lrs.json, run all needed training + evals
  python scripts/paper/rerun_changed_lrs.py --execute --gpus 0-15 --jobs-per-gpu 3
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "pilot_study"
ARCHIVE_ROOT = RUNS / "_archived_legacy_lr"
SWEEP_JSON = ROOT / "optics_letters" / "figures" / "hrmix_lr_sweep.json"
BEST_LRS_PATH = ROOT / "configs" / "sweeps" / "best_lrs.json"

PY = "/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python"
SWEEP_BIN = "/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/csc-sweep"
CFG = str(ROOT / "configs" / "sweeps" / "pilot_hypothesis.py")
MANIFEST_HR = str(ROOT / "data" / "v2" / "study50_pilots_hrmix" / "manifest.json")

LR_GRID = ("1e-4", "3e-4", "1e-3", "3e-3", "5e-3", "1e-2")
BB4 = {"resnet", "vit", "fno", "vmamba"}
E8_BESTLR_BB = {"resnet", "vit", "fno"}  # vmamba uses fixed 1e-3 in e8_clean


def _neighbors(lr_str: str) -> list[str]:
  idx = LR_GRID.index(lr_str)
  lo = max(0, idx - 1)
  hi = min(len(LR_GRID) - 1, idx + 1)
  return list(LR_GRID[lo : hi + 1])


def _archive_arm_dir(rel_dir: Path, dry_run: bool) -> None:
  src = RUNS / rel_dir
  if not src.exists():
    return
  dst = ARCHIVE_ROOT / rel_dir
  if dry_run:
    print(f"  [DRY-RUN archive] {src.relative_to(ROOT)} -> {dst.relative_to(ROOT)}")
    return
  dst.parent.mkdir(parents=True, exist_ok=True)
  if dst.exists():
    shutil.rmtree(dst)
  shutil.move(str(src), str(dst))
  print(f"  [archived] {src.relative_to(ROOT)} -> {dst.relative_to(ROOT)}", flush=True)


def _run_sweep_block(
  env_overrides: dict[str, str],
  manifest: str,
  gpus: str,
  jobs_per_gpu: int,
  label: str,
  dry_run: bool,
) -> None:
  if dry_run:
    print(f"  [DRY-RUN sweep] {label} | manifest={Path(manifest).parent.name} | env={env_overrides}")
    return
  print(f"\n=== Running sweep: {label} ===", flush=True)
  env = dict(os.environ)
  env.pop("CSC_PILOT_MULTI_QUEUE", None)
  env.update(
    {
      "CSC_PILOT_STEPS": "10000",
      "CSC_PILOT_WARMUP": "500",
      "CSC_PILOT_SEEDS": "0,1,2,3,4",
      "CSC_PILOT_SCENARIO": "all",
      "CSC_PILOT_K_MAX": "4",
      "CSC_PILOT_K_TRAIN": "fixed",
      "CSC_PILOT_LR": "best",
      "CSC_PILOT_SUBSET": "",
      "CSC_PILOT_SUBSETS": "",
      "CSC_PILOT_PHOTONS": "",
      "CSC_PILOT_EQUAL_PHOTONS": "0",
      "CSC_PILOT_READ_SIGMA": "0.02",
      "CSC_PILOT_WARMSTART_ROOT": "",
      "CSC_PILOT_FREEZE_BACKBONE": "0",
      "CSC_PILOT_SIZE": "base",
    }
  )
  env.update(env_overrides)
  cmd = [
    SWEEP_BIN,
    "--sweep",
    CFG,
    "--manifest",
    manifest,
    "--gpus",
    gpus,
    "--jobs-per-gpu",
    str(jobs_per_gpu),
    "--resume",
  ]
  subprocess.run(cmd, env=env, cwd=ROOT, check=True)


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--dry-run", action="store_true")
  ap.add_argument("--execute", action="store_true")
  ap.add_argument("--gpus", default="0-15")
  ap.add_argument("--jobs-per-gpu", type=int, default=3)
  args = ap.parse_args()

  if not args.dry_run and not args.execute:
    ap.error("Specify either --dry-run or --execute")
  dry_run = not args.execute

  payload = json.loads(SWEEP_JSON.read_text())
  changed = payload["changed"]
  print(f"Loaded {SWEEP_JSON}: {len(changed)} changed (backbone, arm) pairs.")
  if not changed:
    print("Zero LRs changed -- no re-runs needed!")
    return 0

  changed_plain = [c for c in changed if c["arm"] == "plain"]
  changed_spatial = [c for c in changed if c["arm"] == "same_real_spatial"]
  changed_global = [c for c in changed if c["arm"] == "same_real_global"]
  changed_cond = changed_spatial + changed_global

  # Estimate job count
  est_jobs = 0
  est_jobs += 5 * len(changed)  # core 10k
  est_jobs += 5 * len(changed_plain)  # 20k plain
  est_jobs += 20 * len(changed_plain)  # warm_frozen + warm_finetune (2 arms x 5 seeds x 2 regimes)
  est_jobs += 5 * (len(changed_plain) + len(changed_spatial))  # extrap bestlr
  # capacity missing neighbor LRs
  cap_missing: list[tuple[str, str]] = []
  for c in changed_plain:
    bb = c["backbone"]
    for lr_n in _neighbors(c["new_lr"]):
      d = RUNS / f"all_per_image_zscore_10k_hrmix_large_lr{lr_n}" / bb / "plain"
      n_done = len(list(d.glob("seed*/*/DONE"))) if d.exists() else 0
      if n_done < 5:
        cap_missing.append((bb, lr_n))
  est_jobs += 5 * len(cap_missing)
  # K-scaling
  est_jobs += 20 * len(changed_cond)  # kfix1,2,3 + kuni
  est_jobs += 20 * sum(1 for c in changed_cond if c["backbone"] in BB4)  # k1_p0..3
  # Partial rho retraining
  est_jobs += 15 * sum(1 for c in changed_cond if c["backbone"] in BB4)  # rho0,0.5,0.9
  # Clean E8
  e8_plain = [c for c in changed_plain if c["backbone"] in E8_BESTLR_BB]
  e8_spatial = [c for c in changed_spatial if c["backbone"] in E8_BESTLR_BB]
  e8_global = [c for c in changed_global if c["backbone"] in E8_BESTLR_BB]
  est_jobs += 30 * len(e8_plain) + 60 * len(e8_spatial) + 5 * len(e8_global)

  print(f"Estimated total targeted training re-runs: {est_jobs}")
  print(f"  changed plain   ({len(changed_plain)}): {[c['backbone'] for c in changed_plain]}")
  print(f"  changed spatial ({len(changed_spatial)}): {[c['backbone'] for c in changed_spatial]}")
  print(f"  changed global  ({len(changed_global)}): {[c['backbone'] for c in changed_global]}")
  print(f"  capacity missing neighbor LRs: {cap_missing}")

  # Step 0: Apply updated best_lrs.json idempotently directly from hrmix_lr_sweep.json
  new_lrs = {k: str(v["best_lr"]) for k, v in payload["results"].items()}
  if not dry_run:
    BEST_LRS_PATH.write_text(json.dumps(new_lrs, indent=2) + "\n")
    print(f"Updated {BEST_LRS_PATH} from {SWEEP_JSON} ({len(new_lrs)} entries)", flush=True)
  else:
    print(f"  [DRY-RUN] Would update {BEST_LRS_PATH} from {SWEEP_JSON} ({len(new_lrs)} entries)")

  # Step 1: Archive superseded directories cleanly
  print("\n--- Archiving superseded run directories ---")
  for c in changed:
    bb, arm = c["backbone"], c["arm"]
    _archive_arm_dir(Path("all_per_image_zscore_10k_hrmix") / bb / arm, dry_run)
    if arm == "plain":
      _archive_arm_dir(Path("all_per_image_zscore_20k_hrmix_bestlr") / bb / "plain", dry_run)
      for wtag in ("all_per_image_zscore_10k_hrmix_warm_frozen", "all_per_image_zscore_10k_hrmix_warm_finetune"):
        for warm_arm in ("same_real_global", "same_real_spatial"):
          _archive_arm_dir(Path(wtag) / bb / warm_arm, dry_run)
      _archive_arm_dir(Path("extrap_per_image_zscore_10k_hrmix_bestlr") / bb / "plain", dry_run)
      if bb in E8_BESTLR_BB:
        for p in ("1e2", "3e2", "1e3", "3e3", "1e4", "1e6"):
          _archive_arm_dir(Path(f"all_per_image_zscore_10k_hrmix_e8clean_phot{p}") / bb / "plain", dry_run)
    else:
      for ktag in (
        "all_per_image_zscore_10k_hrmix_kfix1",
        "all_per_image_zscore_10k_hrmix_kfix2",
        "all_per_image_zscore_10k_hrmix_kfix3",
        "all_per_image_zscore_10k_hrmix_kuni",
      ):
        _archive_arm_dir(Path(ktag) / bb / arm, dry_run)
      if bb in BB4:
        for pidx in (0, 1, 2, 3):
          _archive_arm_dir(Path(f"all_per_image_zscore_10k_hrmix_k1_p{pidx}") / bb / arm, dry_run)
        for rtag in ("rho0", "rho0.5", "rho0.9"):
          _archive_arm_dir(Path(f"all_per_image_zscore_10k_hrmix_{rtag}") / bb / arm, dry_run)
      if arm == "same_real_spatial":
        _archive_arm_dir(Path("extrap_per_image_zscore_10k_hrmix_bestlr") / bb / arm, dry_run)
        if bb in E8_BESTLR_BB:
          for p in ("1e2", "3e2", "1e3", "3e3", "1e4", "1e6"):
            _archive_arm_dir(Path(f"all_per_image_zscore_10k_hrmix_e8clean_phot{p}") / bb / arm, dry_run)
            _archive_arm_dir(Path(f"all_per_image_zscore_10k_hrmix_e8clean_eqphot{p}") / bb / arm, dry_run)
      elif arm == "same_real_global" and bb in E8_BESTLR_BB:
        _archive_arm_dir(Path("all_per_image_zscore_10k_hrmix_e8clean_phot1e6") / bb / arm, dry_run)

  # Step 2: Packed Wave 1 — Core 10k (60 jobs in 1 queue so warm-start gets new plain ckpts)
  print("\n--- Launching packed Wave 1: Core 10k ---", flush=True)
  if dry_run:
    print("  [DRY-RUN wave1] CSC_PILOT_MULTI_QUEUE=hrmix_rerun_core")
  else:
    env = dict(os.environ, CSC_PILOT_MULTI_QUEUE="hrmix_rerun_core")
    subprocess.run(
      [
        SWEEP_BIN,
        "--sweep",
        CFG,
        "--manifest",
        MANIFEST_HR,
        "--gpus",
        args.gpus,
        "--jobs-per-gpu",
        str(args.jobs_per_gpu),
        "--resume",
      ],
      env=env,
      cwd=ROOT,
      check=True,
    )

  # Step 3: Packed Wave 2 — All downstream hrmix-manifest sweeps in ONE saturated 48-slot queue
  print("\n--- Launching packed Wave 2: All downstream hrmix sweeps ---", flush=True)
  if dry_run:
    print("  [DRY-RUN wave2] CSC_PILOT_MULTI_QUEUE=hrmix_rerun_downstream")
  else:
    env = dict(os.environ, CSC_PILOT_MULTI_QUEUE="hrmix_rerun_downstream")
    subprocess.run(
      [
        SWEEP_BIN,
        "--sweep",
        CFG,
        "--manifest",
        MANIFEST_HR,
        "--gpus",
        args.gpus,
        "--jobs-per-gpu",
        str(args.jobs_per_gpu),
        "--resume",
      ],
      env=env,
      cwd=ROOT,
      check=True,
    )

  # Step 4: Packed Wave 3 — Retrained rho={0, 0.5, 0.9} in parallel across 3 GPU slices
  rho_specs: list[tuple[str, str, list[tuple[str, str]]]] = []
  rho_groups = [("0", "0-4"), ("0.5", "5-9"), ("0.9", "10-15")]
  for rtag, gpu_slice in rho_groups:
    pairs = [
      (arm_name, ",".join(c["backbone"] for c in subset if c["backbone"] in BB4))
      for arm_name, subset in (("same_real_global", changed_global), ("same_real_spatial", changed_spatial))
    ]
    pairs = [(a, b) for a, b in pairs if b]
    if pairs:
      rho_specs.append((rtag, gpu_slice, pairs))

  if rho_specs:
    print("\n--- Launching packed Wave 3: Retrained rho={0, 0.5, 0.9} in parallel ---", flush=True)
    if dry_run:
      for rtag, gpu_slice, pairs in rho_specs:
        print(f"  [DRY-RUN wave3] rho={rtag} on gpus={gpu_slice}: {pairs}")
    else:
      procs: list[tuple[str, subprocess.Popen]] = []
      log_dir = ROOT / "logs"
      log_dir.mkdir(parents=True, exist_ok=True)
      for rtag, gpu_slice, pairs in rho_specs:
        # Run each arm sequentially inside this rho slice while all 3 rho slices run concurrently
        shell_parts = []
        manifest_r = str(ROOT / "data" / "v2" / f"study50_pilots_hrmix_rho{rtag}" / "manifest.json")
        for arm_name, bbs4 in pairs:
          shell_parts.append(
            f"CSC_PILOT_MULTI_QUEUE= CSC_PILOT_STEPS=10000 CSC_PILOT_WARMUP=500 "
            f"CSC_PILOT_SEEDS=0,1,2,3,4 CSC_PILOT_SCENARIO=all CSC_PILOT_K_MAX=4 "
            f"CSC_PILOT_K_TRAIN=fixed CSC_PILOT_LR=best CSC_PILOT_SIZE=base "
            f"CSC_PILOT_TAG_SUFFIX=_10k_hrmix_rho{rtag} "
            f"CSC_PILOT_BACKBONES={bbs4} CSC_PILOT_ARMS={arm_name} "
            f"{SWEEP_BIN} --sweep {CFG} --manifest {manifest_r} "
            f"--gpus {gpu_slice} --jobs-per-gpu {args.jobs_per_gpu} --resume"
          )
        cmd_str = " && ".join(shell_parts)
        lf = open(log_dir / f"rerun_rho{rtag}.log", "w")
        procs.append((rtag, subprocess.Popen(["bash", "-lc", cmd_str], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)))
      for rtag, proc in procs:
        rc = proc.wait()
        if rc != 0:
          raise RuntimeError(f"Retrained rho={rtag} failed with exit code {rc} (see logs/rerun_rho{rtag}.log)")
        print(f"  [done] Retrained rho={rtag}", flush=True)

  # Step 6: Re-run missing post-hoc evaluations (shuffled null, kuni K=0..4, E7 rho, E8 clean)
  gpus_csv = ",".join(str(i) for i in range(16))
  post_cmds: list[list[str]] = []
  if changed_cond:
    post_cmds.append(
      [
        PY,
        str(ROOT / "scripts" / "paper" / "table_null.py"),
        "--run-eval",
        "--gpus",
        args.gpus,
        "--jobs-per-gpu",
        "2",
      ]
    )
    kuni_glob = str(RUNS / "all_per_image_zscore_10k_hrmix_kuni" / "*" / "*" / "seed*" / "*")
    for k in range(5):
      post_cmds.append(
        [
          PY,
          str(ROOT / "scripts" / "paper" / "eval_many.py"),
          "--manifest",
          MANIFEST_HR,
          "--name",
          f"best_k{k}",
          "--k",
          str(k),
          "--gpus",
          args.gpus,
          "--jobs-per-gpu",
          "2",
          "--runs",
          kuni_glob,
        ]
      )
    post_cmds.append(
      [PY, str(ROOT / "scripts" / "paper" / "eval_e7_e8.py"), "--gpus", gpus_csv, "--jobs-per-gpu", "2", "--mode", "e7"]
    )
  if e8_plain or e8_spatial or e8_global:
    post_cmds.append(
      [
        PY,
        str(ROOT / "scripts" / "paper" / "eval_e7_e8.py"),
        "--gpus",
        gpus_csv,
        "--jobs-per-gpu",
        "2",
        "--mode",
        "e8_clean",
      ]
    )
  for cmd in post_cmds:
    if dry_run:
      print(f"  [DRY-RUN post-eval] {' '.join(cmd)}")
    else:
      print(f"\n=== Post-eval: {' '.join(cmd)} ===", flush=True)
      subprocess.run(cmd, cwd=ROOT, check=True)

  print("\nTargeted re-run pipeline finished cleanly!", flush=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
