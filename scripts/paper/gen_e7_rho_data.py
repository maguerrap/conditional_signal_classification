#!/usr/bin/env python3
"""Experiment E7: Generate partial-channel-decorrelation (rho) dataset shards and manifests.

Physical model:
  Symbol propagates through the refractive-index volume delta_n (identical to study50_pilots_hrmix).
  Pilots propagate through:
      delta_n_p = rho * delta_n + sqrt(1 - rho^2) * delta_n'
  where delta_n' is an independent Von Karman volume at the same C_n^2 (seed ^ 0x9E3779B9).
  Uses the exact high-resolution discretization from E10 (500^2, dx=0.1 mm, sensor_pool=10 for
  C_n^2 < 2.5e-8; 1000^2, dx=0.05 mm, sensor_pool=20 for C_n^2 >= 2.5e-8).

Generates:
  1. Test-only shards for rho in {0, 0.25, 0.5, 0.75, 0.9, 0.95} (rho=1 is study50_pilots_hrmix).
  2. Train + Val shards for rho in {0.5, 0.9} (for E7b retraining).
  3. Assembles data/v2/study50_pilots_hrmix_rho<rho>/manifest.json for each rho.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import h5py

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

HRMIX = ROOT / "data" / "v2" / "study50_pilots_hrmix"
PY = "/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python"
CN2_MIN_HR = 2.5e-8

TEST_RHOS = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95)
TRAIN_VAL_RHOS = tuple(float(x) for x in os.environ.get("CSC_E7_TRAIN_RHOS", "0.5,0.9").split(","))  # override for extra retraining arms (e.g. "0,0.5,0.9")


def rho_tag(rho: float) -> str:
  return f"{rho:g}"


def rho_dir(rho: float) -> Path:
  return ROOT / "data" / "v2" / f"study50_pilots_hrmix_rho{rho_tag(rho)}"


def run_worker(split: str, cn2: float, rel_path: str, rhos_str: str) -> int:
  os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
  os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
  import jax

  cache_dir = Path.home() / ".cache" / "jax_nv_cache"
  with contextlib.suppress(Exception):
    cache_dir.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(cache_dir))

  from csc.generate.config import PRESETS
  from csc.generate.simulate import Propagator, SampleFields
  from csc.generate.writer import ShardWriter

  rhos = [float(x) for x in rhos_str.split(",") if x.strip()]
  ref_shard = (HRMIX / rel_path).resolve()
  with h5py.File(ref_shard, "r") as f:
    attrs = dict(f.attrs)
    ref_symbols = f["psi_symbol"][:]
    ref_seeds = f["seeds"][:]
    ref_coeffs = f["coeffs"][:]

  n_realizations, num_classes = ref_symbols.shape[:2]
  seed_start = int(attrs["seed_start"])
  sim_res = int(attrs.get("sim_resolution", 1000 if cn2 >= CN2_MIN_HR * 0.999 else 500))
  dx = float(attrs.get("dx", 5e-5 if sim_res == 1000 else 1e-4))
  pool = int(attrs.get("sensor_pool", 20 if sim_res == 1000 else 10))
  if sim_res == 1000 and pool == 10:
    pool = 20
  pml_width = 80 if sim_res == 1000 else 40

  base_cfg = dataclasses.replace(
    PRESETS["study"],
    resolution=sim_res,
    dx=dx,
    pml_width=pml_width,
    sensor_pool=pool,
    n_pilots=int(attrs["n_pilots"]),
    coeff_amp_sigma=float(attrs["coeff_amp_sigma"]),
    coeff_phase_sigma=float(attrs["coeff_phase_sigma"]),
  )

  todo_rhos = []
  for r in rhos:
    out_path = rho_dir(r) / rel_path
    if not out_path.exists() or out_path.is_symlink():
      todo_rhos.append(r)
  if not todo_rhos:
    print(f"All rhos {rhos} already exist for {rel_path}", flush=True)
    return 0

  t0 = time.time()
  prop = Propagator(base_cfg)
  writers: dict[float, ShardWriter] = {}
  try:
    for r in todo_rhos:
      out_path = rho_dir(r) / rel_path
      if out_path.is_symlink():
        out_path.unlink()
      cfg_r = dataclasses.replace(base_cfg, pilot_rho=float(r))
      writers[r] = ShardWriter(
        out_path,
        cfg_r,
        split=split,
        cn2=cn2,
        n_realizations=n_realizations,
        seed_start=seed_start,
        num_classes=num_classes,
        compression=None,
      )
    total = n_realizations * num_classes
    done = 0
    for row in range(n_realizations):
      for c_idx in range(num_classes):
        seed = int(ref_seeds[row, c_idx])
        sym = ref_symbols[row, c_idx]
        coeff = ref_coeffs[row, c_idx]
        pilots_list = prop.run_pilots_multi_rho_binned(cn2, seed, todo_rhos)
        for r, pil in zip(todo_rhos, pilots_list, strict=True):
          writers[r].set(
            row,
            c_idx,
            SampleFields(symbol=sym, pilots=pil, coefficients=coeff, seed=seed),
          )
        done += 1
        if done % 150 == 0 or done == total:
          el = time.time() - t0
          print(
            f"  [{split} cn2={cn2:.1e} rhos={todo_rhos}] {done}/{total} ({done / el:.1f} samp/s)",
            flush=True,
          )
    for r, w in writers.items():
      p = w.write()
      print(f"wrote {p.relative_to(ROOT)} (rho={r:g})", flush=True)
  except Exception:
    for w in writers.values():
      w.close()
    raise
  return 0


def assemble_manifests() -> None:
  base_manifest = json.loads((HRMIX / "manifest.json").read_text())
  for r in TEST_RHOS:
    rdir = rho_dir(r)
    rdir.mkdir(parents=True, exist_ok=True)
    has_train_val = r in TRAIN_VAL_RHOS
    missing_test = []
    real_train_val = 0
    for s in base_manifest["shards"]:
      rel = Path(s["path"])
      split = s["split"]
      dst = rdir / rel
      dst.parent.mkdir(parents=True, exist_ok=True)
      if split == "test":
        if not dst.exists():
          missing_test.append(str(rel))
      else:
        if dst.exists() and not dst.is_symlink():
          real_train_val += 1
        elif not dst.exists():
          # Link train/val from study50_pilots_hrmix until real train/val shards are generated
          src = (HRMIX / rel).resolve()
          if dst.is_symlink():
            dst.unlink()
          dst.symlink_to(os.path.relpath(src, dst.parent))
    if missing_test:
      print(f"rho={r:g}: {len(missing_test)} test shards still pending before manifest assembly", flush=True)
      continue
    (rdir / "manifest.json").write_text(json.dumps(base_manifest, indent=2) + "\n")
    notes = {
      "experiment": "E7_partial_channel_decorrelation",
      "pilot_rho": r,
      "formula": "delta_n_p = rho * delta_n + sqrt(1 - rho^2) * delta_n_indep",
      "indep_seed_xor": "0x9E3779B9",
      "base_dataset": "data/v2/study50_pilots_hrmix",
      "splits_generated": ["train", "val", "test"] if (has_train_val and real_train_val == 26) else ["test"],
    }
    (rdir / "rho_notes.json").write_text(json.dumps(notes, indent=2) + "\n")
    print(f"Assembled {rdir.relative_to(ROOT)}/manifest.json (real_train_val={real_train_val}/26)", flush=True)


def schedule_all(gpus: list[str], test_only: bool = False) -> int:
  base_manifest = json.loads((HRMIX / "manifest.json").read_text())
  # Order: test shards first (so E7a zero-shot eval can run immediately), then LPT
  # (1000^2 train -> 1000^2 val -> 500^2 train -> 500^2 val) so the 6 longest 1000^2 train
  # shards start at t=0 on GPUs 0-5 and define the critical path!
  shards = sorted(
    base_manifest["shards"],
    key=lambda s: (
      0 if s["split"] == "test" else 1,
      0 if s["cn2"] >= CN2_MIN_HR * 0.999 else 1,
      -int(s.get("n_realizations", 200 if s["split"] == "train" else 50)),
      -s["cn2"],
    ),
  )

  tasks = []
  for s in shards:
    split = s["split"]
    if test_only and split != "test":
      continue
    rhos = TEST_RHOS if split == "test" else TRAIN_VAL_RHOS
    rel = s["path"]
    missing = [r for r in rhos if not (rho_dir(r) / rel).exists() or (rho_dir(r) / rel).is_symlink()]
    if not missing:
      continue
    rhos_str = ",".join(rho_tag(r) for r in missing)
    cmd = [
      PY,
      str(Path(__file__).resolve()),
      "--worker",
      "--split",
      split,
      "--cn2",
      repr(s["cn2"]),
      "--rel-path",
      rel,
      "--rhos",
      rhos_str,
    ]
    tasks.append((f"{split}_cn2-{s['cn2']:.1e}", cmd))

  print(f"E7 shard generation: {len(tasks)} multi-rho shard groups across {len(gpus)} GPUs {gpus}", flush=True)
  log_dir = ROOT / "logs" / "e7_gen"
  log_dir.mkdir(parents=True, exist_ok=True)

  running: dict[str, tuple[subprocess.Popen, str, float]] = {}
  rc_total = 0
  while tasks or running:
    for gpu in gpus:
      if gpu not in running and tasks:
        name, cmd = tasks.pop(0)
        env = dict(
          os.environ,
          CUDA_VISIBLE_DEVICES=gpu,
          XLA_PYTHON_CLIENT_PREALLOCATE="false",
          XLA_PYTHON_CLIENT_ALLOCATOR="platform",
        )
        log_f = open(log_dir / f"{name}.log", "w")
        log_f.write("# " + " ".join(cmd) + "\n")
        log_f.flush()
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, cwd=ROOT)
        running[gpu] = (proc, name, time.time())
        print(f"LAUNCH {name} on GPU {gpu}", flush=True)
    time.sleep(3)
    for gpu, (proc, name, t0) in list(running.items()):
      if proc.poll() is not None:
        dt = (time.time() - t0) / 60.0
        if proc.returncode == 0:
          print(f"DONE   {name} on GPU {gpu} ({dt:.1f} min)", flush=True)
          assemble_manifests()
        else:
          print(f"FAIL   {name} on GPU {gpu} rc={proc.returncode} ({dt:.1f} min)", flush=True)
          rc_total = 1
        del running[gpu]

  assemble_manifests()
  return rc_total


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--gpus", default=",".join(str(i) for i in range(16)))
  ap.add_argument("--test-only", action="store_true")
  ap.add_argument("--assemble-only", action="store_true")
  ap.add_argument("--worker", action="store_true")
  ap.add_argument("--split", default="")
  ap.add_argument("--cn2", type=float, default=0.0)
  ap.add_argument("--rel-path", default="")
  ap.add_argument("--rhos", default="")
  args = ap.parse_args()

  if args.worker:
    return run_worker(args.split, args.cn2, args.rel_path, args.rhos)
  if args.assemble_only:
    assemble_manifests()
    return 0
  gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
  return schedule_all(gpus, test_only=args.test_only)


if __name__ == "__main__":
  raise SystemExit(main())
