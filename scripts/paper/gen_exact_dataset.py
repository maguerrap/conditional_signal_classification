#!/usr/bin/env python3
"""Generate the uniform 1000x1000x200 exact-lookup study dataset across 16 GPUs.

Every shard across all 13 C_n^2 levels uses identical high-resolution paraxial parameters:
  - Transverse grid: 1000 x 1000 (dx = 0.05 mm, 5 cm x 5 cm aperture, 80-px / 4 mm PML)
  - Longitudinal grid: nz = 200 (dz = 1.25 cm < L_0 = 2.0 cm, Z = 2.5 m, bijective floor lookup)
  - Detector binning: 20 x 20 -> 50 x 50 (1 mm x 1 mm pixels, sensor_pool = 20 -> lg15/res50_bin20)
  - Pilots: K = 4 same-realization basis modes; transmitter jitter amp=0.15, phase=0.3 rad.

LPT scheduling launches all 13 train shards first on GPUs 0-12 while val/test shards run on
GPUs 13-15 and freed GPUs (~16-18 minutes total wall-clock on 16 A100 GPUs).

Usage:
  python scripts/paper/gen_exact_dataset.py --gpus 0,1,2,...,15
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import h5py

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from csc.cn2 import CN2_GRID  # noqa: E402
from csc.data.manifest import DatasetManifest, build_manifest  # noqa: E402
from csc.data.registry import resolve_dataset  # noqa: E402
from csc.generate.run import plan_shards  # noqa: E402

PY = "/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python"
OUT_DIR = ROOT / "data" / "v2" / "study50_pilots_hrmix"

GRID_FLAGS = [
  "--preset",
  "study",
  "--resolution",
  "1000",
  "--dx",
  "5e-5",
  "--nz",
  "200",
  "--dz",
  "1.25e-2",
  "--pml-width",
  "80",
  "--sensor-pool",
  "20",
  "--alphabet",
  "subsets",
  "--pilots",
  "4",
  "--amp-sigma",
  "0.15",
  "--phase-sigma",
  "0.3",
  "--compress",
  "none",
  "--quiet",
]


def verify_and_build_manifest(out_dir: Path) -> None:
  partials = list(out_dir.rglob("*.partial*"))
  if partials:
    raise RuntimeError(f"Found incomplete partial files: {partials}")
  shards = sorted(out_dir.rglob("*.h5"))
  if len(shards) != 39:
    raise RuntimeError(f"Expected 39 .h5 shards in {out_dir}, found {len(shards)}")

  for p in shards:
    with h5py.File(p, "r") as f:
      a = f.attrs
      assert int(a["sim_resolution"]) == 1000, f"{p}: sim_resolution={a['sim_resolution']}"
      assert abs(float(a["dx"]) - 5e-5) < 1e-12, f"{p}: dx={a['dx']}"
      assert int(a["nz"]) == 200, f"{p}: nz={a['nz']}"
      assert abs(float(a["dz"]) - 1.25e-2) < 1e-12, f"{p}: dz={a['dz']}"
      assert abs(float(a["path_length"]) - 2.5) < 1e-9, f"{p}: path_length={a['path_length']}"
      assert int(a["sensor_pool"]) == 20, f"{p}: sensor_pool={a['sensor_pool']}"
      assert int(a["resolution"]) == 50, f"{p}: resolution={a['resolution']}"
      assert int(a["n_pilots"]) == 4, f"{p}: n_pilots={a['n_pilots']}"

  manifest = build_manifest(out_dir, require_seed_ranges=True)
  manifest_path = out_dir / "manifest.json"
  manifest.save(manifest_path)

  loaded = DatasetManifest.load(manifest_path)
  for split in ("train", "val", "test"):
    resolved = resolve_dataset(f"lg15/res50_bin20/{split}/all_cn2", loaded)
    assert len(resolved) == 13, f"{split}: expected 13 shards, got {len(resolved)}"

  notes = {
    "dataset": "study50_pilots_hrmix",
    "family": "lg15/res50_bin20",
    "grid": "uniform_1000x1000x200",
    "sim_resolution": 1000,
    "dx_m": 5e-5,
    "nz": 200,
    "dz_m": 1.25e-2,
    "path_length_m": 2.5,
    "pml_width_px": 80,
    "sensor_pool": 20,
    "output_resolution": 50,
    "plane_lookup": "floor(z / dz + 1e-4) -- bijective 1-to-1 (c_j === 1, zero round-off variance inflation)",
    "cn2_grid": list(CN2_GRID),
  }
  (out_dir / "dataset_notes.json").write_text(json.dumps(notes, indent=2) + "\n")
  print(f"Verified all 39 shards and wrote {manifest_path}", flush=True)


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--gpus", default=",".join(str(i) for i in range(16)))
  ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
  ap.add_argument("--manifest-only", action="store_true")
  args = ap.parse_args()

  out_dir = args.out_dir
  out_dir.mkdir(parents=True, exist_ok=True)
  if args.manifest_only:
    verify_and_build_manifest(out_dir)
    return 0

  plan = plan_shards({"train": 200, "val": 50, "test": 50}, CN2_GRID, num_classes=15)
  # LPT: longest shards (train=3000 samples) first, then val/test (750 samples).
  plan_sorted = sorted(plan, key=lambda e: (-e["n_realizations"], e["split"], -e["cn2"]))

  todo: list[tuple[str, Path, list[str]]] = []
  skipped = 0
  for entry in plan_sorted:
    out_path = out_dir / entry["split"] / f"csc-v2_cn2-{entry['cn2']:.6e}_{entry['split']}.h5"
    if out_path.exists():
      skipped += 1
      continue
    cmd = [
      PY,
      "-m",
      "csc.launch.generate",
      "--out",
      str(out_path),
      "--split",
      entry["split"],
      "--cn2",
      repr(entry["cn2"]),
      "--realizations",
      str(entry["n_realizations"]),
      "--seed-start",
      str(entry["seeds"].start),
      *GRID_FLAGS,
    ]
    todo.append((f"{entry['split']}_cn2-{entry['cn2']:.1e}", out_path, cmd))

  gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
  print(
    f"Generating {len(todo)}/39 shards ({skipped} already done) on GPUs {gpus} -> {out_dir}",
    flush=True,
  )
  log_dir = out_dir / "logs"
  log_dir.mkdir(parents=True, exist_ok=True)

  running: dict[str, tuple[subprocess.Popen, str, float]] = {}
  done = 0
  total = len(todo)
  rc_all = 0
  t_start = time.time()

  while todo or running:
    for gpu in gpus:
      if gpu not in running and todo:
        name, _, cmd = todo.pop(0)
        env = dict(
          os.environ,
          CUDA_VISIBLE_DEVICES=gpu,
          XLA_PYTHON_CLIENT_PREALLOCATE="false",
          XLA_PYTHON_CLIENT_ALLOCATOR="platform",
        )
        lf = open(log_dir / f"{name}.log", "w")
        lf.write("# " + " ".join(cmd) + "\n")
        lf.flush()
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT)
        running[gpu] = (proc, name, time.time())
        print(f"LAUNCH {name:<24s} gpu={gpu}", flush=True)
    time.sleep(3)
    for gpu, (proc, name, t0) in list(running.items()):
      if proc.poll() is not None:
        done += 1
        dt = (time.time() - t0) / 60.0
        if proc.returncode == 0:
          print(f"[{done:>2}/{total}] ok   {name:<24s} gpu={gpu} ({dt:.1f} min)", flush=True)
        else:
          print(f"[{done:>2}/{total}] FAIL {name:<24s} gpu={gpu} rc={proc.returncode} ({dt:.1f} min)", flush=True)
          rc_all = 1
        del running[gpu]

  if rc_all != 0:
    return rc_all

  verify_and_build_manifest(out_dir)
  print(f"All 39 shards generated & verified in {(time.time() - t_start) / 60.0:.1f} min!", flush=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
