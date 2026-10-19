#!/usr/bin/env python3
"""E10: regenerate the strong-turbulence shards at dx = 0.05 mm and assemble a mixed dataset.

Why: E6 (turbulence diagnostics) showed that for C_n^2 >= 2.5e-8 the path-integrated Fried
parameter r0 is <= dx = 0.1 mm, so the 500^2 split-step grid aliases and the 10x10 detector bins
average the sub-pixel speckle away (the "plain accuracy rebound"). At dx = 0.05 mm (1000^2 grid,
same 5 cm aperture, PML 80 px = same 4 mm) r0/dx >= 1.0 on the whole grid.

What it does:
  1. For every (split, C_n^2 >= 2.5e-8) shard of data/v2/study50_pilots, regenerate it with the
     SAME seed block (read from the original shard), the same transmitter/turbulence settings, and
     the same physical detector pixel (sensor_pool 20 x 0.05 mm = 1 mm), into
     data/v2/study50_pilots_hr/<split>/.
  2. Assemble data/v2/study50_pilots_hrmix/: symlinks to the 7 original well-resolved levels and to
     the 6 regenerated levels, plus a manifest.json. The regenerated shards are labelled with
     sensor_pool=10 in the manifest so they belong to the existing ``lg15/res50_bin10`` dataset
     family; their true solver settings (dx=5e-5, sim_resolution=1000, sensor_pool=20) are kept in
     the HDF5 attributes and listed in ``hrmix_notes.json``.

GPU note: training jobs preallocate ~45% of a 40 GB GPU each, so generation must run on GPUs that
the training queue does not use (default: 14,15) with preallocation disabled.

Usage:
  python scripts/paper/regen_highres.py --gpus 14,15            # generate (resumable) + assemble
  python scripts/paper/regen_highres.py --assemble-only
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
SRC = ROOT / "data" / "v2" / "study50_pilots"
HR = ROOT / "data" / "v2" / "study50_pilots_hr"
MIX = ROOT / "data" / "v2" / "study50_pilots_hrmix"
PY = "/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python"
CN2_MIN = 2.5e-8
HR_ARGS = ["--resolution", "1000", "--dx", "5e-5", "--pml-width", "80", "--sensor-pool", "20"]


def shards_to_regenerate() -> list[dict]:
  manifest = json.loads((SRC / "manifest.json").read_text())
  out = []
  for s in manifest["shards"]:
    if s["cn2"] >= CN2_MIN * 0.999:
      with h5py.File(SRC / s["path"], "r") as f:
        a = f.attrs
        out.append({
          "spec": s, "split": s["split"], "cn2": s["cn2"],
          "realizations": int(a["n_realizations"]), "seed_start": int(a["seed_start"]),
          "pilots": int(a["n_pilots"]), "amp": float(a["coeff_amp_sigma"]),
          "phase": float(a["coeff_phase_sigma"]),
        })
  # Test first (cheapest, lets evaluation start early), then val, then train.
  order = {"test": 0, "val": 1, "train": 2}
  return sorted(out, key=lambda e: (order[e["split"]], e["cn2"]))


def generate(gpus: list[str]) -> None:
  todo = []
  for e in shards_to_regenerate():
    out = HR / e["split"] / Path(e["spec"]["path"]).name
    if out.exists():
      continue
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-m", "csc.launch.generate", "--out", str(out), "--preset", "study",
           "--split", e["split"], "--cn2", repr(e["cn2"]), "--realizations", str(e["realizations"]),
           "--seed-start", str(e["seed_start"]), "--alphabet", "subsets",
           "--pilots", str(e["pilots"]), "--amp-sigma", str(e["amp"]),
           "--phase-sigma", str(e["phase"]), "--compress", "none", "--quiet", *HR_ARGS]
    todo.append((out, cmd))
  print(f"{len(todo)} shards to generate on GPUs {gpus}", flush=True)
  (HR / "logs").mkdir(parents=True, exist_ok=True)
  running: dict[str, tuple[subprocess.Popen, Path, float]] = {}
  while todo or running:
    for gpu in gpus:
      if gpu not in running and todo:
        out, cmd = todo.pop(0)
        tmp = out.with_suffix(".partial.h5")
        cmd = [c if c != str(out) else str(tmp) for c in cmd]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, XLA_PYTHON_CLIENT_PREALLOCATE="false")
        log = open(HR / "logs" / f"{out.stem}.log", "w")
        log.write("# " + " ".join(cmd) + "\n"); log.flush()
        running[gpu] = (subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                         cwd=ROOT), out, time.time())
    time.sleep(10)
    for gpu, (proc, out, t0) in list(running.items()):
      if proc.poll() is not None:
        tmp = out.with_suffix(".partial.h5")
        if proc.returncode == 0 and tmp.exists():
          tmp.rename(out)
          print(f"ok   {out.relative_to(ROOT)} gpu={gpu} {(time.time() - t0) / 60:.1f} min", flush=True)
        else:
          print(f"FAIL {out.relative_to(ROOT)} gpu={gpu} rc={proc.returncode}", flush=True)
        del running[gpu]


def assemble() -> None:
  manifest = json.loads((SRC / "manifest.json").read_text())
  notes = {"source": str(SRC.relative_to(ROOT)), "regenerated": [], "dx_hr": 5e-5,
           "sim_resolution_hr": 1000, "sensor_pool_hr_true": 20, "pml_width_hr": 80,
           "reason": "r0 <= dx at C_n^2 >= 2.5e-8 on the original 500^2 / dx=0.1 mm grid (E6)"}
  missing = []
  for s in manifest["shards"]:
    name = Path(s["path"])
    link = MIX / name
    link.parent.mkdir(parents=True, exist_ok=True)
    if s["cn2"] >= CN2_MIN * 0.999:
      target = HR / name
      if not target.exists():
        missing.append(str(name)); continue
      with h5py.File(target, "r") as f:
        assert int(f.attrs["seed_start"]) == s["seed_start"], name
        assert int(f.attrs["resolution"]) == s["resolution"], name
      notes["regenerated"].append(str(name))
    else:
      target = SRC / name
    if link.is_symlink() or link.exists():
      link.unlink()
    link.symlink_to(os.path.relpath(target, link.parent))
  if missing:
    print("not assembled; missing regenerated shards:", missing)
    return
  (MIX / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
  (MIX / "hrmix_notes.json").write_text(json.dumps(notes, indent=2) + "\n")
  print("assembled", MIX / "manifest.json", f"({len(notes['regenerated'])} regenerated shards)")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--gpus", default="14,15")
  ap.add_argument("--assemble-only", action="store_true")
  args = ap.parse_args()
  if not args.assemble_only:
    generate(args.gpus.split(","))
  assemble()


if __name__ == "__main__":
  sys.exit(main())

