#!/usr/bin/env python3
"""Select validation-best learning rates directly on `study50_pilots_hrmix` (seed=0, 6-LR grid).

Combines the existing `seed0` run in `runs/pilot_study/all_per_image_zscore_10k_hrmix/{bb}/{arm}`
with the 5 complementary LR runs in `runs/pilot_study/all_per_image_zscore_10k_hrmix_lrsweep_lr{lr}/{bb}/{arm}`
across all 30 `(backbone, arm)` pairs (10 backbones x {plain, same_real_global, same_real_spatial}).

Writes `optics_letters/figures/hrmix_lr_sweep.json` and reports every `(backbone, arm)` pair
whose validation-best LR changed relative to `configs/sweeps/best_lrs.json`.

Pass `--apply` to overwrite `configs/sweeps/best_lrs.json` with the newly selected LRs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "pilot_study"
BEST_LRS_PATH = ROOT / "configs" / "sweeps" / "best_lrs.json"
OUT_JSON = ROOT / "optics_letters" / "figures" / "hrmix_lr_sweep.json"

BACKBONES = (
  "cnn",
  "resnet",
  "convnext",
  "shufflenet",
  "fno",
  "mixer",
  "vit",
  "swin",
  "funnel_vit",
  "vmamba",
)
CORE_ARMS = ("plain", "same_real_global", "same_real_spatial")
LR_GRID = ("1e-4", "3e-4", "1e-3", "3e-3", "5e-3", "1e-2")


def _latest_done_run(seed_dir: Path) -> Path | None:
  if not seed_dir.is_dir():
    return None
  cands = [
    p
    for p in seed_dir.iterdir()
    if (p / "DONE").is_file()
    and (p / "summary.json").is_file()
    and (p / "config.json").is_file()
    and (p / "eval" / "best" / "results.h5").is_file()
  ]
  if not cands:
    return None
  return max(cands, key=lambda p: p.stat().st_mtime)


def _read_metrics(run_dir: Path) -> dict:
  summary = json.loads((run_dir / "summary.json").read_text())
  cfg = json.loads((run_dir / "config.json").read_text())
  peak_lr = float(cfg["optim"]["schedule"]["peak"])
  val_acc = float(summary["best_value"]) * 100.0
  with h5py.File(run_dir / "eval" / "best" / "results.h5", "r") as f:
    overall = float(f["scalars/lg15/res50_bin20/test/all_cn2/accuracy"][()]) * 100.0
    strong_vals = [
      float(row["value"]) * 100.0
      for row in f["table"][:]
      if b"/cn2_" in row["dataset"] and row["metric"] == b"accuracy" and float(row["cn2"]) >= 5.9e-8
    ]
  return {
    "run_dir": str(run_dir.relative_to(ROOT)),
    "peak_lr": peak_lr,
    "val_acc": val_acc,
    "test_overall": overall,
    "test_strong": float(np.mean(strong_vals)),
  }


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--apply", action="store_true", help="update configs/sweeps/best_lrs.json")
  ap.add_argument(
    "--from-lrsweep-only",
    action="store_true",
    help="read all 6 LRs strictly from all_per_image_zscore_10k_hrmix_lrsweep_lr{lr} (fresh sweep)",
  )
  args = ap.parse_args()

  old_lrs = {str(k): str(v) for k, v in json.loads(BEST_LRS_PATH.read_text()).items()}
  results: dict[str, dict] = {}
  new_lrs: dict[str, str] = {}
  changed: list[dict] = []
  missing: list[str] = []

  print(
    f"{'Backbone/Arm':<30s} | {'Old LR':>6s} | {'New LR':>6s} | "
    f"{'Old Val':>7s} | {'New Val':>7s} | {'dVal':>6s} | {'Old Str':>7s} | {'New Str':>7s} | Status"
  )
  print("-" * 110)

  for bb in BACKBONES:
    for arm in CORE_ARMS:
      key = f"{bb}/{arm}"
      old_lr_str = old_lrs[key]
      per_lr: dict[str, dict] = {}
      for lr_str in LR_GRID:
        if (not args.from_lrsweep_only) and abs(float(lr_str) - float(old_lr_str)) < 1e-12:
          seed_dir = RUNS / "all_per_image_zscore_10k_hrmix" / bb / arm / "seed0"
        else:
          seed_dir = (
            RUNS / f"all_per_image_zscore_10k_hrmix_lrsweep_lr{lr_str}" / bb / arm / "seed0"
          )
        rd = _latest_done_run(seed_dir)
        if rd is None:
          missing.append(f"{key}@lr={lr_str}")
          continue
        per_lr[lr_str] = _read_metrics(rd)

      if not per_lr:
        continue
      best_lr_str = max(per_lr, key=lambda k: per_lr[k]["val_acc"])
      new_lrs[key] = best_lr_str
      old_m = per_lr[old_lr_str]
      new_m = per_lr[best_lr_str]
      dval = new_m["val_acc"] - old_m["val_acc"]
      is_changed = best_lr_str != old_lr_str
      status = "CHANGED" if is_changed else "same"
      print(
        f"{key:<30s} | {old_lr_str:>6s} | {best_lr_str:>6s} | "
        f"{old_m['val_acc']:6.2f}% | {new_m['val_acc']:6.2f}% | {dval:+5.2f} | "
        f"{old_m['test_strong']:6.2f}% | {new_m['test_strong']:6.2f}% | {status}"
      )
      results[key] = {
        "old_lr": old_lr_str,
        "best_lr": best_lr_str,
        "changed": is_changed,
        "per_lr": per_lr,
      }
      if is_changed:
        changed.append(
          {
            "key": key,
            "backbone": bb,
            "arm": arm,
            "old_lr": old_lr_str,
            "new_lr": best_lr_str,
            "dval": dval,
            "old_strong": old_m["test_strong"],
            "new_strong": new_m["test_strong"],
          }
        )

  print("-" * 110)
  print(
    f"Total pairs evaluated: {len(results)}/30 | Missing LR runs: {len(missing)} | Changed: {len(changed)}"
  )
  if missing:
    print("Missing:", missing[:10], "..." if len(missing) > 10 else "")

  OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
  OUT_JSON.write_text(
    json.dumps(
      {
        "dataset": "data/v2/study50_pilots_hrmix/manifest.json",
        "seed": 0,
        "lr_grid": list(LR_GRID),
        "n_changed": len(changed),
        "changed": changed,
        "results": results,
      },
      indent=2,
    )
    + "\n"
  )
  print(f"Wrote {OUT_JSON}")

  if args.apply:
    if missing:
      raise SystemExit(f"Refusing --apply with {len(missing)} missing LR runs!")
    BEST_LRS_PATH.write_text(json.dumps(new_lrs, indent=2) + "\n")
    print(f"Updated {BEST_LRS_PATH}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
