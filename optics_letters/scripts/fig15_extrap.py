#!/usr/bin/env python3
"""Experiment E3: Out-of-Distribution Extrapolation to Unseen Strong Turbulence (10k, N=5).

Trains on the 10 weakest/moderate levels (4.4e-10 .. 6.0e-8 m^-2/3) and evaluates on all 13 levels,
reporting in-distribution (first 10 levels, 7,500 test samples) and held-out strong-turbulence
extrapolation (`csc.cn2.HELDOUT_EXTRAP = (7.0e-8, 7.5e-8, 8.0e-8)`, 2,250 test samples).
Selects the best learning rate per (backbone, arm) using `summary.json["best_value"]` (validation
accuracy on `val/seen_extrap`).

Writes:
  - optics_letters/figures/extrap/extrap.pdf and .png
  - optics_letters/figures/tables/table_extrap.tex
  - optics_letters/figures/extrap/extrap_data.json
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from optics_letters.scripts._common import (
  BACKBONES,
  CN2,
  ROOT,
  RUNS,
  RYTOV_COEF,
  _latest_finished_run_per_seed,
  set_style,
)


def _read_extrap_run(run: Path) -> dict:
  val = json.loads((run / "summary.json").read_text())["best_value"] * 100
  acc, xent = np.full(len(CN2), np.nan), np.full(len(CN2), np.nan)
  with h5py.File(run / "eval" / "best" / "results.h5", "r") as f:
    table = f["table"][:]
    all_key = "scalars/lg15/res50_bin20/test/all_cn2/accuracy"
    overall = float(f[all_key][()]) * 100 if all_key in f else None
  for row in table:
    ds = row["dataset"].decode() if isinstance(row["dataset"], bytes) else row["dataset"]
    if "/cn2_" not in ds or "extrap_only" in ds or "interp_only" in ds:
      continue
    i = int(np.argmin(np.abs(np.log(CN2) - np.log(row["cn2"]))))
    metric = row["metric"].decode() if isinstance(row["metric"], bytes) else row["metric"]
    if metric == "accuracy":
      acc[i] = row["value"] * 100
    elif metric == "nll":
      xent[i] = row["value"] / np.log(2)
  if overall is None:
    overall = float(np.nanmean(acc))
  return {"val": val, "acc": acc, "xent": xent, "overall": overall}

OUT_DIR = ROOT / "optics_letters" / "figures" / "extrap"
TABLES_DIR = ROOT / "optics_letters" / "figures" / "tables"
SEEN_SLICE = slice(0, 10)     # 4.4e-10 .. 6.0e-8 (10 levels)
HELDOUT_SLICE = slice(10, 13) # HELDOUT_EXTRAP = {7.0e-8, 7.5e-8, 8.0e-8} (3 levels)

EXTRAP_ARMS = [
  ("plain", "No pilots", "#000000", "-", "o"),
  ("same_cn2_spatial", r"Pilots, same $C_n^2$ only", "#999999", "--", "s"),
  ("same_real_global", "Same-realization pilots, FiLM/AdaLN-Zero", "#0072B2", "-", "^"),
  ("same_real_spatial", "Same-realization pilots, channel concat", "#D55E00", "-", "D"),
]


def select_extrap_curves(min_seeds: int = 5) -> dict:
  """Select validation-best extrap run per (backbone, arm) exclusively from `hrmix` dirs."""
  hrmix_roots = sorted(glob.glob(str(RUNS / "extrap_per_image_zscore_10k_hrmix*")))

  out: dict = {}
  for bb in BACKBONES:
    for arm, *_ in EXTRAP_ARMS:
      best = None
      for eroot in hrmix_roots:
        eroot_path = Path(eroot)
        tag = eroot_path.name.replace("extrap_per_image_zscore_10k_", "")
        arm_dir = eroot_path / bb / arm
        if not arm_dir.exists():
          continue
        recs = [_read_extrap_run(r) for r in _latest_finished_run_per_seed(arm_dir)]
        if len(recs) < min_seeds:
          continue
        val = float(np.mean([r["val"] for r in recs]))
        seen_accs = [float(np.mean(r["acc"][SEEN_SLICE])) for r in recs]
        held_accs = [float(np.mean(r["acc"][HELDOUT_SLICE])) for r in recs]
        if best is None or val > best["val"]:
          best = {
            "tag": tag,
            "val": val,
            "n": len(recs),
            "acc": np.mean([r["acc"] for r in recs], axis=0),
            "xent": np.mean([r["xent"] for r in recs], axis=0),
            "overall_mean": float(np.mean([r["overall"] for r in recs])),
            "overall_std": float(np.std([r["overall"] for r in recs], ddof=1)),
            "seen_mean": float(np.mean(seen_accs)),
            "seen_std": float(np.std(seen_accs, ddof=1)),
            "heldout_mean": float(np.mean(held_accs)),
            "heldout_std": float(np.std(held_accs, ddof=1)),
          }
      if best is not None:
        out[(bb, arm)] = best
  return out


def plot_extrap(curves: dict, out_dir: Path) -> None:
  set_style()
  fig, ax = plt.subplots(figsize=(3.45, 2.45))
  for arm, label, color, ls, marker in EXTRAP_ARMS:
    stack = [curves[(bb, arm)]["acc"] for bb in BACKBONES if (bb, arm) in curves]
    if not stack:
      continue
    arr = np.asarray(stack)
    med, lo, hi = np.median(arr, axis=0), arr.min(axis=0), arr.max(axis=0)
    ax.fill_between(CN2, lo, hi, color=color, alpha=0.18, lw=0)
    ax.plot(
      CN2,
      med,
      color=color,
      ls=ls,
      marker=marker,
      label=label,
      mfc="white" if arm == "same_cn2_spatial" else color,
      mew=0.7,
    )
  ax.axvspan(6.5e-8, 1.0e-7, color="#FFE6CC", alpha=0.55, zorder=0, lw=0)
  ax.axvline(6.5e-8, color="#D55E00", ls="--", lw=0.7)
  ax.text(
    6.0e-8,
    26.0,
    "Held-out OOD $\\rightarrow$\n(unseen $C_n^2$)",
    fontsize=5.4,
    color="#B24700",
    ha="right",
    va="bottom",
  )
  ax.set_xscale("log")
  ax.set_xlim(3.5e-10, 1.0e-7)
  ax.set_ylim(24, 102)
  ax.set_xlabel(r"$C_n^2$ (m$^{-2/3}$)")
  ax.set_ylabel("Test accuracy (%)")
  top = ax.secondary_xaxis("top", functions=(lambda x: x * RYTOV_COEF, lambda s: s / RYTOV_COEF))
  top.set_xscale("log")
  top.set_xlabel(r"Rytov variance $\sigma_R^2$", labelpad=2)
  top.tick_params(direction="in", which="both", labelsize=6)
  ax.legend(loc="lower left", frameon=False, fontsize=5.8)
  fig.tight_layout()
  out_dir.mkdir(parents=True, exist_ok=True)
  for ext in ("pdf", "png"):
    fig.savefig(out_dir / f"extrap.{ext}")
  plt.close(fig)


def fmt(rec: dict | None, prefix: str = "heldout") -> str:
  if rec is None:
    return "—"
  return f"${rec[f'{prefix}_mean']:.2f} \\pm {rec[f'{prefix}_std']:.2f}$"


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--min-seeds", type=int, default=5)
  args = ap.parse_args()

  curves = select_extrap_curves(min_seeds=args.min_seeds)
  OUT_DIR.mkdir(parents=True, exist_ok=True)
  TABLES_DIR.mkdir(parents=True, exist_ok=True)

  serializable = {
    f"{bb}/{arm}": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in rec.items()}
    for (bb, arm), rec in curves.items()
  }
  (OUT_DIR / "extrap_data.json").write_text(json.dumps(serializable, indent=2))
  if curves:
    plot_extrap(curves, OUT_DIR)

  tex = [
    "% Auto-generated by optics_letters/scripts/fig15_extrap.py -- DO NOT EDIT BY HAND",
    "% Held-out extrapolation set: csc.cn2.HELDOUT_EXTRAP = (7.0e-8, 7.5e-8, 8.0e-8) (3 levels, 2,250 test samples).",
    "\\begin{tabular}{lcccc}",
    "\\hline",
    "Backbone & No pilots (OOD) & Same-$C_n^2$ Channel concat (OOD) & Global (OOD) & Channel concat (OOD) \\\\",
    "\\hline",
  ]
  for bb, bb_label in BACKBONES.items():
    cells = [fmt(curves.get((bb, a)), "heldout") for a, *_ in EXTRAP_ARMS]
    tex.append(f"{bb_label} & " + " & ".join(cells) + " \\\\")
  tex.extend(["\\hline", "\\end{tabular}", ""])
  (TABLES_DIR / "table_extrap.tex").write_text("\n".join(tex))
  print(f"Wrote {OUT_DIR / 'extrap.pdf'} and {TABLES_DIR / 'table_extrap.tex'}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
