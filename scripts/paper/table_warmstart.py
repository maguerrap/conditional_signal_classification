#!/usr/bin/env python3
"""Experiment E4: 20k-Step Plain Control vs. Warm-Start (`warm_frozen`, `warm_finetune`) and From-Scratch (10k, N=5).

Compares for each of the 10 backbones:
  - `plain` (10k, lr=1e-3 and best-LR)
  - `plain` (20k, lr=1e-3 and best-LR) -- compute-matched to 10k pretrain + 10k warm_finetune
  - `warm_frozen` (10k plain + 10k frozen-backbone adapter training, lr=1e-3): `same_real_global`
  - `warm_finetune` (10k plain + 10k full fine-tuning, lr=1e-3): `same_real_global` & `same_real_spatial`
  - From-scratch 10k (lr=1e-3 and best-LR): `same_real_global` & `same_real_spatial`

Writes:
  - optics_letters/figures/tables/table_warmstart.tex
  - optics_letters/figures/table_warmstart.json
  - Updates docs/PILOT_HYPOTHESIS_RESULTS.md with Section 15 (10k/20k compute-matched warm-start table)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.paper.plot_hero import (
  BACKBONES,
  CN2,
  ROOT,
  RUNS,
  STRONG,
  _latest_finished_run_per_seed,
)

HERO_JSON = ROOT / "optics_letters" / "figures" / "hero" / "hero_data.json"
TEX_OUT = ROOT / "optics_letters" / "figures" / "tables" / "table_warmstart.tex"
JSON_OUT = ROOT / "optics_letters" / "figures" / "table_warmstart.json"
RESULTS_MD = ROOT / "docs" / "PILOT_HYPOTHESIS_RESULTS.md"


def read_run(run: Path) -> dict | None:
  h5_path = run / "eval" / "best" / "results.h5"
  if not h5_path.is_file():
    return None
  acc = np.full(len(CN2), np.nan)
  with h5py.File(h5_path, "r") as f:
    table = f["table"][:]
    overall = float(f["scalars/lg15/res50_bin10/test/all_cn2/accuracy"][()]) * 100.0
  for row in table:
    ds = row["dataset"].decode() if isinstance(row["dataset"], bytes) else row["dataset"]
    if "/cn2_" not in ds:
      continue
    i = int(np.argmin(np.abs(np.log(CN2) - np.log(row["cn2"]))))
    metric = row["metric"].decode() if isinstance(row["metric"], bytes) else row["metric"]
    if metric == "accuracy":
      acc[i] = float(row["value"]) * 100.0
  return {"overall": overall, "strong": float(np.mean(acc[STRONG]))}


def summarize_cell(arm_dir: Path, min_seeds: int = 5) -> dict | None:
  if not arm_dir.exists():
    return None
  recs = [read_run(r) for r in _latest_finished_run_per_seed(arm_dir)]
  recs = [r for r in recs if r is not None]
  if len(recs) < min_seeds:
    return None
  return {
    "n": len(recs),
    "overall_mean": float(np.mean([r["overall"] for r in recs])),
    "overall_std": float(np.std([r["overall"] for r in recs], ddof=1)),
    "strong_mean": float(np.mean([r["strong"] for r in recs])),
    "strong_std": float(np.std([r["strong"] for r in recs], ddof=1)),
  }


def fmt(rec: dict | None, field: str = "overall") -> str:
  if rec is None:
    return "—"
  return f"${rec[f'{field}_mean']:.2f} \\pm {rec[f'{field}_std']:.2f}$"


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--min-seeds", type=int, default=5)
  args = ap.parse_args()

  hero_data = json.loads(HERO_JSON.read_text())
  rows = []
  for bb, bb_label in BACKBONES.items():
    lr_plain = hero_data[f"{bb}/plain"]["lr"]
    lr_glob = hero_data[f"{bb}/same_real_global"]["lr"]
    lr_spat = hero_data[f"{bb}/same_real_spatial"]["lr"]

    row = {
      "backbone": bb,
      "backbone_label": bb_label,
      "plain_10k_lr1e3": summarize_cell(
        RUNS / "all_per_image_zscore_10k_lr1e-3" / bb / "plain", args.min_seeds
      ),
      "plain_10k_bestlr": summarize_cell(
        RUNS / f"all_per_image_zscore_10k_lr{lr_plain}" / bb / "plain", args.min_seeds
      ),
      "plain_20k_lr1e3": summarize_cell(
        RUNS / "all_per_image_zscore_20k_lr1e-3" / bb / "plain", args.min_seeds
      ),
      "plain_20k_bestlr": summarize_cell(
        RUNS / "all_per_image_zscore_20k_bestlr" / bb / "plain", args.min_seeds
      ),
      "warm_frozen_global": summarize_cell(
        RUNS / "all_per_image_zscore_warm_frozen_10k_lr1e-3" / bb / "same_real_global",
        args.min_seeds,
      ),
      "warm_finetune_global": summarize_cell(
        RUNS / "all_per_image_zscore_warm_finetune_10k_lr1e-3" / bb / "same_real_global",
        args.min_seeds,
      ),
      "warm_finetune_spatial": summarize_cell(
        RUNS / "all_per_image_zscore_warm_finetune_10k_lr1e-3" / bb / "same_real_spatial",
        args.min_seeds,
      ),
      "scratch_10k_global_lr1e3": summarize_cell(
        RUNS / "all_per_image_zscore_10k_lr1e-3" / bb / "same_real_global", args.min_seeds
      ),
      "scratch_10k_global_bestlr": summarize_cell(
        RUNS / f"all_per_image_zscore_10k_lr{lr_glob}" / bb / "same_real_global", args.min_seeds
      ),
      "scratch_10k_spatial_lr1e3": summarize_cell(
        RUNS / "all_per_image_zscore_10k_lr1e-3" / bb / "same_real_spatial", args.min_seeds
      ),
      "scratch_10k_spatial_bestlr": summarize_cell(
        RUNS / f"all_per_image_zscore_10k_lr{lr_spat}" / bb / "same_real_spatial", args.min_seeds
      ),
    }
    rows.append(row)

  JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
  JSON_OUT.write_text(json.dumps(rows, indent=2))

  TEX_OUT.parent.mkdir(parents=True, exist_ok=True)
  tex = [
    "% Auto-generated by scripts/paper/table_warmstart.py -- DO NOT EDIT BY HAND",
    "\\begin{tabular}{lcccccccc}",
    "\\hline",
    "Backbone & Plain 10k & Plain 20k & Plain 20k (best LR) & Warm-Frozen Glob. & Warm-FT Glob. & Scratch Glob. & Warm-FT Concat & Scratch Concat \\\\",
    "\\hline",
  ]
  for r in rows:
    tex.append(
      f"{r['backbone_label']} & "
      f"{fmt(r['plain_10k_lr1e3'])} & "
      f"{fmt(r['plain_20k_lr1e3'])} & "
      f"{fmt(r['plain_20k_bestlr'])} & "
      f"{fmt(r['warm_frozen_global'])} & "
      f"{fmt(r['warm_finetune_global'])} & "
      f"{fmt(r['scratch_10k_global_bestlr'])} & "
      f"{fmt(r['warm_finetune_spatial'])} & "
      f"{fmt(r['scratch_10k_spatial_bestlr'])} \\\\"
    )
  tex.extend(["\\hline", "\\end{tabular}", ""])
  TEX_OUT.write_text("\n".join(tex))

  md = [
    "## 15. Compute-Matched 20,000-Step Plain Control vs. Warm-Start & From-Scratch Conditioning (Experiment E4, N=5)",
    "",
    "Because `warm_finetune` trains for $10,000$ `plain` pretraining steps (`lr=1e-3`) followed by $10,000$ conditional fine-tuning steps (`lr=1e-3`, $20,000$ total gradient steps), we compare against a compute-matched **20,000-step `plain` baseline** (`warmup_steps=1000`, $N=5$ seeds) at both `lr=1e-3` and each backbone's validation-selected best `plain` learning rate. Generated by [`scripts/paper/table_warmstart.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/table_warmstart.py) (`optics_letters/figures/tables/table_warmstart.tex`). Each cell reports Overall / Strong test accuracy (\\%, mean $\\pm$ sample std, `ddof=1`).",
    "",
    "| Backbone | `plain` 10k (`lr=1e-3`) | `plain` 20k (`lr=1e-3`) | `plain` 10k (Best LR) | `plain` 20k (Best LR) | `warm_frozen` Global (10k+10k) | `warm_finetune` Global (10k+10k) | From-Scratch Global 10k (Best LR) | `warm_finetune` Concat (10k+10k) | From-Scratch Concat 10k (Best LR) |",
    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
  ]
  for r in rows:
    cols = [
      "plain_10k_lr1e3",
      "plain_20k_lr1e3",
      "plain_10k_bestlr",
      "plain_20k_bestlr",
      "warm_frozen_global",
      "warm_finetune_global",
      "scratch_10k_global_bestlr",
      "warm_finetune_spatial",
      "scratch_10k_spatial_bestlr",
    ]
    cells = [
      "—" if r[c] is None else f"{fmt(r[c], 'overall')} / {fmt(r[c], 'strong')}" for c in cols
    ]
    md.append(f"| `{r['backbone']}` ({r['backbone_label']}) | " + " | ".join(cells) + " |")
  md.append("")
  section_text = "\n".join(md)

  md_text = RESULTS_MD.read_text()
  marker = "## 15. Compute-Matched 20,000-Step Plain Control"
  if marker in md_text:
    start_idx = md_text.index(marker)
    next_sep = md_text.find("\n---\n\n## ", start_idx + len(marker))
    tail = md_text[next_sep:] if next_sep != -1 else ""
    md_text = md_text[:start_idx].rstrip() + "\n\n" + section_text.rstrip() + tail + "\n"
  else:
    md_text = md_text.rstrip() + "\n\n---\n\n" + section_text
  RESULTS_MD.write_text(md_text)
  print(f"Wrote {TEX_OUT} and updated {RESULTS_MD}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
