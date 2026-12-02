#!/usr/bin/env python3
"""Experiment E5: Shuffled-Pilot Null Test (10k steps, N=5 seeds, validation-selected LR).

Evaluates the validation-best 10,000-step `same_real_global` and `same_real_spatial` checkpoints
across all 10 backbones with batch-deranged pilots (`--shuffle-pilots`, `eval/best_shuffled/results.h5`),
comparing against unshuffled (`eval/best/results.h5`) and `plain`.

Writes:
  - optics_letters/figures/tables/table_null.tex
  - optics_letters/figures/table_null.json
  - Updates docs/PILOT_HYPOTHESIS_RESULTS.md
"""

from __future__ import annotations

import argparse
import json
import subprocess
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

TEX_OUT = ROOT / "optics_letters" / "figures" / "tables" / "table_null.tex"
JSON_OUT = ROOT / "optics_letters" / "figures" / "table_null.json"
RESULTS_MD = ROOT / "docs" / "PILOT_HYPOTHESIS_RESULTS.md"


def _read_run_lr(run: Path) -> str:
  cfg_path = run / "config.json"
  if cfg_path.is_file():
    peak = json.loads(cfg_path.read_text())["optim"]["schedule"]["peak"]
    return f"{float(peak):g}"
  return "unknown"


def read_eval_subdir(run: Path, subname: str = "best") -> dict | None:
  h5_path = run / "eval" / subname / "results.h5"
  if not h5_path.is_file():
    return None
  acc = np.full(len(CN2), np.nan)
  with h5py.File(h5_path, "r") as f:
    table = f["table"][:]
    overall = float(f["scalars/lg15/res50_bin20/test/all_cn2/accuracy"][()]) * 100.0
  for row in table:
    ds = row["dataset"].decode() if isinstance(row["dataset"], bytes) else row["dataset"]
    if "/cn2_" not in ds:
      continue
    i = int(np.argmin(np.abs(np.log(CN2) - np.log(row["cn2"]))))
    metric = row["metric"].decode() if isinstance(row["metric"], bytes) else row["metric"]
    if metric == "accuracy":
      acc[i] = float(row["value"]) * 100.0
  return {
    "overall": overall,
    "strong": float(np.mean(acc[STRONG])),
    "acc": acc,
  }


def collect_best_lr_runs() -> list[Path]:
  run_dirs: list[Path] = []
  for bb in BACKBONES:
    for arm in ("same_real_global", "same_real_spatial"):
      arm_dir = RUNS / "all_per_image_zscore_10k_hrmix" / bb / arm
      run_dirs.extend(_latest_finished_run_per_seed(arm_dir))
  return run_dirs


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--run-eval", action="store_true", help="run eval_many.py --shuffle-pilots first")
  ap.add_argument("--gpus", default="0-15")
  ap.add_argument("--jobs-per-gpu", type=int, default=2)
  args = ap.parse_args()

  if args.run_eval:
    run_dirs = collect_best_lr_runs()
    cmd = [
      sys.executable,
      str(ROOT / "scripts" / "paper" / "eval_many.py"),
      "--manifest",
      str(ROOT / "data" / "v2" / "study50_pilots_hrmix" / "manifest.json"),
      "--name",
      "best_shuffled",
      "--shuffle-pilots",
      "--gpus",
      args.gpus,
      "--jobs-per-gpu",
      str(args.jobs_per_gpu),
      "--runs",
      *[str(p) for p in run_dirs],
    ]
    subprocess.run(cmd, check=True)

  rows = []
  for bb, bb_label in BACKBONES.items():
    row: dict = {"backbone": bb, "backbone_label": bb_label}
    for arm in ("plain", "same_real_global", "same_real_spatial"):
      arm_dir = RUNS / "all_per_image_zscore_10k_hrmix" / bb / arm
      seeds = _latest_finished_run_per_seed(arm_dir)
      recs = [read_eval_subdir(r, "best") for r in seeds]
      recs = [r for r in recs if r is not None]
      if len(recs) < 5:
        raise RuntimeError(f"Missing best eval for {bb}/{arm} in {arm_dir}: found {len(recs)}/5")
      lr = _read_run_lr(seeds[0])
      row[f"{arm}_lr"] = lr
      row[f"{arm}_overall_mean"] = float(np.mean([r["overall"] for r in recs]))
      row[f"{arm}_overall_std"] = float(np.std([r["overall"] for r in recs], ddof=1))
      row[f"{arm}_strong_mean"] = float(np.mean([r["strong"] for r in recs]))
      row[f"{arm}_strong_std"] = float(np.std([r["strong"] for r in recs], ddof=1))

      if arm != "plain":
        shuf_recs = [read_eval_subdir(r, "best_shuffled") for r in seeds]
        shuf_recs = [r for r in shuf_recs if r is not None]
        if len(shuf_recs) < 5:
          raise RuntimeError(
            f"Missing best_shuffled eval for {bb}/{arm} at lr={lr}: found {len(shuf_recs)}/5"
          )
        row[f"{arm}_shuf_overall_mean"] = float(np.mean([r["overall"] for r in shuf_recs]))
        row[f"{arm}_shuf_overall_std"] = float(np.std([r["overall"] for r in shuf_recs], ddof=1))
        row[f"{arm}_shuf_strong_mean"] = float(np.mean([r["strong"] for r in shuf_recs]))
        row[f"{arm}_shuf_strong_std"] = float(np.std([r["strong"] for r in shuf_recs], ddof=1))
    rows.append(row)

  JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
  JSON_OUT.write_text(json.dumps(rows, indent=2))

  TEX_OUT.parent.mkdir(parents=True, exist_ok=True)
  tex = [
    "% Auto-generated by scripts/paper/table_null.py -- DO NOT EDIT BY HAND",
    "\\begin{tabular}{lccccc}",
    "\\hline",
    "Backbone & No pilots & \\multicolumn{2}{c}{Global (FiLM/AdaLN-Zero)} & \\multicolumn{2}{c}{Channel concat} \\\\",
    " & & Matched & Shuffled & Matched & Shuffled \\\\",
    "\\hline",
  ]
  for r in rows:
    tex.append(
      f"{r['backbone_label']} & "
      f"${r['plain_overall_mean']:.2f} \\pm {r['plain_overall_std']:.2f}$ & "
      f"${r['same_real_global_overall_mean']:.2f} \\pm {r['same_real_global_overall_std']:.2f}$ & "
      f"${r['same_real_global_shuf_overall_mean']:.2f} \\pm {r['same_real_global_shuf_overall_std']:.2f}$ & "
      f"${r['same_real_spatial_overall_mean']:.2f} \\pm {r['same_real_spatial_overall_std']:.2f}$ & "
      f"${r['same_real_spatial_shuf_overall_mean']:.2f} \\pm {r['same_real_spatial_shuf_overall_std']:.2f}$ \\\\"
    )
  tex.extend(["\\hline", "\\end{tabular}", ""])
  TEX_OUT.write_text("\n".join(tex))

  md_lines = [
    "## 11. Shuffled-Pilot Null Test (Experiment E5, 10k, N=5, val-selected)",
    "",
    "To verify that the gains of `same_real_global` (`FiLM` / `AdaLN-Zero`) and `same_real_spatial` (`channel_concat`) require pilots that traversed the *same* turbulence realization $\\delta n(x, y, z)$ as the target symbol (rather than merely providing extra network activations or shard-level $C_n^2$ statistics), we evaluated all 100 validation-selected 10,000-step checkpoints ($10\\text{ backbones} \\times 2\\text{ arms} \\times 5\\text{ seeds}$) under a batch-deranged pilot permutation (`csc-eval --shuffle-pilots`, ensuring $\\text{realization\\_id}(\\pi(i)) \\ne \\text{realization\\_id}(i)$ for every sample in every evaluation batch). Generated by [`scripts/paper/table_null.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/table_null.py) (`optics_letters/figures/tables/table_null.tex`).",
    "",
    "| Backbone | `plain` Overall / Strong (\\%) | `same_real_global` Matched Overall / Strong (\\%) | `same_real_global` **Shuffled** Overall / Strong (\\%) | `same_real_spatial` Matched Overall / Strong (\\%) | `same_real_spatial` **Shuffled** Overall / Strong (\\%) |",
    "| :--- | :---: | :---: | :---: | :---: | :---: |",
  ]
  for r in rows:
    md_lines.append(
      f"| `{r['backbone']}` ({r['backbone_label']}) | "
      f"${r['plain_overall_mean']:.2f} \\pm {r['plain_overall_std']:.2f}$ / ${r['plain_strong_mean']:.2f} \\pm {r['plain_strong_std']:.2f}$ | "
      f"**${r['same_real_global_overall_mean']:.2f} \\pm {r['same_real_global_overall_std']:.2f}$** / **${r['same_real_global_strong_mean']:.2f} \\pm {r['same_real_global_strong_std']:.2f}$** | "
      f"${r['same_real_global_shuf_overall_mean']:.2f} \\pm {r['same_real_global_shuf_overall_std']:.2f}$ / ${r['same_real_global_shuf_strong_mean']:.2f} \\pm {r['same_real_global_shuf_strong_std']:.2f}$ | "
      f"**${r['same_real_spatial_overall_mean']:.2f} \\pm {r['same_real_spatial_overall_std']:.2f}$** / **${r['same_real_spatial_strong_mean']:.2f} \\pm {r['same_real_spatial_strong_std']:.2f}$** | "
      f"${r['same_real_spatial_shuf_overall_mean']:.2f} \\pm {r['same_real_spatial_shuf_overall_std']:.2f}$ / ${r['same_real_spatial_shuf_strong_mean']:.2f} \\pm {r['same_real_spatial_shuf_strong_std']:.2f}$ |"
    )
  md_lines.append("")
  section_text = "\n".join(md_lines)

  md_text = RESULTS_MD.read_text()
  marker = "## 11. Shuffled-Pilot Null Test"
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
