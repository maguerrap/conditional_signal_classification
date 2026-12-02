#!/usr/bin/env python3
"""Experiment E1: Mechanism & Stage-Placement Ablations (10k steps, N=5 seeds, lr=1e-3 + best-LR).

Reads 10,000-step 5-seed evaluations from `runs/pilot_study/all_per_image_zscore_10k_lr*` across:
  - Core & Mechanism arms (all 10 backbones):
      `plain`, `same_cn2_global`, `same_cn2_spatial`,
      `same_real_global` (all stages), `same_real_global_first`, `same_real_global_mid`, `same_real_global_last`,
      `same_real_lora`, `same_real_bn_adapt`, `same_real_spatial` (`channel_concat`)
  - ViT attention-native arms (`vit`):
      `same_real_xattn_rope`, `same_real_token_concat`, `same_cn2_xattn_rope`

Writes:
  - optics_letters/figures/mechanisms/mechanisms.pdf and .png (strip plot of strong-turbulence accuracy per mechanism)
  - optics_letters/figures/tables/table_mechanisms.tex
  - optics_letters/figures/tables/table_stages.tex
  - optics_letters/figures/mechanisms/mechanisms_data.json
  - Updates docs/PILOT_HYPOTHESIS_RESULTS.md with Section 12 (10k, N=5 mechanism & stage tables)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.paper.plot_hero import (
  BACKBONES,
  CN2,
  LRS,
  ROOT,
  RUNS,
  STRONG,
  _latest_finished_run_per_seed,
  set_style,
)

OUT_DIR = ROOT / "optics_letters" / "figures" / "mechanisms"
TABLES_DIR = ROOT / "optics_letters" / "figures" / "tables"
RESULTS_MD = ROOT / "docs" / "PILOT_HYPOTHESIS_RESULTS.md"

MECH_ARMS = [
  ("plain", "No pilots (plain)", "#000000"),
  ("same_cn2_global", r"Same-$C_n^2$ global (FiLM/AdaLN)", "#7F7F7F"),
  ("same_cn2_spatial", r"Same-$C_n^2$ spatial (concat)", "#999999"),
  ("same_real_bn_adapt", "Same-realization BN-Adapt", "#CC79A7"),
  ("same_real_lora", "Same-realization Low-Rank (LoRA)", "#56B4E9"),
  ("same_real_global_last", "Same-realization FiLM/AdaLN (last stage)", "#009E73"),
  ("same_real_global_mid", "Same-realization FiLM/AdaLN (mid stage)", "#E69F00"),
  ("same_real_global_first", "Same-realization FiLM/AdaLN (first stage)", "#0072B2"),
  ("same_real_global", "Same-realization FiLM/AdaLN (all stages)", "#004D80"),
  ("same_real_spatial", "Same-realization spatial (concat)", "#D55E00"),
]

VIT_EXTRA_ARMS = [
  ("same_cn2_xattn_rope", r"Same-$C_n^2$ Cross-Attn (RoPE)"),
  ("same_real_xattn_rope", "Same-realization Cross-Attn (RoPE)"),
  ("same_real_token_concat", "Same-realization Token Concat"),
]


def read_run_metrics(run: Path) -> dict | None:
  s_path = run / "summary.json"
  h5_path = run / "eval" / "best" / "results.h5"
  if not (s_path.is_file() and h5_path.is_file()):
    return None
  val = float(json.loads(s_path.read_text())["best_value"]) * 100.0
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
  return {"val": val, "overall": overall, "strong": float(np.mean(acc[STRONG])), "acc": acc}


def select_cell(bb: str, arm: str, lrs: tuple[str, ...] = ("1e-3",), min_seeds: int = 5) -> dict | None:
  best = None
  for lr in lrs:
    arm_dir = RUNS / f"all_per_image_zscore_10k_lr{lr}" / bb / arm
    if not arm_dir.exists():
      continue
    recs = [read_run_metrics(r) for r in _latest_finished_run_per_seed(arm_dir)]
    recs = [r for r in recs if r is not None]
    if len(recs) < min_seeds:
      continue
    val = float(np.mean([r["val"] for r in recs]))
    if best is None or val > best["val"]:
      best = {
        "lr": lr,
        "n": len(recs),
        "val": val,
        "overall_mean": float(np.mean([r["overall"] for r in recs])),
        "overall_std": float(np.std([r["overall"] for r in recs], ddof=1)),
        "strong_mean": float(np.mean([r["strong"] for r in recs])),
        "strong_std": float(np.std([r["strong"] for r in recs], ddof=1)),
      }
  return best


def plot_strip(data_lr1e3: dict, out_dir: Path) -> None:
  set_style()
  fig, ax = plt.subplots(figsize=(3.45, 2.55))  # single-column Optics Letters width
  y_positions = np.arange(len(MECH_ARMS))
  rng = np.random.default_rng(0)

  for y_idx, (arm, label, color) in enumerate(MECH_ARMS):
    vals = [
      data_lr1e3[(bb, arm)]["strong_mean"]
      for bb in BACKBONES
      if (bb, arm) in data_lr1e3 and data_lr1e3[(bb, arm)] is not None
    ]
    if not vals:
      continue
    jitter = rng.uniform(-0.16, 0.16, size=len(vals))
    ax.scatter(
      vals,
      np.full(len(vals), y_idx) + jitter,
      color=color,
      s=14,
      alpha=0.82,
      edgecolors="white",
      linewidths=0.3,
      zorder=3,
    )
    med = float(np.median(vals))
    ax.plot([med, med], [y_idx - 0.28, y_idx + 0.28], color=color, lw=1.6, zorder=4)

  ax.set_yticks(y_positions)
  ax.set_yticklabels([label for _, label, _ in MECH_ARMS], fontsize=6)
  ax.set_xlabel(r"Strong-turbulence test accuracy (%, top 4 $C_n^2$ levels)")
  ax.set_xlim(50, 101)
  ax.grid(axis="x", color="0.9", lw=0.4, zorder=0)
  fig.tight_layout()
  out_dir.mkdir(parents=True, exist_ok=True)
  for ext in ("pdf", "png"):
    fig.savefig(out_dir / f"mechanisms.{ext}")
  plt.close(fig)


def fmt_cell(rec: dict | None, field: str = "overall") -> str:
  if rec is None:
    return "—"
  return f"${rec[f'{field}_mean']:.2f} \\pm {rec[f'{field}_std']:.2f}$"


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--min-seeds", type=int, default=5)
  ap.add_argument(
    "--legacy-aliased",
    action="store_true",
    help="explicitly opt in to running against the legacy aliased 500x500 Wave-5 runs",
  )
  args = ap.parse_args()
  if not args.legacy_aliased:
    raise SystemExit(
      "Refusing to run scripts/paper/plot_mechanisms.py without --legacy-aliased: "
      "Wave-5 mechanism ablations were only run on the legacy aliased `study50_pilots` "
      "500x500 dataset (`all_per_image_zscore_10k_lr*`) and are excluded from the "
      "`study50_pilots_hrmix` paper artifacts."
    )

  data_lr1e3: dict = {}
  data_bestlr: dict = {}
  for bb in BACKBONES:
    for arm, *_ in MECH_ARMS:
      data_lr1e3[(bb, arm)] = select_cell(bb, arm, lrs=("1e-3",), min_seeds=args.min_seeds)
      data_bestlr[(bb, arm)] = select_cell(bb, arm, lrs=LRS, min_seeds=args.min_seeds)

  vit_extra: dict = {}
  for arm, label in VIT_EXTRA_ARMS:
    vit_extra[arm] = select_cell("vit", arm, lrs=("1e-3",), min_seeds=args.min_seeds)

  OUT_DIR.mkdir(parents=True, exist_ok=True)
  TABLES_DIR.mkdir(parents=True, exist_ok=True)

  serializable = {
    "lr1e3": {f"{bb}/{arm}": v for (bb, arm), v in data_lr1e3.items() if v is not None},
    "bestlr": {f"{bb}/{arm}": v for (bb, arm), v in data_bestlr.items() if v is not None},
    "vit_extra_lr1e3": {k: v for k, v in vit_extra.items() if v is not None},
  }
  (OUT_DIR / "mechanisms_data.json").write_text(json.dumps(serializable, indent=2))
  plot_strip(data_lr1e3, OUT_DIR)

  mech_cols = [
    "plain",
    "same_cn2_global",
    "same_cn2_spatial",
    "same_real_bn_adapt",
    "same_real_lora",
    "same_real_global",
    "same_real_spatial",
  ]
  tex_m = [
    "% Auto-generated by scripts/paper/plot_mechanisms.py -- DO NOT EDIT BY HAND",
    "\\begin{tabular}{lccccccc}",
    "\\hline",
    "Backbone & Plain & Same-$C_n^2$ Glob. & Same-$C_n^2$ Spat. & BN-Adapt & LoRA & FiLM/AdaLN & Concat \\\\",
    "\\hline",
  ]
  for bb, bb_label in BACKBONES.items():
    cells = [fmt_cell(data_lr1e3.get((bb, a)), "overall") for a in mech_cols]
    tex_m.append(f"{bb_label} & " + " & ".join(cells) + " \\\\")
  tex_m.extend(["\\hline", "\\end{tabular}", ""])
  (TABLES_DIR / "table_mechanisms.tex").write_text("\n".join(tex_m))

  stage_cols = [
    "plain",
    "same_real_global_first",
    "same_real_global_mid",
    "same_real_global_last",
    "same_real_global",
    "same_real_spatial",
  ]
  tex_s = [
    "% Auto-generated by scripts/paper/plot_mechanisms.py -- DO NOT EDIT BY HAND",
    "\\begin{tabular}{lcccccc}",
    "\\hline",
    "Backbone & Plain & First Stage & Mid Stage & Last Stage & All Stages & Concat \\\\",
    "\\hline",
  ]
  for bb, bb_label in BACKBONES.items():
    cells = [fmt_cell(data_lr1e3.get((bb, a)), "overall") for a in stage_cols]
    tex_s.append(f"{bb_label} & " + " & ".join(cells) + " \\\\")
  tex_s.extend(["\\hline", "\\end{tabular}", ""])
  (TABLES_DIR / "table_stages.tex").write_text("\n".join(tex_s))

  md = [
    "## 12. Conditioning Mechanisms & Stage-Selective Modulation (Experiment E1, 10k, N=5, lr=1e-3)",
    "",
    "All values below are computed from the 10,000-step 5-seed Wave 5 evaluations (`runs/pilot_study/all_per_image_zscore_10k_lr1e-3/**/eval/best/results.h5`) by [`scripts/paper/plot_mechanisms.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/plot_mechanisms.py). Each cell reports overall (`test/all_cn2`) / strong-turbulence (top 4 $C_n^2$ levels) test accuracy (\\%, mean $\\pm$ sample std, `ddof=1`, $N=5$ seeds).",
    "",
    "### 12.1 Mechanism Ablation Across All 10 Backbones (`10,000 steps, lr=1e-3, N=5 seeds`)",
    "",
    "| Backbone | `plain` (Overall / Strong) | `same_cn2_global` (Overall / Strong) | `same_cn2_spatial` (Overall / Strong) | `same_real_bn_adapt` (Overall / Strong) | `same_real_lora` (Overall / Strong) | `same_real_global` (Overall / Strong) | `same_real_spatial` (Overall / Strong) |",
    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
  ]
  for bb, bb_label in BACKBONES.items():
    cells = []
    for a in mech_cols:
      r = data_lr1e3.get((bb, a))
      cells.append("—" if r is None else f"{fmt_cell(r, 'overall')} / {fmt_cell(r, 'strong')}")
    md.append(f"| `{bb}` ({bb_label}) | " + " | ".join(cells) + " |")

  md.extend(
    [
      "",
      "### 12.2 Stage-Selective Feature Modulation (`first`, `mid`, `last`, `all`, `10,000 steps, lr=1e-3, N=5 seeds`)",
      "",
      "| Backbone | `plain` (Overall / Strong) | `same_real_global_first` (Overall / Strong) | `same_real_global_mid` (Overall / Strong) | `same_real_global_last` (Overall / Strong) | `same_real_global` (`all`, Overall / Strong) | `same_real_spatial` (Overall / Strong) |",
      "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
  )
  for bb, bb_label in BACKBONES.items():
    cells = []
    for a in stage_cols:
      r = data_lr1e3.get((bb, a))
      cells.append("—" if r is None else f"{fmt_cell(r, 'overall')} / {fmt_cell(r, 'strong')}")
    md.append(f"| `{bb}` ({bb_label}) | " + " | ".join(cells) + " |")

  md.extend(
    [
      "",
      "### 12.3 ViT Attention-Native Conditioning (`xattn_rope` and `token_concat`, `10,000 steps, lr=1e-3, N=5 seeds`)",
      "",
      "| ViT Conditioning Arm | Overall Test Accuracy (\\%) | Strong-Turbulence Test Accuracy (\\%) |",
      "| :--- | :---: | :---: |",
    ]
  )
  for a in ["plain", "same_cn2_global", "same_cn2_spatial", "same_real_lora", "same_real_global", "same_real_spatial"]:
    r = data_lr1e3.get(("vit", a))
    if r is not None:
      md.append(f"| `vit / {a}` | {fmt_cell(r, 'overall')} | {fmt_cell(r, 'strong')} |")
  for a, label in VIT_EXTRA_ARMS:
    r = vit_extra.get(a)
    if r is not None:
      md.append(f"| `vit / {a}` ({label}) | {fmt_cell(r, 'overall')} | {fmt_cell(r, 'strong')} |")
  md.append("")
  section_text = "\n".join(md)

  md_text = RESULTS_MD.read_text()
  marker = "## 12. Conditioning Mechanisms & Stage-Selective Modulation"
  if marker in md_text:
    start_idx = md_text.index(marker)
    next_sep = md_text.find("\n---\n\n## ", start_idx + len(marker))
    tail = md_text[next_sep:] if next_sep != -1 else ""
    md_text = md_text[:start_idx].rstrip() + "\n\n" + section_text.rstrip() + tail + "\n"
  else:
    md_text = md_text.rstrip() + "\n\n---\n\n" + section_text
  RESULTS_MD.write_text(md_text)
  print(f"Wrote {OUT_DIR / 'mechanisms.pdf'}, {TABLES_DIR / 'table_mechanisms.tex'}, and updated {RESULTS_MD}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
