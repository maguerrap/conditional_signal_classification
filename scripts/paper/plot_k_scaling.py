#!/usr/bin/env python3
"""Experiment E2: Pilot-Count Scaling K in {0, 1, 2, 3, 4} (Fixed-K, Variable-K, and Pilot Identity).

Reads (preferring `_10k_hrmix*` from queue v2, with fallback to original `_10k_*` if `--allow-original`):
  - K=0 baseline (`plain`) and K=4 baseline (`same_real_global`, `same_real_spatial`) from
    `runs/pilot_study/all_per_image_zscore_10k_hrmix/{bb}/{arm}` (or validation-best 10k run).
  - E2a Fixed-K (K in {1, 2, 3}): `runs/pilot_study/all_per_image_zscore_10k_hrmix_kfix{K}/{bb}/{arm}`
  - E2b Variable-K (K in {0, 1, 2, 3, 4}): `runs/pilot_study/all_per_image_zscore_10k_hrmix_kuni/{bb}/{arm}`
    evaluated under `eval/best_k{K}/results.h5`
  - E2c Single-pilot identity (p in {0, 1, 2, 3}): `runs/pilot_study/all_per_image_zscore_10k_hrmix_k1_p{p}/{bb}/{arm}`

Writes:
  - optics_letters/figures/k_scaling/k_scaling.pdf and .png
  - optics_letters/figures/tables/table_k_fixed.tex
  - optics_letters/figures/tables/table_k_variable.tex
  - optics_letters/figures/tables/table_k_identity.tex
  - optics_letters/figures/k_scaling/k_scaling_data.json
  - Updates docs/PILOT_HYPOTHESIS_RESULTS.md with Section 13 (10k, N=5 K-scaling & pilot identity)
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
  HERO_BACKBONES,
  ROOT,
  RUNS,
  STRONG,
  set_style,
)

HERO_JSON = ROOT / "optics_letters" / "figures" / "hero" / "hero_data.json"
OUT_DIR = ROOT / "optics_letters" / "figures" / "k_scaling"
TABLES_DIR = ROOT / "optics_letters" / "figures" / "tables"
RESULTS_MD = ROOT / "docs" / "PILOT_HYPOTHESIS_RESULTS.md"


def read_eval(run: Path, subname: str = "best") -> dict | None:
  h5_path = run / "eval" / subname / "results.h5"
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
  return {"overall": overall, "strong": float(np.mean(acc[STRONG])), "acc": acc}


def summarize_dir(arm_dir: Path, subname: str = "best", min_seeds: int = 5) -> dict | None:
  if not arm_dir.exists():
    return None
  seeds = []
  for seed_dir in sorted(arm_dir.glob("seed*")):
    cands = [
      p
      for p in seed_dir.iterdir()
      if (p / "DONE").exists()
      and (p / "eval" / subname / "results.h5").exists()
      and (p / "summary.json").exists()
    ]
    if cands:
      seeds.append(max(cands, key=lambda p: p.stat().st_mtime))
  recs = [read_eval(r, subname=subname) for r in seeds]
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


def summarize_first_available(
  arm_dirs: list[Path], subname: str = "best", min_seeds: int = 5
) -> dict | None:
  for d in arm_dirs:
    res = summarize_dir(d, subname=subname, min_seeds=min_seeds)
    if res is not None:
      return res
  return None


def fmt(rec: dict | None, field: str = "overall") -> str:
  if rec is None:
    return "—"
  return f"${rec[f'{field}_mean']:.2f} \\pm {rec[f'{field}_std']:.2f}$"


def plot_k_curves(fixed_k: dict, var_k: dict, out_dir: Path) -> None:
  set_style()
  top6 = list(HERO_BACKBONES)
  palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
  fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)

  for ax_idx, (arm, title) in enumerate(
    [
      ("same_real_spatial", "Same-realization spatial (concat)"),
      ("same_real_global", "Same-realization global (FiLM / AdaLN)"),
    ]
  ):
    ax = axes[ax_idx]
    for c_idx, bb in enumerate(top6):
      color = palette[c_idx]
      ks, ys = [], []
      for k in range(5):
        rec = fixed_k.get((bb, arm, k))
        if rec is not None:
          ks.append(k)
          ys.append(rec["strong_mean"])
      if ks:
        ax.plot(ks, ys, "-o", color=color, label=BACKBONES[bb], lw=1.1, markersize=3.0)

      v_ks, v_ys = [], []
      for k in range(1, 5):
        rec = var_k.get((bb, arm, k))
        if rec is not None:
          v_ks.append(k)
          v_ys.append(rec["strong_mean"])
      if v_ks:
        ax.plot(v_ks, v_ys, "--s", color=color, alpha=0.65, lw=0.8, markersize=2.2)

    ax.set_title(f"({'ab'[ax_idx]})", fontsize=7, fontweight="bold", loc="left")
    ax.set_xlabel("Number of pilots $K$ ($K=0$: plain baseline)")
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlim(-0.15, 4.15)
    ax.set_ylim(28, 101.5)
    ax.grid(True, color="0.9", lw=0.4)
    if ax_idx == 0:
      ax.set_ylabel(r"Strong-turbulence test accuracy (%)")
      ax.legend(loc="lower right", ncol=2, frameon=False)
    else:
      from matplotlib.lines import Line2D
      ax.legend(handles=[Line2D([], [], color="0.3", ls="-", marker="o", ms=3.0, lw=1.1,
                                label="Separate model per $K$"),
                         Line2D([], [], color="0.3", ls="--", marker="s", ms=2.2, lw=0.8, alpha=0.65,
                                label="One model, random $K$ in training")],
                loc="lower right", frameon=False)

  fig.tight_layout()
  out_dir.mkdir(parents=True, exist_ok=True)
  for ext in ("pdf", "png"):
    fig.savefig(out_dir / f"k_scaling.{ext}")
  plt.close(fig)


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--min-seeds", type=int, default=5)
  args = ap.parse_args()

  hero_data = json.loads(HERO_JSON.read_text())
  fixed_k: dict = {}
  var_k: dict = {}
  id_k1: dict = {}

  for bb in BACKBONES:
    lr_plain = hero_data[f"{bb}/plain"]["lr"]
    plain_rec = summarize_first_available(
      [
        RUNS / "all_per_image_zscore_10k_hrmix" / bb / "plain",
        RUNS / f"all_per_image_zscore_10k_lr{lr_plain}" / bb / "plain",
      ],
      subname="best",
      min_seeds=args.min_seeds,
    )
    for arm in ("same_real_global", "same_real_spatial"):
      fixed_k[(bb, arm, 0)] = plain_rec
      for k in (1, 2, 3):
        fixed_k[(bb, arm, k)] = summarize_first_available(
          [
            RUNS / f"all_per_image_zscore_10k_hrmix_kfix{k}" / bb / arm,
            RUNS / f"all_per_image_zscore_10k_kfix{k}" / bb / arm,
          ],
          subname="best",
          min_seeds=args.min_seeds,
        )
      lr_arm = hero_data[f"{bb}/{arm}"]["lr"]
      fixed_k[(bb, arm, 4)] = summarize_first_available(
        [
          RUNS / "all_per_image_zscore_10k_hrmix" / bb / arm,
          RUNS / f"all_per_image_zscore_10k_lr{lr_arm}" / bb / arm,
        ],
        subname="best",
        min_seeds=args.min_seeds,
      )
      for k in range(5):
        var_k[(bb, arm, k)] = summarize_first_available(
          [
            RUNS / "all_per_image_zscore_10k_hrmix_kuni" / bb / arm,
            RUNS / "all_per_image_zscore_10k_kuni" / bb / arm,
          ],
          subname=f"best_k{k}",
          min_seeds=args.min_seeds,
        )
      for p in range(4):
        id_k1[(bb, arm, p)] = summarize_first_available(
          [
            RUNS / f"all_per_image_zscore_10k_hrmix_k1_p{p}" / bb / arm,
            RUNS / f"all_per_image_zscore_10k_k1_p{p}" / bb / arm,
          ],
          subname="best",
          min_seeds=args.min_seeds,
        )

  OUT_DIR.mkdir(parents=True, exist_ok=True)
  TABLES_DIR.mkdir(parents=True, exist_ok=True)
  plot_k_curves(fixed_k, var_k, OUT_DIR)

  serializable = {
    "fixed_k": {f"{bb}/{arm}/k{k}": v for (bb, arm, k), v in fixed_k.items() if v is not None},
    "var_k": {f"{bb}/{arm}/k{k}": v for (bb, arm, k), v in var_k.items() if v is not None},
    "pilot_identity": {f"{bb}/{arm}/p{p}": v for (bb, arm, p), v in id_k1.items() if v is not None},
  }
  (OUT_DIR / "k_scaling_data.json").write_text(json.dumps(serializable, indent=2))

  for tag_name, store, fname in [
    ("Fixed-K", fixed_k, "table_k_fixed.tex"),
    ("Variable-K", var_k, "table_k_variable.tex"),
  ]:
    tex = [
      f"% Auto-generated by scripts/paper/plot_k_scaling.py ({tag_name}) -- DO NOT EDIT BY HAND",
      "% Note: for channel_concat with K<4 in Fixed-K, _pilot_references selects the first K pilots",
      "% in fixed order (LG_{0,1}, LG_{1,4}, LG_{0,-6}, LG_{1,9}); set-encoder arms draw a random subset.",
      "\\begin{tabular}{llccccc}",
      "\\hline",
      "Backbone & Arm & $K=0$ & $K=1$ & $K=2$ & $K=3$ & $K=4$ \\\\",
      "\\hline",
    ]
    for bb, bb_label in BACKBONES.items():
      for arm in ("same_real_spatial", "same_real_global"):
        cells = [fmt(store.get((bb, arm, k)), "overall") for k in range(5)]
        tex.append(f"{bb_label} & {arm} & " + " & ".join(cells) + " \\\\")
    tex.extend(["\\hline", "\\end{tabular}", ""])
    (TABLES_DIR / fname).write_text("\n".join(tex))

  tex_id = [
    "% Auto-generated by scripts/paper/plot_k_scaling.py (E2c Single-Pilot Identity) -- DO NOT EDIT BY HAND",
    "\\begin{tabular}{llcccc}",
    "\\hline",
    "Backbone & Arm & Pilot 0 ($\\text{LG}_{0,1}$) & Pilot 1 ($\\text{LG}_{1,4}$) & Pilot 2 ($\\text{LG}_{0,-6}$) & Pilot 3 ($\\text{LG}_{1,9}$) \\\\",
    "\\hline",
  ]
  for bb, bb_label in BACKBONES.items():
    for arm in ("same_real_spatial", "same_real_global"):
      if any(id_k1.get((bb, arm, p)) is not None for p in range(4)):
        cells = [fmt(id_k1.get((bb, arm, p)), "overall") for p in range(4)]
        tex_id.append(f"{bb_label} & {arm} & " + " & ".join(cells) + " \\\\")
  tex_id.extend(["\\hline", "\\end{tabular}", ""])
  (TABLES_DIR / "table_k_identity.tex").write_text("\n".join(tex_id))

  md = [
    "## 13. Pilot-Count Scaling $K \\in \\{0, 1, 2, 3, 4\\}$ & Single-Pilot Identity (Experiment E2, 10k, N=5, val-selected)",
    "",
    "> [!IMPORTANT]",
    "> **Pilot selection convention for $K < 4$:** In Fixed-$K$ (E2a) and Variable-$K$ (E2b), `channel_concat` (`same_real_spatial`) takes the **first $K$ pilots in fixed basis order** ($\\text{LG}_{0,1}$, then $\\text{LG}_{1,4}$, then $\\text{LG}_{0,-6}$, then $\\text{LG}_{1,9}$), so $K=1$ `same_real_spatial` uses only the $\\text{LG}_{0,1}$ pilot. Set-encoder arms (`same_real_global`) draw a uniform random subset of $K$ pilots. Experiment E2c (Section 13.3) isolates each individual basis pilot $p \\in \\{0, 1, 2, 3\\}$ at $K=1$ for both arms.",
    "",
    "### 13.1 Fixed-$K$ Dedicated Models (`CSC_PILOT_K_MAX=K, k_train=fixed`, 10k steps, $N=5$ seeds, val-selected LR)",
    "",
    "| Backbone | Arm | $K=0$ (`plain`, Overall / Strong) | $K=1$ (Overall / Strong) | $K=2$ (Overall / Strong) | $K=3$ (Overall / Strong) | $K=4$ (Overall / Strong) |",
    "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
  ]
  for bb, bb_label in BACKBONES.items():
    for arm in ("same_real_spatial", "same_real_global"):
      cells = []
      for k in range(5):
        r = fixed_k.get((bb, arm, k))
        cells.append("—" if r is None else f"{fmt(r, 'overall')} / {fmt(r, 'strong')}")
      md.append(f"| `{bb}` ({bb_label}) | `{arm}` | " + " | ".join(cells) + " |")

  md.extend(
    [
      "",
      "### 13.2 Variable-$K$ Models Evaluated at $K \\in \\{0, 1, 2, 3, 4\\}$ (`k_train=uniform`, 10k steps, $N=5$ seeds, val-selected LR)",
      "",
      "| Backbone | Arm | $K=0$ (All-Masked, Overall / Strong) | $K=1$ (Overall / Strong) | $K=2$ (Overall / Strong) | $K=3$ (Overall / Strong) | $K=4$ (Overall / Strong) |",
      "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
  )
  for bb, bb_label in BACKBONES.items():
    for arm in ("same_real_spatial", "same_real_global"):
      cells = []
      for k in range(5):
        r = var_k.get((bb, arm, k))
        cells.append("—" if r is None else f"{fmt(r, 'overall')} / {fmt(r, 'strong')}")
      md.append(f"| `{bb}` ({bb_label}) | `{arm}` | " + " | ".join(cells) + " |")

  md.extend(
    [
      "",
      "### 13.3 Single-Pilot Mode Identity ($K=1$ Fixed to Each Basis Mode $p \\in \\{0, 1, 2, 3\\}$, 10k steps, $N=5$ seeds)",
      "",
      "| Backbone | Arm | Pilot 0: $\\text{LG}_{0,1}$ (Overall / Strong) | Pilot 1: $\\text{LG}_{1,4}$ (Overall / Strong) | Pilot 2: $\\text{LG}_{0,-6}$ (Overall / Strong) | Pilot 3: $\\text{LG}_{1,9}$ (Overall / Strong) |",
      "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
  )
  for bb, bb_label in BACKBONES.items():
    for arm in ("same_real_spatial", "same_real_global"):
      if any(id_k1.get((bb, arm, p)) is not None for p in range(4)):
        cells = []
        for p in range(4):
          r = id_k1.get((bb, arm, p))
          cells.append("—" if r is None else f"{fmt(r, 'overall')} / {fmt(r, 'strong')}")
        md.append(f"| `{bb}` ({bb_label}) | `{arm}` | " + " | ".join(cells) + " |")

  md.append("")
  section_text = "\n".join(md)
  md_text = RESULTS_MD.read_text()
  marker = "## 13. Pilot-Count Scaling"
  if marker in md_text:
    start_idx = md_text.index(marker)
    next_sep = md_text.find("\n---\n\n## ", start_idx + len(marker))
    tail = md_text[next_sep:] if next_sep != -1 else ""
    md_text = md_text[:start_idx].rstrip() + "\n\n" + section_text.rstrip() + tail + "\n"
  else:
    md_text = md_text.rstrip() + "\n\n---\n\n" + section_text
  RESULTS_MD.write_text(md_text)
  print(f"Wrote {OUT_DIR / 'k_scaling.pdf'} and updated {RESULTS_MD}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
