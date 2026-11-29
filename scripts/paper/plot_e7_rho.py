#!/usr/bin/env python3
"""Experiment E7: Partial Channel Decorrelation rho in {0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0}.

Reads:
  1. E7a (Zero-shot evaluation of rho=1 models on decorrelated test shards):
     `runs/pilot_study/all_per_image_zscore_10k_hrmix/{bb}/{arm}` evaluated under:
     - `eval/best_rho{rho}/results.h5` for rho in {0, 0.25, 0.5, 0.75, 0.9, 0.95}
     - `eval/best/results.h5` for rho = 1.0
  2. E7b (Models retrained directly on decorrelated channels at rho in {0.5, 0.9}):
     `runs/pilot_study/all_per_image_zscore_10k_hrmix_rho{rho}/{bb}/{arm}/seed*/.../eval/best/results.h5`

Writes:
  - optics_letters/figures/rho/rho_coherence.pdf and .png
  - optics_letters/figures/tables/table_rho.tex
  - optics_letters/figures/rho/rho_data.json
  - Updates docs/PILOT_HYPOTHESIS_RESULTS.md with Section 17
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

OUT_DIR = ROOT / "optics_letters" / "figures" / "rho"
TABLES_DIR = ROOT / "optics_letters" / "figures" / "tables"
RESULTS_MD = ROOT / "docs" / "PILOT_HYPOTHESIS_RESULTS.md"

RHOS = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0)
RETRAIN_RHOS = (0.0, 0.5, 0.9)
BB4 = ("resnet", "vit", "fno", "vmamba")


def rho_tag(r: float) -> str:
  return f"{r:g}"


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


def fmt(rec: dict | None, field: str = "overall") -> str:
  if rec is None:
    return "—"
  return f"${rec[f'{field}_mean']:.2f} \\pm {rec[f'{field}_std']:.2f}$"


def plot_rho_curves(zeroshot: dict, retrained: dict, plain_base: dict, out_dir: Path) -> None:
  set_style()
  top6 = list(HERO_BACKBONES)
  palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
  fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), sharey=True)

  for ax_idx, (arm, title) in enumerate(
    [
      ("same_real_spatial", "Same-realization channel concat"),
      ("same_real_global", "Same-realization global (FiLM/AdaLN-Zero)"),
    ]
  ):
    ax = axes[ax_idx]
    for c_idx, bb in enumerate(top6):
      color = palette[c_idx]
      xs, ys = [], []
      for r in RHOS:
        rec = zeroshot.get((bb, arm, r))
        if rec is not None:
          xs.append(r)
          ys.append(rec["strong_mean"])
      if xs:
        ax.plot(xs, ys, "-o", color=color, label=BACKBONES[bb], lw=1.1, markersize=3.0)

      r_xs, r_ys = [], []
      for r in RETRAIN_RHOS:
        rec = retrained.get((bb, arm, r))
        if rec is not None:
          r_xs.append(r)
          r_ys.append(rec["strong_mean"])
      if r_xs:
        ax.plot(
          r_xs,
          r_ys,
          "D",
          color=color,
          mfc="white",
          mew=1.1,
          markersize=4.2,
          zorder=5,
        )

    plain_vals = [plain_base[bb]["strong_mean"] for bb in top6 if plain_base.get(bb) is not None]
    if plain_vals:
      ax.axhspan(
        min(plain_vals),
        max(plain_vals),
        color="0.6",
        alpha=0.16,
        zorder=1,
        label="No pilots ($K=0$)" if ax_idx == 0 else None,
      )
      ax.axhline(
        float(np.mean(plain_vals)),
        color="0.45",
        ls="--",
        lw=0.8,
        zorder=2,
      )

    ax.set_title(f"({'ab'[ax_idx]})", fontsize=7, fontweight="bold", loc="left")
    ax.set_xlabel(r"Channel correlation $\rho$ ($\delta n_p = \rho\,\delta n + \sqrt{1-\rho^2}\,\delta n'$)")
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 0.9, 1.0])
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(10, 101.5)
    ax.grid(True, color="0.9", lw=0.4)
    if ax_idx == 0:
      ax.set_ylabel("Strong-turbulence test accuracy (%)")
      ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=5.6)
    else:
      from matplotlib.lines import Line2D
      from matplotlib.patches import Patch

      ax.legend(
        handles=[
          Line2D(
            [],
            [],
            color="0.3",
            ls="-",
            marker="o",
            ms=3.0,
            lw=1.1,
            label=r"Trained at $\rho=1$ (zero-shot)",
          ),
          Line2D(
            [],
            [],
            color="0.3",
            ls="none",
            marker="D",
            mfc="white",
            mew=1.1,
            ms=4.2,
            label=r"Retrained at $\rho \in \{0, 0.5, 0.9\}$",
          ),
          Patch(facecolor="0.6", alpha=0.22, edgecolor="0.45", ls="--", label="No pilots ($K=0$)"),
        ],
        loc="upper left",
        frameon=False,
        fontsize=5.6,
      )

  fig.tight_layout()
  out_dir.mkdir(parents=True, exist_ok=True)
  for ext in ("pdf", "png"):
    fig.savefig(out_dir / f"rho_coherence.{ext}", bbox_inches="tight", pad_inches=0.03)
  plt.close(fig)


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--min-seeds", type=int, default=5)
  args = ap.parse_args()

  zeroshot: dict = {}
  retrained: dict = {}
  plain_base: dict = {}

  for bb in BACKBONES:
    plain_base[bb] = summarize_dir(
      RUNS / "all_per_image_zscore_10k_hrmix" / bb / "plain",
      subname="best",
      min_seeds=args.min_seeds,
    )
    for arm in ("same_real_spatial", "same_real_global"):
      arm_dir = RUNS / "all_per_image_zscore_10k_hrmix" / bb / arm
      for r in RHOS:
        sub = "best" if r == 1.0 else f"best_rho{rho_tag(r)}"
        zeroshot[(bb, arm, r)] = summarize_dir(arm_dir, subname=sub, min_seeds=args.min_seeds)
      for r in RETRAIN_RHOS:
        ret_dir = RUNS / f"all_per_image_zscore_10k_hrmix_rho{rho_tag(r)}" / bb / arm
        retrained[(bb, arm, r)] = summarize_dir(ret_dir, subname="best", min_seeds=args.min_seeds)

  OUT_DIR.mkdir(parents=True, exist_ok=True)
  TABLES_DIR.mkdir(parents=True, exist_ok=True)
  plot_rho_curves(zeroshot, retrained, plain_base, OUT_DIR)

  serializable = {
    "zeroshot": {
      f"{bb}/{arm}/rho{rho_tag(r)}": v for (bb, arm, r), v in zeroshot.items() if v is not None
    },
    "retrained": {
      f"{bb}/{arm}/rho{rho_tag(r)}": v for (bb, arm, r), v in retrained.items() if v is not None
    },
    "plain": {bb: v for bb, v in plain_base.items() if v is not None},
  }
  (OUT_DIR / "rho_data.json").write_text(json.dumps(serializable, indent=2))

  def fmt1(rec: dict | None, field: str = "strong") -> str:
    if rec is None:
      return "---"
    return f"${rec[f'{field}_mean']:.1f} \\pm {rec[f'{field}_std']:.1f}$"

  tex = [
    "% Auto-generated by scripts/paper/plot_e7_rho.py -- DO NOT EDIT BY HAND",
    "\\begin{tabular}{llcccccccccc}",
    "\\hline",
    "Backbone & Mechanism & $\\rho=0$ & $\\rho=0.25$ & $\\rho=0.5$ & $\\rho=0.75$ & $\\rho=0.9$ & $\\rho=0.95$ & $\\rho=1$ & $\\rho=0$ (retr.) & $\\rho=0.5$ (retr.) & $\\rho=0.9$ (retr.) \\\\",
    "\\hline",
  ]
  arm_tex_labels = {
    "same_real_spatial": "Channel concat",
    "same_real_global": "Global (FiLM/AdaLN-Zero)",
  }
  for bb, bb_label in BACKBONES.items():
    for arm in ("same_real_spatial", "same_real_global"):
      cells = [fmt1(zeroshot.get((bb, arm, r)), "strong") for r in RHOS]
      cells.append(fmt1(retrained.get((bb, arm, 0.0)), "strong"))
      cells.append(fmt1(retrained.get((bb, arm, 0.5)), "strong"))
      cells.append(fmt1(retrained.get((bb, arm, 0.9)), "strong"))
      tex.append(f"{bb_label} & {arm_tex_labels[arm]} & " + " & ".join(cells) + " \\\\")
  tex.extend(["\\hline", "\\end{tabular}", ""])
  (TABLES_DIR / "table_rho.tex").write_text("\n".join(tex))

  md = [
    "## 17. Partial Channel Decorrelation $\\rho \\in [0, 1]$ (Experiment E7, 10k, N=5, val-selected)",
    "",
    "To quantify the temporal/spatial channel coherence required between the pilot beacon and the transmitted data symbol, pilots are propagated through a partially decorrelated refractive-index perturbation volume:",
    "$$\\delta n_p(\\mathbf{x}) = \\rho\\,\\delta n(\\mathbf{x}) + \\sqrt{1 - \\rho^2}\\,\\delta n'(\\mathbf{x})$$",
    "where $\\delta n$ is the symbol's medium realization and $\\delta n'$ is an independent Von Kármán medium realization at the **same** $C_n^2$ (`seed ^ 0x9E3779B9`) on the two-grid dataset `study50_pilots_hrmix` ($500^2, \\Delta x=0.1\\text{ mm}$ for $C_n^2 < 2.5\\times 10^{-8}$; $1000^2, \\Delta x=0.05\\text{ mm}$ for $C_n^2 \\ge 2.5\\times 10^{-8}$). Generated by [`scripts/paper/gen_e7_rho_data.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/gen_e7_rho_data.py) and [`scripts/paper/plot_e7_rho.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/plot_e7_rho.py).",
    "",
    "### 17.1 Zero-Shot Evaluation Across $\\rho \\in \\{0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0\\}$ (Overall / Strong Test Accuracy, %)",
    "",
    "| Backbone | Arm | `plain` (No Pilots) | $\\rho = 0.0$ | $\\rho = 0.25$ | $\\rho = 0.50$ | $\\rho = 0.75$ | $\\rho = 0.90$ | $\\rho = 0.95$ | $\\rho = 1.00$ |",
    "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
  ]
  for bb, bb_label in BACKBONES.items():
    p_rec = plain_base.get(bb)
    p_str = "—" if p_rec is None else f"{fmt(p_rec, 'overall')} / {fmt(p_rec, 'strong')}"
    for arm in ("same_real_spatial", "same_real_global"):
      cells = []
      for r in RHOS:
        rec = zeroshot.get((bb, arm, r))
        cells.append("—" if rec is None else f"{fmt(rec, 'overall')} / {fmt(rec, 'strong')}")
      md.append(f"| `{bb}` ({bb_label}) | `{arm}` | {p_str} | " + " | ".join(cells) + " |")

  md.extend(
    [
      "",
      "### 17.2 Retrained Models at $\\rho \\in \\{0.5, 0.9\\}$ vs. Zero-Shot Evaluation (`resnet, vit, fno, vmamba`, 10k steps, $N=5$ seeds)",
      "",
      "| Backbone | Arm | $\\rho = 0.5$ Zero-Shot (Overall / Strong) | $\\rho = 0.5$ Retrained (Overall / Strong) | $\\rho = 0.9$ Zero-Shot (Overall / Strong) | $\\rho = 0.9$ Retrained (Overall / Strong) | $\\rho = 1.0$ Baseline (Overall / Strong) |",
      "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
  )
  for bb in BB4:
    bb_label = BACKBONES[bb]
    for arm in ("same_real_spatial", "same_real_global"):
      z05 = zeroshot.get((bb, arm, 0.5))
      r05 = retrained.get((bb, arm, 0.5))
      z09 = zeroshot.get((bb, arm, 0.9))
      r09 = retrained.get((bb, arm, 0.9))
      z10 = zeroshot.get((bb, arm, 1.0))
      row_cells = [
        "—" if z05 is None else f"{fmt(z05, 'overall')} / {fmt(z05, 'strong')}",
        "—" if r05 is None else f"**{fmt(r05, 'overall')} / {fmt(r05, 'strong')}**",
        "—" if z09 is None else f"{fmt(z09, 'overall')} / {fmt(z09, 'strong')}",
        "—" if r09 is None else f"**{fmt(r09, 'overall')} / {fmt(r09, 'strong')}**",
        "—" if z10 is None else f"{fmt(z10, 'overall')} / {fmt(z10, 'strong')}",
      ]
      md.append(f"| `{bb}` ({bb_label}) | `{arm}` | " + " | ".join(row_cells) + " |")
  md.append("")
  section_text = "\n".join(md)

  md_text = RESULTS_MD.read_text()
  marker = "## 17. Partial Channel Decorrelation"
  if marker in md_text:
    start_idx = md_text.index(marker)
    next_sep = md_text.find("\n---\n\n## ", start_idx + len(marker))
    tail = md_text[next_sep:] if next_sep != -1 else ""
    md_text = md_text[:start_idx].rstrip() + "\n\n" + section_text.rstrip() + tail + "\n"
  else:
    md_text = md_text.rstrip() + "\n\n---\n\n" + section_text
  RESULTS_MD.write_text(md_text)
  print(f"Wrote {OUT_DIR / 'rho_coherence.pdf'}, {TABLES_DIR / 'table_rho.tex'}, and updated {RESULTS_MD}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
