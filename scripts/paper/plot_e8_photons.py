#!/usr/bin/env python3
"""Experiment E8: Photon Budget / Pure Poisson Shot-Noise Sweep (`e8_clean`).

By default, reads the protocol-matched, shortcut-free pure-Poisson sweep (`read_sigma=0.0`,
camera roll/shift disabled, `eval_detector_noise=True` across all N_phot in
{1e2, 3e2, 1e3, 3e3, 1e4, 1e6}, including a protocol-matched 1e6 anchor; VMamba lr=1e-3)
under two photon-allocation regimes across 4 backbones (`resnet, vit, fno, vmamba`):
  1. Equal-per-frame photon budget: symbol and each of the K=4 pilots receive P photons per frame.
  2. Equal-total-photon budget: symbol and K=4 pilots share the total budget P equally, so each of
     the 1+K=5 frames receives P / (1 + K) = P / 5 photons (matching `plain`'s total photon budget P).

Pass `--legacy-e8` to read the earlier `read_sigma=0.02` / non-protocol-matched 1e6 directories.

Reads (default `e8_clean` mode):
  - E8a (Zero-shot evaluation of protocol-matched 1e6 models on noisy test sets):
    `runs/pilot_study/all_per_image_zscore_10k_hrmix_e8clean_phot1e6/{bb}/{arm}` evaluated under:
    `eval/best_photclean{P}/results.h5`, `eval/best_eqphotclean{P}/results.h5`, and `eval/best`.
  - E8b (Retrained models at each photon budget and allocation regime):
    `runs/pilot_study/all_per_image_zscore_10k_hrmix_e8clean_phot{P}/{bb}/{arm}/seed*/.../eval/best/results.h5`
    `runs/pilot_study/all_per_image_zscore_10k_hrmix_e8clean_eqphot{P}/{bb}/{arm}/seed*/.../eval/best/results.h5`

Writes:
  - optics_letters/figures/photons/photon_budget.pdf and .png
  - optics_letters/figures/tables/table_photons.tex
  - optics_letters/figures/photons/photon_data.json
  - Updates docs/PILOT_HYPOTHESIS_RESULTS.md with Section 18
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
  ROOT,
  RUNS,
  STRONG,
  set_style,
)

OUT_DIR = ROOT / "optics_letters" / "figures" / "photons"
TABLES_DIR = ROOT / "optics_letters" / "figures" / "tables"
RESULTS_MD = ROOT / "docs" / "PILOT_HYPOTHESIS_RESULTS.md"

PHOTON_TAGS = ("1e2", "3e2", "1e3", "3e3", "1e4", "1e6")
PHOTON_VALS = (1e2, 3e2, 1e3, 3e3, 1e4, 1e6)
BB4 = ("resnet", "vit", "fno", "vmamba")


def read_eval(run: Path, subname: str = "best") -> dict | None:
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


def plot_photon_curves(zeroshot: dict, retrained: dict, out_dir: Path) -> None:
  set_style()
  fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.3), sharey=True)
  zs_specs = [
    ("plain", "per_frame", "No pilots ($K=0$, zero-shot)", "#000000", "-", "o", 0.55),
    ("same_real_global", "per_frame", "Global (FiLM/AdaLN-Zero), per-frame (zero-shot)", "#0072B2", "-", "^", 1.0),
    ("same_real_global", "equal_total", "Global (FiLM/AdaLN-Zero), equal-total (zero-shot)", "#0072B2", "--", "v", 0.85),
    ("same_real_spatial", "per_frame", "Channel concat, per-frame (zero-shot)", "#D55E00", "-", "o", 0.65),
    ("same_real_spatial", "equal_total", "Channel concat, equal-total (zero-shot)", "#D55E00", "--", "o", 0.55),
  ]
  ret_specs = [
    ("plain", "per_frame", "No pilots ($K=0$, retrained)", "#000000", "--", "s", False),
    ("same_real_spatial", "per_frame", "Channel concat, per-frame (retrained)", "#D55E00", "-", "D", False),
    ("same_real_spatial", "equal_total", "Channel concat, equal-total (retrained)", "#D55E00", "--", "s", True),
  ]

  for idx, bb in enumerate(BB4):
    ax = axes[idx]
    for arm, mode, label, color, ls, marker, alpha in zs_specs:
      xs, ys = [], []
      for p_tag, p_val in zip(PHOTON_TAGS, PHOTON_VALS, strict=True):
        rec = zeroshot.get((bb, arm, mode, p_tag))
        if rec is not None:
          xs.append(p_val)
          ys.append(rec["strong_mean"])
      if xs:
        ax.plot(
          xs,
          ys,
          ls=ls,
          marker=marker,
          color=color,
          alpha=alpha,
          label=label,
          lw=0.95,
          markersize=2.5,
          mfc="white" if mode == "equal_total" else color,
          mew=0.7,
        )

    for arm, mode, label, color, ls, marker, white_fill in ret_specs:
      xs, ys = [], []
      for p_tag, p_val in zip(PHOTON_TAGS, PHOTON_VALS, strict=True):
        rec = retrained.get((bb, arm, mode, p_tag))
        if rec is not None:
          xs.append(p_val)
          ys.append(rec["strong_mean"])
      if xs:
        ax.plot(
          xs,
          ys,
          ls=ls,
          marker=marker,
          color=color,
          label=label,
          lw=1.35,
          markersize=3.3,
          mfc="white" if white_fill else color,
          mew=0.9,
          zorder=5 if arm != "plain" else 6,
        )

    ax.set_xscale("log")
    ax.set_xlim(70, 1.5e6)
    ax.set_ylim(0, 102)
    ax.set_title(f"({'abcd'[idx]}) {BACKBONES[bb]}", fontsize=7, fontweight="bold", loc="left")
    ax.set_xlabel("Photons $N_{\\mathrm{phot}}$")
    ax.grid(True, color="0.9", lw=0.4)
    if idx == 0:
      ax.set_ylabel("Strong-turbulence accuracy (%)")

  handles, labels = axes[0].get_legend_handles_labels()
  if handles:
    fig.legend(
      handles,
      labels,
      loc="upper center",
      ncol=4,
      frameon=False,
      bbox_to_anchor=(0.5, 1.05),
      fontsize=5.4,
    )
  fig.tight_layout(rect=(0, 0, 1, 0.87))
  out_dir.mkdir(parents=True, exist_ok=True)
  for ext in ("pdf", "png"):
    fig.savefig(out_dir / f"photon_budget.{ext}", bbox_inches="tight", pad_inches=0.03)
  plt.close(fig)


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--min-seeds", type=int, default=5)
  ap.add_argument(
    "--legacy-e8",
    action="store_true",
    help="read legacy read_sigma=0.02 / un-matched-1e6 E8 directories instead of clean E8",
  )
  args = ap.parse_args()

  zeroshot: dict = {}
  retrained: dict = {}

  if not args.legacy_e8:
    # Clean protocol-matched pure-Poisson (read_sigma=0.0) E8 sweep
    for bb in BB4:
      for arm in ("plain", "same_real_spatial", "same_real_global"):
        base_dir = RUNS / "all_per_image_zscore_10k_hrmix_e8clean_phot1e6" / bb / arm
        for p_tag in PHOTON_TAGS:
          if p_tag == "1e6":
            rec_pf = summarize_dir(base_dir, subname="best", min_seeds=args.min_seeds)
            rec_eq_zs = (
              rec_pf
              if arm == "plain"
              else summarize_dir(base_dir, subname="best_eqphotclean1e6", min_seeds=args.min_seeds)
            )
            zeroshot[(bb, arm, "per_frame", p_tag)] = rec_pf
            zeroshot[(bb, arm, "equal_total", p_tag)] = rec_eq_zs
            retrained[(bb, arm, "per_frame", p_tag)] = rec_pf
            ret_eq_1e6_dir = (
              base_dir
              if arm == "plain"
              else RUNS / "all_per_image_zscore_10k_hrmix_e8clean_eqphot1e6" / bb / arm
            )
            retrained[(bb, arm, "equal_total", p_tag)] = summarize_dir(
              ret_eq_1e6_dir, subname="best", min_seeds=args.min_seeds
            )
          else:
            zeroshot[(bb, arm, "per_frame", p_tag)] = summarize_dir(
              base_dir, subname=f"best_photclean{p_tag}", min_seeds=args.min_seeds
            )
            sub_eq = f"best_photclean{p_tag}" if arm == "plain" else f"best_eqphotclean{p_tag}"
            zeroshot[(bb, arm, "equal_total", p_tag)] = summarize_dir(
              base_dir, subname=sub_eq, min_seeds=args.min_seeds
            )
            ret_pf_dir = RUNS / f"all_per_image_zscore_10k_hrmix_e8clean_phot{p_tag}" / bb / arm
            retrained[(bb, arm, "per_frame", p_tag)] = summarize_dir(
              ret_pf_dir, subname="best", min_seeds=args.min_seeds
            )
            ret_eq_dir = (
              ret_pf_dir
              if arm == "plain"
              else RUNS / f"all_per_image_zscore_10k_hrmix_e8clean_eqphot{p_tag}" / bb / arm
            )
            retrained[(bb, arm, "equal_total", p_tag)] = summarize_dir(
              ret_eq_dir, subname="best", min_seeds=args.min_seeds
            )
  else:
    for bb in BACKBONES:
      for arm in ("plain", "same_real_spatial", "same_real_global"):
        base_dir = RUNS / "all_per_image_zscore_10k_hrmix" / bb / arm
        for p_tag in PHOTON_TAGS:
          if p_tag == "1e6":
            rec_1e6 = summarize_dir(base_dir, subname="best", min_seeds=args.min_seeds)
            zeroshot[(bb, arm, "per_frame", p_tag)] = rec_1e6
            zeroshot[(bb, arm, "equal_total", p_tag)] = rec_1e6
            retrained[(bb, arm, "per_frame", p_tag)] = rec_1e6
            retrained[(bb, arm, "equal_total", p_tag)] = rec_1e6
          else:
            zeroshot[(bb, arm, "per_frame", p_tag)] = summarize_dir(
              base_dir, subname=f"best_phot{p_tag}", min_seeds=args.min_seeds
            )
            sub_eq = f"best_phot{p_tag}" if arm == "plain" else f"best_eqphot{p_tag}"
            zeroshot[(bb, arm, "equal_total", p_tag)] = summarize_dir(
              base_dir, subname=sub_eq, min_seeds=args.min_seeds
            )
            ret_pf_dir = RUNS / f"all_per_image_zscore_10k_hrmix_phot{p_tag}" / bb / arm
            retrained[(bb, arm, "per_frame", p_tag)] = summarize_dir(
              ret_pf_dir, subname="best", min_seeds=args.min_seeds
            )
            ret_eq_dir = (
              ret_pf_dir
              if arm == "plain"
              else RUNS / f"all_per_image_zscore_10k_hrmix_eqphot{p_tag}" / bb / arm
            )
            retrained[(bb, arm, "equal_total", p_tag)] = summarize_dir(
              ret_eq_dir, subname="best", min_seeds=args.min_seeds
            )

  OUT_DIR.mkdir(parents=True, exist_ok=True)
  TABLES_DIR.mkdir(parents=True, exist_ok=True)
  plot_photon_curves(zeroshot, retrained, OUT_DIR)

  serializable = {
    "mode": "legacy_e8" if args.legacy_e8 else "e8_clean",
    "zeroshot": {
      f"{bb}/{arm}/{mode}/{p}": v for (bb, arm, mode, p), v in zeroshot.items() if v is not None
    },
    "retrained": {
      f"{bb}/{arm}/{mode}/{p}": v
      for (bb, arm, mode, p), v in retrained.items()
      if v is not None and (not args.legacy_e8 or p != "1e6")
    },
  }
  (OUT_DIR / "photon_data.json").write_text(json.dumps(serializable, indent=2))

  def fmt1(rec: dict | None, field: str = "strong") -> str:
    if rec is None:
      return "---"
    return f"${rec[f'{field}_mean']:.1f} \\pm {rec[f'{field}_std']:.1f}$"

  tex = [
    "% Auto-generated by scripts/paper/plot_e8_photons.py -- DO NOT EDIT BY HAND",
    "\\begin{tabular}{lllcccccc}",
    "\\hline",
    "Backbone & Mechanism & Budget / Regime & $10^2$ & $3\\times 10^2$ & $10^3$ & $3\\times 10^3$ & $10^4$ & $10^6$ \\\\",
    "\\hline",
  ]
  for bb in BB4:
    bb_label = BACKBONES[bb]
    rows_spec = [
      ("plain", "per_frame", "No pilots", "Total=Frame (zero-shot)", zeroshot),
      ("plain", "per_frame", "No pilots", "Total=Frame (retrained)", retrained),
      ("same_real_global", "per_frame", "Global (FiLM/AdaLN-Zero)", "Per-Frame (zero-shot)", zeroshot),
      ("same_real_global", "equal_total", "Global (FiLM/AdaLN-Zero)", "Equal-Total $N_{\\mathrm{phot}}/5$ (zero-shot)", zeroshot),
      ("same_real_spatial", "per_frame", "Channel concat", "Per-Frame (zero-shot)", zeroshot),
      ("same_real_spatial", "equal_total", "Channel concat", "Equal-Total $N_{\\mathrm{phot}}/5$ (zero-shot)", zeroshot),
      ("same_real_spatial", "per_frame", "Channel concat", "Per-Frame (retrained)", retrained),
      ("same_real_spatial", "equal_total", "Channel concat", "Equal-Total $N_{\\mathrm{phot}}/5$ (retrained)", retrained),
    ]
    for arm, mode, a_label, m_label, src in rows_spec:
      cells = [fmt1(src.get((bb, arm, mode, p)), "strong") for p in PHOTON_TAGS]
      tex.append(f"{bb_label} & {a_label} & {m_label} & " + " & ".join(cells) + " \\\\")
  tex.extend(["\\hline", "\\end{tabular}", ""])
  (TABLES_DIR / "table_photons.tex").write_text("\n".join(tex))

  noise_desc = (
    "plus additive Gaussian read noise ($\\sigma_{\\text{read}} = 0.02$)"
    if args.legacy_e8
    else "(pure shot-noise limit, $\\sigma_{\\text{read}} = 0$, roll/shift disabled, `eval_detector_noise=True` across all $N_{\\text{phot}}$ including $10^6$; VMamba $\\eta=10^{-3}$)"
  )
  md = [
    "## 18. Photon Budget & Detector Noise (Experiment E8, 10k, N=5, val-selected)",
    "",
    f"Evaluates and trains models on `study50_pilots_hrmix` under Poisson shot noise at $N_{{\\text{{phot}}}} \\in \\{{10^2, 3\\times 10^2, 10^3, 3\\times 10^3, 10^4, 10^6\\}}$ photons {noise_desc}. Two photon-budget regimes are compared:",
    "1. **Equal-per-frame photon budget (`per_frame`):** The target symbol and each of the $K=4$ pilots receive $N_{\\text{phot}}$ photons per frame.",
    "2. **Equal-total-photon budget (`equal_total`):** The $K=4$ pilots take an equal share of the total photon budget $N_{\\text{phot}}$, so each of the $1+K=5$ frames (symbol and 4 pilots) receives $N_{\\text{phot}} / 5$ photons, matching the total photon budget of `plain` ($K=0$).",
    "",
    "Generated by [`scripts/paper/eval_e7_e8.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/eval_e7_e8.py) and [`scripts/paper/plot_e8_photons.py`](file:///home/lzepedanunez_google_com/conditional_signal_classification/scripts/paper/plot_e8_photons.py).",
    "",
    "### 18.1 Zero-Shot Evaluation Across "
    + ("All 10 Backbones" if args.legacy_e8 else "4 Representative Backbones (`resnet, vit, fno, vmamba`)")
    + " (Trained at $10^6$ Photons, Evaluated at $N_{\\text{phot}}$, Overall / Strong %)",
    "",
    "| Backbone | Arm | Budget Mode | $10^2$ ph | $3\\times 10^2$ ph | $10^3$ ph | $3\\times 10^3$ ph | $10^4$ ph | $10^6$ ph |",
    "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
  ]
  zs_backbones = BACKBONES.items() if args.legacy_e8 else [(b, BACKBONES[b]) for b in BB4]
  for bb, bb_label in zs_backbones:
    for arm, mode, m_label in [
      ("plain", "per_frame", "Total=Frame"),
      ("same_real_spatial", "per_frame", "Per-Frame"),
      ("same_real_spatial", "equal_total", "Equal-Total ($P/5$)"),
      ("same_real_global", "per_frame", "Per-Frame"),
      ("same_real_global", "equal_total", "Equal-Total ($P/5$)"),
    ]:
      cells = []
      for p in PHOTON_TAGS:
        r = zeroshot.get((bb, arm, mode, p))
        cells.append("—" if r is None else f"{fmt(r, 'overall')} / {fmt(r, 'strong')}")
      md.append(f"| `{bb}` ({bb_label}) | `{arm}` | {m_label} | " + " | ".join(cells) + " |")

  md.extend(
    [
      "",
      "### 18.2 Retrained Models at Each Photon Budget & Allocation Regime (`resnet, vit, fno, vmamba`, 10k steps, $N=5$ seeds, Overall / Strong %)",
      "",
      "| Backbone | Arm | Budget Mode | $10^2$ ph | $3\\times 10^2$ ph | $10^3$ ph | $3\\times 10^3$ ph | $10^4$ ph | $10^6$ ph |",
      "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
  )
  for bb in BB4:
    bb_label = BACKBONES[bb]
    for arm, mode, m_label in [
      ("plain", "per_frame", "Total=Frame"),
      ("same_real_spatial", "per_frame", "Per-Frame"),
      ("same_real_spatial", "equal_total", "Equal-Total ($P/5$)"),
      ("same_real_global", "per_frame", "Per-Frame"),
      ("same_real_global", "equal_total", "Equal-Total ($P/5$)"),
    ]:
      cells = []
      for p in PHOTON_TAGS:
        r = retrained.get((bb, arm, mode, p))
        cells.append("—" if r is None else f"{fmt(r, 'overall')} / {fmt(r, 'strong')}")
      md.append(f"| `{bb}` ({bb_label}) | `{arm}` | {m_label} | " + " | ".join(cells) + " |")
  md.append("")
  section_text = "\n".join(md)

  md_text = RESULTS_MD.read_text()
  marker = "## 18. Photon Budget & Detector Noise"
  if marker in md_text:
    start_idx = md_text.index(marker)
    next_sep = md_text.find("\n---\n\n## ", start_idx + len(marker))
    tail = md_text[next_sep:] if next_sep != -1 else ""
    md_text = md_text[:start_idx].rstrip() + "\n\n" + section_text.rstrip() + tail + "\n"
  else:
    md_text = md_text.rstrip() + "\n\n---\n\n" + section_text
  RESULTS_MD.write_text(md_text)
  print(f"Wrote {OUT_DIR / 'photon_budget.pdf'}, {TABLES_DIR / 'table_photons.tex'}, and updated {RESULTS_MD}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
