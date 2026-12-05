#!/usr/bin/env python3
"""Supplement figure + table: token concatenation vs the other conditioning arms.

Uniform 1000x1000x200 dataset (study50_pilots_hrmix), K=4 same-realization pilots, 10k steps, 5 seeds.
  - token concatenation:  runs/.../all_per_image_zscore_10k_hrmix_tok_lr{lr}/{bb}/{arm}, with the
    learning rate selected on validation among the swept values (per backbone and arm)
  - no pilots / set encoder + AdaLN-Zero / channel concatenation: .../all_per_image_zscore_10k_hrmix/{bb}/...
Figure: test accuracy vs C_n^2 per backbone (mean +- std over seeds), one panel per backbone.
Table:  strong-turbulence and overall accuracy, selected learning rate.

Usage: python optics_letters/scripts/fig17_token_concat.py [--min-seeds 5]
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from optics_letters.scripts._common import (
  BACKBONES,
  CN2,
  ROOT,
  RUNS,
  STRONG,
  _latest_finished_run_per_seed,
  _read_run,
  set_style,
)

OUT = ROOT / "optics_letters" / "figures" / "token_concat"
TABLE = ROOT / "optics_letters" / "figures" / "tables" / "table_token_concat.tex"
TOK_BACKBONES = ("vit", "funnel_vit", "swin", "vmamba")
ARMS = [
  # key, run-dir arm, label, colour, marker, source
  ("plain", "plain", "No pilots", "#000000", "o", "base"),
  ("global", "same_real_global", "Set encoder + AdaLN-Zero", "#0072B2", "^", "base"),
  ("channel", "same_real_spatial", "Channel concatenation", "#D55E00", "D", "base"),
  ("token", "same_real_token_concat", "Token concatenation", "#009E73", "s", "tok"),
  (
    "token_mid",
    "same_real_token_concat_mid",
    "Token concatenation (mid-depth, ViT)",
    "#CC79A7",
    "v",
    "tok",
  ),
]


def _cell(directory: Path) -> dict | None:
  runs = _latest_finished_run_per_seed(directory) if directory.exists() else []
  if not runs:
    return None
  recs = [_read_run(r) for r in runs]
  acc = np.array([r["acc"] for r in recs])
  return {
    "val": float(np.mean([r["val"] for r in recs])),
    "acc": acc,
    "strong": acc[:, STRONG].mean(axis=1),
    "overall": np.array([r["overall"] for r in recs]),
    "params": int(json.loads((runs[0] / "summary.json").read_text())["parameters"]),
    "n": len(recs),
  }


def collect(min_seeds: int) -> dict:
  data: dict = {}
  for bb in TOK_BACKBONES:
    for key, arm, *_rest, source in ARMS:
      if source == "base":
        data[(bb, key)] = _cell(RUNS / "all_per_image_zscore_10k_hrmix" / bb / arm)
        continue
      best = None
      for d in sorted(glob.glob(str(RUNS / "all_per_image_zscore_10k_hrmix_tok_lr*"))):
        c = _cell(Path(d) / bb / arm)
        if c is None or c["n"] < min_seeds:
          continue
        c["lr"] = d.rsplit("_lr", 1)[1]
        if best is None or c["val"] > best["val"]:
          best = c
      data[(bb, key)] = best
  return data


def plot(data: dict) -> None:
  set_style()
  fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.3), sharey=True)
  fig.subplots_adjust(left=0.07, right=0.982, bottom=0.2, top=0.78, wspace=0.08)
  for ax, bb, letter in zip(axes, TOK_BACKBONES, "abcd", strict=False):
    for key, _arm, label, color, marker, _src in ARMS:
      c = data.get((bb, key))
      if not c:
        continue
      m, s = c["acc"].mean(0), c["acc"].std(0, ddof=1) if c["n"] > 1 else 0 * c["acc"][0]
      ax.plot(CN2, m, marker=marker, ms=2.4, lw=1.0, color=color, label=label)
      ax.fill_between(CN2, m - s, m + s, color=color, alpha=0.18, lw=0)
    ax.axvspan(CN2[STRONG][0] * 0.93, CN2[-1] * 1.07, color="0.92", zorder=0, lw=0)
    ax.set_xscale("log")
    ax.set_ylim(25, 102)
    ax.set_xlabel(r"$C_n^2$ (m$^{-2/3}$)")
    ax.set_title(f"({letter})", fontsize=7, fontweight="bold", loc="left")
    ax.text(0.04, 0.05, BACKBONES[bb], transform=ax.transAxes, fontsize=6.5, fontweight="bold")
    ax.grid(color="0.9", lw=0.4)
  axes[0].set_ylabel("Test accuracy (%)")
  handles, labels = [], []
  for ax in axes:
    for h, l in zip(*ax.get_legend_handles_labels(), strict=False):
      if l not in labels:
        handles.append(h)
        labels.append(l)
  fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.53, 1.0),
    columnspacing=1.2,
    handletextpad=0.4,
  )
  OUT.mkdir(parents=True, exist_ok=True)
  fig.savefig(OUT / "token_concat.pdf")
  fig.savefig(OUT / "token_concat.png", dpi=300)
  plt.close(fig)


def write_table(data: dict) -> None:
  def cell(c):
    if not c:
      return "---"
    return (
      f"${c['strong'].mean():.1f}\\pm{c['strong'].std(ddof=1):.1f}$ ({c['overall'].mean():.1f})"
    )

  head = " & ".join(label for _k, _a, label, *_ in ARMS)
  lines = [
    r"\begin{tabular}{l" + "c" * len(ARMS) + "c}",
    r"\hline",
    f"Backbone & {head} & $\\eta_\\mathrm{{tok}}$ \\\\",
    r"\hline",
  ]
  for bb in TOK_BACKBONES:
    tok = data.get((bb, "token"))
    lr = tok["lr"] if tok else "--"
    lr_tex = "$" + lr.replace("e-", r"\times10^{-") + "}$" if lr != "--" else lr
    lines.append(
      f"{BACKBONES[bb]} & "
      + " & ".join(cell(data.get((bb, k))) for k, *_ in ARMS)
      + f" & {lr_tex} \\\\"
    )
  lines += [r"\hline", r"\end{tabular}"]
  TABLE.write_text("\n".join(lines) + "\n")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--min-seeds", type=int, default=5)
  args = ap.parse_args()
  data = collect(args.min_seeds)
  for bb in TOK_BACKBONES:
    row = []
    for key, *_ in ARMS:
      c = data.get((bb, key))
      row.append(
        f"{key}="
        + (
          "-"
          if not c
          else f"{c['strong'].mean():.1f}/{c['overall'].mean():.1f} N{c['n']}"
          + (f" lr{c['lr']}" if "lr" in c else "")
          + f" P{c['params'] / 1e6:.2f}M"
        )
      )
    print(f"{bb:11s} " + " | ".join(row))
  summary = {
    f"{bb}/{k}": (
      {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in c.items()}
      if c
      else None
    )
    for (bb, k), c in data.items()
  }
  OUT.mkdir(parents=True, exist_ok=True)
  (OUT / "token_concat_data.json").write_text(json.dumps(summary, indent=1))
  plot(data)
  write_table(data)
  print("wrote", OUT / "token_concat.pdf", TABLE)


if __name__ == "__main__":
  main()
