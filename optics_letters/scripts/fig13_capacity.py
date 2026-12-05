#!/usr/bin/env python3
"""Appendix figure: is it capacity? Unconditioned base vs. 3.5-4.0x larger models vs. pilot conditioning.

Uniform 1000x1000x200 dataset (study50_pilots_hrmix), 10k steps, 5 seeds.
  - base unconditioned:   runs/.../all_per_image_zscore_10k_hrmix/{bb}/plain
  - large unconditioned:  runs/.../all_per_image_zscore_10k_hrmix_large_lr{lr}/{bb}/plain, LR chosen
                          on validation among the (up to) three LRs that were run
  - FiLM/AdaLN-Zero and channel concatenation (base size): .../all_per_image_zscore_10k_hrmix/{bb}/...
(a) strong-turbulence accuracy vs. number of trainable parameters (log scale), one marker per
    backbone and model; arrows join each base unconditioned model to its large version.
(b) per-backbone strong-turbulence accuracy (mean +- sample std over seeds).

Usage: python optics_letters/scripts/fig13_capacity.py [--min-seeds 5]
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
  ROOT,
  RUNS,
  STRONG,
  _latest_finished_run_per_seed,
  _read_run,
  set_style,
)

OUT = ROOT / "optics_letters" / "figures" / "capacity"
MODELS = [
  # key, label, colour, marker
  ("base", "No pilots, base size", "#000000", "o"),
  ("large", r"No pilots, large (3.5–4.0$\times$ parameters)", "#7F7F7F", "s"),
  ("global", "Pilots: set encoder + FiLM/AdaLN-Zero (base size)", "#0072B2", "^"),
  ("concat", "Pilots: channel concatenation (base size)", "#D55E00", "D"),
]


def _params(run: Path) -> int:
  return int(json.loads((run / "summary.json").read_text())["parameters"])


def _cell(directory: Path) -> dict | None:
  runs = _latest_finished_run_per_seed(directory) if directory.exists() else []
  if not runs:
    return None
  recs = [_read_run(r) for r in runs]
  return {
    "val": float(np.mean([r["val"] for r in recs])),
    "strong": np.array([np.mean(r["acc"][STRONG]) for r in recs]),
    "overall": np.array([r["overall"] for r in recs]),
    "params": _params(runs[0]),
    "n": len(recs),
  }


def collect(min_seeds: int) -> dict:
  data: dict = {}
  for bb in BACKBONES:
    data[(bb, "base")] = _cell(RUNS / "all_per_image_zscore_10k_hrmix" / bb / "plain")
    data[(bb, "global")] = _cell(RUNS / "all_per_image_zscore_10k_hrmix" / bb / "same_real_global")
    data[(bb, "concat")] = _cell(RUNS / "all_per_image_zscore_10k_hrmix" / bb / "same_real_spatial")
    best = None
    for d in sorted(glob.glob(str(RUNS / "all_per_image_zscore_10k_hrmix_large_lr*"))):
      c = _cell(Path(d) / bb / "plain")
      if c is None or c["n"] < min_seeds:
        continue
      c["lr"] = d.rsplit("_lr", 1)[1]
      if best is None or c["val"] > best["val"]:
        best = c
    data[(bb, "large")] = best
  return data


def plot(data: dict) -> None:
  set_style()
  fig = plt.figure(figsize=(7.0, 3.1))
  gs = fig.add_gridspec(
    1, 2, width_ratios=[1.0, 1.15], wspace=0.38, left=0.075, right=0.99, bottom=0.14, top=0.80
  )
  ax = fig.add_subplot(gs[0])
  for bb in BACKBONES:
    b, l = data[(bb, "base")], data[(bb, "large")]
    if b and l:
      ax.annotate(
        "",
        xy=(l["params"], l["strong"].mean()),
        xytext=(b["params"], b["strong"].mean()),
        arrowprops=dict(arrowstyle="->", color="0.55", lw=0.6),
      )
  for key, label, color, marker in MODELS:
    pts = [
      (data[(bb, key)]["params"], data[(bb, key)]["strong"].mean())
      for bb in BACKBONES
      if data[(bb, key)]
    ]
    if pts:
      x, y = zip(*pts, strict=False)
      ax.scatter(
        x,
        y,
        s=14,
        marker=marker,
        color=color,
        edgecolors="white" if key != "large" else color,
        facecolors=color if key != "large" else "white",
        linewidths=0.6,
        zorder=3,
        label=label,
      )
  ax.set_xscale("log")
  ax.set_xlabel("Trainable parameters")
  ax.set_ylabel(r"Strong-turbulence test accuracy (%)")
  ax.set_ylim(25, 102)
  ax.grid(color="0.9", lw=0.5)
  ax.set_title("(a)", fontsize=7, fontweight="bold", loc="left")

  ax2 = fig.add_subplot(gs[1])
  order = sorted(
    BACKBONES, key=lambda bb: data[(bb, "base")]["strong"].mean() if data[(bb, "base")] else 0
  )
  offsets = np.linspace(-0.27, 0.27, len(MODELS))
  for (key, _label, color, marker), dy in zip(MODELS, offsets, strict=False):
    for i, bb in enumerate(order):
      c = data[(bb, key)]
      if not c:
        continue
      v = c["strong"]
      ax2.errorbar(
        v.mean(),
        i + dy,
        xerr=v.std(ddof=1) if len(v) > 1 else None,
        fmt=marker,
        color=color,
        mfc=color if key != "large" else "white",
        mew=0.8,
        ms=3.3,
        elinewidth=0.7,
        capsize=0,
      )
  for i in range(len(order)):
    if i % 2 == 0:
      ax2.axhspan(i - 0.5, i + 0.5, color="0.95", zorder=0, lw=0)
  ax2.set_yticks(range(len(order)))
  ax2.set_yticklabels([BACKBONES[bb] for bb in order])
  ax2.set_ylim(-0.6, len(order) - 0.4)
  ax2.set_xlim(25, 101)
  ax2.set_xlabel(r"Strong-turbulence test accuracy (%)")
  ax2.grid(axis="x", color="0.9", lw=0.5)
  ax2.set_title("(b)", fontsize=7, fontweight="bold", loc="left")

  handles, labels = ax.get_legend_handles_labels()
  fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=2,
    frameon=False,
    bbox_to_anchor=(0.53, 1.0),
    columnspacing=1.4,
    handletextpad=0.3,
  )
  OUT.mkdir(parents=True, exist_ok=True)
  fig.savefig(OUT / "capacity.pdf")
  fig.savefig(OUT / "capacity.png", dpi=300)
  plt.close(fig)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--min-seeds", type=int, default=5)
  args = ap.parse_args()
  data = collect(args.min_seeds)
  print(f"{'backbone':11s}" + "".join(f"{k:>30s}" for k, *_ in MODELS))
  for bb in BACKBONES:
    row = ""
    for key, *_ in MODELS:
      c = data[(bb, key)]
      row += (
        "-"
        if not c
        else f"{c['strong'].mean():5.1f}/{c['overall'].mean():5.1f} {c['params'] / 1e6:5.2f}M N{c['n']}"
        + (f" lr{c['lr']}" if key == "large" else "")
      ).rjust(30)
    print(f"{bb:11s}{row}")
  summary = {
    f"{bb}/{k}": (
      {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in c.items()}
      if c
      else None
    )
    for (bb, k), c in data.items()
  }
  OUT.mkdir(parents=True, exist_ok=True)
  (OUT / "capacity_data.json").write_text(json.dumps(summary, indent=1))
  plot(data)
  write_table(data)
  # Ranges quoted in the paper text.
  ok = [bb for bb in BACKBONES if all(data[(bb, k)] for k, *_ in MODELS)]
  d_large = [
    data[(bb, "large")]["strong"].mean() - data[(bb, "base")]["strong"].mean() for bb in ok
  ]
  d_glob = [
    data[(bb, "global")]["strong"].mean() - data[(bb, "base")]["strong"].mean() for bb in ok
  ]
  d_cat = [data[(bb, "concat")]["strong"].mean() - data[(bb, "base")]["strong"].mean() for bb in ok]
  ratio = [data[(bb, "large")]["params"] / data[(bb, "base")]["params"] for bb in ok]
  best_large = max(data[(bb, "large")]["strong"].mean() for bb in ok)
  print(
    f"large-base: {min(d_large):+.1f}..{max(d_large):+.1f} pp | global-base: {min(d_glob):+.1f}..{max(d_glob):+.1f}"
    f" | concat-base: {min(d_cat):+.1f}..{max(d_cat):+.1f} | param ratio {min(ratio):.2f}..{max(ratio):.2f}"
    f" | best large {best_large:.1f} | min concat {min(data[(bb, 'concat')]['strong'].mean() for bb in ok):.1f}"
  )
  print("wrote", OUT / "capacity.pdf")


def write_table(data: dict) -> None:
  """LaTeX table: parameters and strong-turbulence accuracy (mean +- std) per backbone and model."""

  def fmt(c):
    if not c:
      return "--", "--"
    v = c["strong"]
    p = c["params"] / 1e6
    return (f"{p:.2f}" if p < 10 else f"{p:.1f}"), f"${v.mean():.1f}\\pm{v.std(ddof=1):.1f}$"

  lines = [
    r"\begin{tabular}{l" + "rr" * len(MODELS) + "c}",
    r"\hline",
    "Backbone & "
    + " & ".join(
      rf"\multicolumn{{2}}{{c}}{{{h}}}"
      for h in ["No pilots, base", "No pilots, large", "Global (FiLM/AdaLN-Zero)", "Channel concat"]
    )
    + r" & $\eta_\mathrm{large}$ \\",
    " & " + " & ".join(["Params (M) & Acc. (\\%)"] * len(MODELS)) + r" & \\",
    r"\hline",
  ]
  for bb in BACKBONES:
    cells = []
    for key, *_ in MODELS:
      cells += fmt(data[(bb, key)])
    lr = data[(bb, "large")]["lr"] if data[(bb, "large")] else "--"
    lr_body = lr.replace("e-", r"\times10^{-")
    lr_tex = f"${lr_body}}}$" if lr != "--" else lr
    lines.append(f"{BACKBONES[bb]} & " + " & ".join(cells) + f" & {lr_tex} \\\\")
  lines += [r"\hline", r"\end{tabular}"]
  path = ROOT / "optics_letters" / "figures" / "tables" / "table_capacity.tex"
  path.write_text("\n".join(lines) + "\n")
  print("wrote", path)


if __name__ == "__main__":
  main()
