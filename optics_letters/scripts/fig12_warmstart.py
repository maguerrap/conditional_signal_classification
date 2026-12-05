#!/usr/bin/env python3
"""Appendix figure: training regimes (warm start vs. from scratch) with a compute-matched control.

For every backbone, overall test accuracy (all 13 C_n^2 levels, uniform 1000x1000x200 `study50_pilots_hrmix`
dataset, mean +- sample std over 5 seeds) of
  - the unconditioned model trained for 10k steps (validation-best LR) and for 20k steps
    (validation-best LR) -- the 20k model is compute-matched to warm start (10k + 10k steps);
  - pilot conditioning added to the pre-trained 10k unconditioned backbone (validation-best LR)
    and trained at fixed lr 1e-3 with the backbone frozen ("frozen backbone") or fine-tuned end to
    end ("warm-start fine-tune");
  - pilot conditioning trained from scratch (validation-best LR).
Panel (a): set encoder + FiLM/AdaLN-Zero; panel (b): channel concatenation.

Usage: python optics_letters/scripts/fig12_warmstart.py
"""

from __future__ import annotations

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
  _latest_finished_run_per_seed,
  _read_run,
  set_style,
)

OUT = ROOT / "optics_letters" / "figures" / "warmstart"

# key, label, colour, marker
REGIMES = [
  ("plain10", "No pilots, 10k steps", "#000000", "o"),
  ("plain20", "No pilots, 20k steps (compute-matched)", "#7F7F7F", "s"),
  ("frozen", "Pilots, frozen pre-trained backbone", "#56B4E9", "v"),
  ("warmft", "Pilots, warm-start fine-tune (10k + 10k)", "#009E73", "^"),
  ("scratch", "Pilots, trained from scratch (10k)", "#D55E00", "D"),
]


def cell(directory: Path) -> np.ndarray:
  recs = (
    [_read_run(r) for r in _latest_finished_run_per_seed(directory)] if directory.exists() else []
  )
  return np.array([r["overall"] for r in recs])


def collect() -> dict:
  data: dict = {}
  for bb in BACKBONES:
    plain10 = cell(RUNS / "all_per_image_zscore_10k_hrmix" / bb / "plain")
    plain20 = cell(RUNS / "all_per_image_zscore_20k_hrmix_bestlr" / bb / "plain")
    for arm in ("same_real_global", "same_real_spatial"):
      data[(bb, arm)] = {
        "plain10": plain10,
        "plain20": plain20,
        "frozen": cell(RUNS / "all_per_image_zscore_10k_hrmix_warm_frozen" / bb / arm),
        "warmft": cell(RUNS / "all_per_image_zscore_10k_hrmix_warm_finetune" / bb / arm),
        "scratch": cell(RUNS / "all_per_image_zscore_10k_hrmix" / bb / arm),
      }
  return data


def plot(data: dict) -> None:
  set_style()
  order = sorted(BACKBONES, key=lambda bb: data[(bb, "same_real_spatial")]["plain10"].mean())
  fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.05), sharey=True)
  fig.subplots_adjust(left=0.135, right=0.99, bottom=0.14, top=0.80, wspace=0.06)
  offsets = np.linspace(-0.28, 0.28, len(REGIMES))
  for ax, arm, title in zip(
    axes, ("same_real_global", "same_real_spatial"), ("(a)", "(b)"), strict=False
  ):
    for (key, label, color, marker), dy in zip(REGIMES, offsets, strict=False):
      for i, bb in enumerate(order):
        v = data[(bb, arm)][key]
        if len(v) == 0:
          continue
        ax.errorbar(
          v.mean(),
          i + dy,
          xerr=v.std(ddof=1) if len(v) > 1 else None,
          fmt=marker,
          color=color,
          mfc=color if key != "plain20" else "white",
          mew=0.8,
          ms=3.4,
          elinewidth=0.7,
          capsize=0,
          label=label if i == 0 else None,
        )
    for i in range(len(order)):
      if i % 2 == 0:
        ax.axhspan(i - 0.5, i + 0.5, color="0.95", zorder=0, lw=0)
    ax.set_xlim(60, 101.0)
    ax.set_xlabel("Overall test accuracy (%)")
    ax.set_title(title, fontsize=7, fontweight="bold", loc="left")
    ax.grid(axis="x", color="0.88", lw=0.5)
    ax.set_axisbelow(True)
  axes[0].set_yticks(range(len(order)))
  axes[0].set_yticklabels([BACKBONES[bb] for bb in order])
  axes[0].set_ylim(-0.6, len(order) - 0.4)
  handles, labels = axes[0].get_legend_handles_labels()
  fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.56, 1.0),
    columnspacing=1.2,
    handletextpad=0.3,
  )
  OUT.mkdir(parents=True, exist_ok=True)
  fig.savefig(OUT / "warmstart.pdf")
  fig.savefig(OUT / "warmstart.png", dpi=300)
  plt.close(fig)


def main() -> None:
  data = collect()
  print(f"{'backbone':12s}" + "".join(f"{k:>16s}" for k, *_ in REGIMES))
  for arm in ("same_real_global", "same_real_spatial"):
    print("--", arm)
    for bb in BACKBONES:
      row = ""
      for key, *_ in REGIMES:
        v = data[(bb, arm)][key]
        row += (
          f"{v.mean():6.2f}±{v.std(ddof=1):4.2f}(N{len(v)})" if len(v) > 1 else "      -"
        ).rjust(16)
      print(f"{bb:12s}{row}")
  summary = {f"{bb}/{arm}": {k: v.tolist() for k, v in d.items()} for (bb, arm), d in data.items()}
  OUT.mkdir(parents=True, exist_ok=True)
  (OUT / "warmstart_data.json").write_text(json.dumps(summary, indent=1))
  plot(data)
  print("wrote", OUT / "warmstart.pdf")


if __name__ == "__main__":
  main()
