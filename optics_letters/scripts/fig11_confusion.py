#!/usr/bin/env python3
"""Appendix figure: confusion matrices at the strongest turbulence level, without and with pilots.

Uniform 1000x1000x200 dataset (study50_pilots_hrmix), one backbone (default ShuffleNet-V2), C_n^2 = 8.0e-8 m^-2/3.
Counts are summed over the five training seeds (5 x 750 = 3750 test samples per model) and
row-normalised, so that entry (i, j) is the fraction of transmitted class i classified as j.
Read from eval/best/results.h5 (checkpoint selected on validation).

Panels: (a) no pilots, (b) set encoder + FiLM/AdaLN-Zero, (c) channel concatenation.

Usage: python optics_letters/scripts/fig11_confusion.py [--backbone shufflenet] [--cn2 8.0e-08]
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
from optics_letters.scripts._common import (
  BACKBONES,
  ROOT,
  RUNS,
  _latest_finished_run_per_seed,
  set_style,
)

OUT = ROOT / "optics_letters" / "figures" / "confusion"
ARMS = [
  ("plain", "No pilots"),
  ("same_real_global", "Pilots: set encoder + FiLM/AdaLN-Zero"),
  ("same_real_spatial", "Pilots: channel concatenation"),
]
PREFIX = "lg15/res50_bin20/test"


def load(backbone: str, arm: str, cn2: str) -> dict:
  runs = _latest_finished_run_per_seed(RUNS / "all_per_image_zscore_10k_hrmix" / backbone / arm)
  counts, accs = None, []
  for run in runs:
    with h5py.File(run / "eval" / "best" / "results.h5", "r") as f:
      c = f[f"confusion/{PREFIX}/cn2_{cn2}/counts"][()]
      labels = [s.decode() for s in f["meta/class_labels"][()]]
      modes = f["meta/mode_pl"][()].tolist()
      accs.append(float(f[f"scalars/{PREFIX}/cn2_{cn2}/accuracy"][()]) * 100)
    counts = c if counts is None else counts + c
  return {
    "counts": counts,
    "labels": labels,
    "modes": modes,
    "acc": np.array(accs),
    "n_seeds": len(runs),
  }


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--backbone", default="shufflenet")
  ap.add_argument("--cn2", default="8.0e-08")
  args = ap.parse_args()

  data = {arm: load(args.backbone, arm, args.cn2) for arm, _ in ARMS}
  labels = data["plain"]["labels"]

  set_style()
  fig = plt.figure(figsize=(7.0, 2.5))
  gs = fig.add_gridspec(
    1, 4, width_ratios=[1, 1, 1, 0.05], wspace=0.12, left=0.075, right=0.94, bottom=0.2, top=0.93
  )
  ticks = np.arange(len(labels))
  im = None
  summary = {}
  for k, (arm, _title) in enumerate(ARMS):
    ax = fig.add_subplot(gs[k])
    d = data[arm]
    c = d["counts"].astype(float)
    norm = c / c.sum(axis=1, keepdims=True)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=90, fontsize=4.5, family="monospace")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels if k == 0 else [], fontsize=4.5, family="monospace")
    ax.tick_params(length=1.5, width=0.4, pad=1)
    ax.set_xlabel("Predicted class", fontsize=6, labelpad=2)
    if k == 0:
      ax.set_ylabel("Transmitted class", fontsize=6, labelpad=2)
    acc = d["acc"]
    ax.set_title(f"({'abc'[k]})", fontsize=7, fontweight="bold", loc="left")
    summary[arm] = {
      "row_norm": norm.tolist(),
      "counts": d["counts"].tolist(),
      "acc_per_seed": acc.tolist(),
      "n_seeds": d["n_seeds"],
    }
  cax = fig.add_subplot(gs[3])
  cb = fig.colorbar(im, cax=cax)
  cb.set_label("Fraction of transmitted class", fontsize=6)
  cb.ax.tick_params(labelsize=5, length=1.5, width=0.4)

  OUT.mkdir(parents=True, exist_ok=True)
  stem = f"confusion_{args.backbone}"
  fig.savefig(OUT / f"{stem}.pdf")
  fig.savefig(OUT / f"{stem}.png", dpi=300)
  plt.close(fig)
  summary["meta"] = {
    "backbone": args.backbone,
    "backbone_label": BACKBONES[args.backbone],
    "cn2": args.cn2,
    "class_labels": labels,
    "mode_pl": data["plain"]["modes"],
  }
  # Bit-level view: each symbol is a 4-bit on/off word over the LG modes in meta/mode_pl.
  bits = np.array([[int(ch) for ch in s] for s in labels])
  ham = (bits[:, None, :] != bits[None, :, :]).sum(-1)
  for arm, title in ARMS:
    c = data[arm]["counts"].astype(float)
    ber = [
      float((c * (bits[:, None, m] != bits[None, :, m])).sum() / c.sum())
      for m in range(bits.shape[1])
    ]
    err = (c * (ham > 0)).sum()
    one_bit = float((c * (ham == 1)).sum() / err)
    summary[arm].update(per_mode_ber=ber, ber=float(np.mean(ber)), frac_errors_one_bit=one_bit)
    modes = ", ".join(
      f"LG{p},{l}: {b * 100:.1f}%" for (p, l), b in zip(data["plain"]["modes"], ber, strict=False)
    )
    print(
      f"{title:45s} acc {data[arm]['acc'].mean():5.1f} +- {data[arm]['acc'].std(ddof=1):.1f}  N={data[arm]['n_seeds']}"
      f" | BER {np.mean(ber) * 100:.1f}% ({modes}) | 1-bit errors {one_bit * 100:.0f}%"
    )
  (OUT / f"{stem}_data.json").write_text(json.dumps(summary, indent=1))
  print("wrote", OUT / f"{stem}.pdf")


if __name__ == "__main__":
  main()
