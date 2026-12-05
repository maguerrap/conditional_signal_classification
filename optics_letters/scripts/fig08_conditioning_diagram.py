#!/usr/bin/env python3
"""Minimal schematic of the two ways the pilots enter the receiver (checked against the code).

(a) Channel concatenation  -- csc/models/backbones/base.py::concat_references
    The K pilot intensities are stacked with the signal as extra input channels in a fixed slot
    order (slot k = mode k, which encodes the index); only the first layer of f_theta is
    widened (stem conv / patch embedding gets K*C extra input channels).
(b) Global conditioning    -- csc/models/conditioning/encoders.py::CNNSetEncoder,
                              csc/models/layers/modulation.py::FiLM, backbones/resnet.py
    Each pilot passes through a shared CNN, is fused with its mode embedding, the set is
    pooled (masked mean, max, std), and a linear projection maps the pooled feature to z.  At each
    modulated block or stage, an affine map of z gives per-channel (gamma, beta) and the feature
    becomes (1 + gamma) * h + beta.  Transformer/state-space backbones use AdaLN-Zero instead.

Thumbnails are real received intensities from the uniform 1000x1000x200 dataset `study50_pilots_hrmix`.
Usage: python optics_letters/scripts/fig08_conditioning_diagram.py [--cn2 4.400000e-09] [--row 0] [--symbol 14]
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from optics_letters.scripts._common import ROOT, set_style

OUT = ROOT / "optics_letters" / "figures" / "diagrams"
DATA = ROOT / "data" / "v2" / "study50_pilots_hrmix" / "test"
MODES = [r"LG$_{0,1}$", r"LG$_{1,4}$", r"LG$_{0,-6}$", r"LG$_{1,9}$"]
C_SIG, C_PIL, C_NET, C_ENC, C_MOD = "#000000", "#D55E00", "#E8E8E8", "#0072B2", "#0072B2"


def load(cn2: str, row: int, symbol: int):
  path = sorted(glob.glob(str(DATA / f"*{cn2}*_test.h5")))[0]
  with h5py.File(path, "r") as f:
    sig = np.abs(f["psi_symbol"][row, symbol]) ** 2
    pil = np.abs(f["psi_pilot"][row, symbol]) ** 2
  # Same central crop for signal and pilots (display only), so the shared pixel grid is preserved.
  c, h = sig.shape[0] // 2, 13
  return sig[c - h : c + h, c - h : c + h], pil[:, c - h : c + h, c - h : c + h]


def thumb(ax, img, x, y, s, edge="none", lw=0.0):
  ax.imshow(
    np.sqrt(img / img.max()),
    cmap="inferno",
    extent=(x, x + s, y, y + s),
    origin="lower",
    interpolation="nearest",
    zorder=3,
  )
  ax.add_patch(
    FancyBboxPatch((x, y), s, s, boxstyle="square,pad=0", fill=False, ec=edge, lw=lw, zorder=4)
  )


def box(ax, x, y, w, h, text, fc=C_NET, ec="0.35", fs=6.5, color="k", lw=0.6):
  ax.add_patch(
    FancyBboxPatch(
      (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=lw, zorder=2
    )
  )
  ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, zorder=5)


def arrow(ax, x0, y0, x1, y1, color="0.25", lw=0.8, ls="-"):
  ax.add_patch(
    FancyArrowPatch(
      (x0, y0),
      (x1, y1),
      arrowstyle="-|>",
      mutation_scale=6,
      color=color,
      lw=lw,
      ls=ls,
      shrinkA=0,
      shrinkB=0,
      zorder=1,
    )
  )


def panel_concat(ax, sig, pil):
  s = 0.62
  # signal + K pilots as a channel stack (offset copies), pilots outlined in orange
  x0, y0 = 0.25, 0.55
  thumb(ax, sig, x0, y0 + 0.62, s, edge=C_SIG, lw=0.8)
  ax.text(x0 + s / 2, y0 + 0.62 + s + 0.07, r"signal $Y$", ha="center", va="bottom", fontsize=6.5)
  for k in range(4):
    thumb(ax, pil[k], x0 + 0.72 * k, y0 - 0.12, 0.5, edge=C_PIL, lw=0.8)
    ax.text(
      x0 + 0.72 * k + 0.25, y0 - 0.2, MODES[k], ha="center", va="top", fontsize=5.5, color=C_PIL
    )
  ax.text(
    x0 + 1.3,
    y0 - 0.42,
    r"pilots $Y^{\mathrm{ref},k}$: slot $k$ = mode $k$ (index)",
    ha="center",
    va="top",
    fontsize=6.5,
    color=C_PIL,
  )
  # stacked tensor
  sx, sy = 3.55, 0.55
  for k in range(4, -1, -1):
    img = sig if k == 0 else pil[k - 1]
    thumb(ax, img, sx + 0.09 * k, sy + 0.09 * k, 0.78, edge=C_SIG if k == 0 else C_PIL, lw=0.7)
  ax.text(sx + 0.57, sy - 0.1, r"$1+K$ input channels", ha="center", va="top", fontsize=6.5)
  arrow(ax, 1.05, 1.48, sx - 0.08, 1.15)
  arrow(ax, 3.0, 0.68, sx - 0.08, 0.85, color=C_PIL)
  # backbone
  box(ax, 5.05, 0.62, 0.5, 0.9, "first\nlayer\n(wider)", fs=5.5, fc="#FBE3D6", ec=C_PIL)
  box(ax, 5.75, 0.62, 2.35, 0.9, r"backbone $f_\theta$ (unchanged)", fs=6.5)
  arrow(ax, sx + 1.25, 1.07, 5.03, 1.07)
  arrow(ax, 5.57, 1.07, 5.73, 1.07)
  arrow(ax, 8.12, 1.07, 8.55, 1.07)
  ax.text(8.62, 1.07, r"$\hat{s}$", ha="left", va="center", fontsize=8)
  ax.text(
    6.92,
    0.4,
    "pilots and signal share the same pixel grid",
    ha="center",
    va="top",
    fontsize=5.8,
    color="0.35",
    style="italic",
  )


def panel_film(ax, sig, pil):
  # pilots -> shared CNN (+ mode embedding) -> pool -> z
  for k in range(4):
    y = 1.75 - 0.42 * k
    thumb(ax, pil[k], 0.25, y, 0.36, edge=C_PIL, lw=0.7)
    ax.text(0.68, y + 0.18, MODES[k], ha="left", va="center", fontsize=5.3, color=C_PIL)
    arrow(ax, 1.05, y + 0.18, 1.23, y + 0.18, color=C_PIL, lw=0.6)
  box(ax, 1.25, 0.5, 0.62, 1.65, "shared\nCNN", fs=5.8, fc="#DCEBF6", ec=C_ENC)
  # mode index k -> learned embedding e(k), concatenated with the CNN feature, fused by an MLP
  arrow(ax, 1.89, 1.32, 2.06, 1.32, color=C_ENC)
  ax.add_patch(plt.Circle((2.16, 1.32), 0.09, fc="white", ec=C_ENC, lw=0.8, zorder=3))
  ax.text(2.16, 1.32, r"$\oplus$", ha="center", va="center", fontsize=6.5, color=C_ENC, zorder=4)
  box(ax, 1.93, 0.42, 0.46, 0.34, r"$e(k)$", fs=6.2, fc="white", ec=C_PIL, color=C_PIL, lw=0.8)
  ax.text(2.16, 0.37, "mode index $k$", ha="center", va="top", fontsize=5.3, color=C_PIL)
  arrow(ax, 2.16, 0.78, 2.16, 1.22, color=C_PIL, lw=0.7)
  arrow(ax, 2.26, 1.32, 2.42, 1.32, color=C_ENC)
  box(ax, 2.44, 1.1, 0.42, 0.45, "MLP", fs=5.8, fc="#DCEBF6", ec=C_ENC)
  arrow(ax, 2.88, 1.32, 3.0, 1.32, color=C_ENC)
  box(ax, 3.02, 0.95, 0.62, 0.75, "pool\nmean,\nmax, std", fs=5.5, fc="#DCEBF6", ec=C_ENC)
  arrow(ax, 3.66, 1.32, 3.78, 1.32, color=C_ENC)
  box(ax, 3.80, 1.1, 0.44, 0.45, "linear\nproj.", fs=5.3, fc="#DCEBF6", ec=C_ENC)
  arrow(ax, 4.26, 1.32, 4.38, 1.32, color=C_ENC)
  box(ax, 4.40, 1.1, 0.42, 0.45, r"$\mathbf{z}$", fs=7.5, fc="white", ec=C_ENC, lw=0.9)
  ax.text(3.35, 0.72, r"set encoder $h_\phi$", ha="center", va="top", fontsize=6.5, color=C_ENC)
  # signal -> stages with FiLM -> head
  thumb(ax, sig, 4.75, 0.28, 0.62, edge=C_SIG, lw=0.8)
  ax.text(5.06, 0.2, r"signal $Y$", ha="center", va="top", fontsize=6.5)
  xs = [5.65, 6.6, 7.55]
  arrow(ax, 5.39, 0.59, xs[0] - 0.02, 0.59)
  for i, x in enumerate(xs):
    box(ax, x, 0.3, 0.75, 0.58, f"stage {i + 1}", fs=6)
    # FiLM site on top of each stage
    box(ax, x + 0.13, 1.17, 0.49, 0.3, "FiLM", fs=5.6, fc="white", ec=C_MOD, color=C_MOD, lw=0.8)
    arrow(ax, x + 0.375, 1.17, x + 0.375, 0.9, color=C_MOD, lw=0.7)
    if i < len(xs) - 1:
      arrow(ax, x + 0.77, 0.59, xs[i + 1] - 0.02, 0.59)
  # z -> (gamma, beta) bus
  ax.plot([4.82, xs[-1] + 0.375], [1.32, 1.32], color=C_MOD, lw=0.7, zorder=1)
  ax.text(
    (xs[0] + xs[-1]) / 2 + 0.375,
    1.88,
    r"$(\gamma_i,\beta_i)=W_i\,\mathbf{z}+\mathbf{b}_i$,   $h\leftarrow(1+\gamma_i)\odot h+\beta_i$  (per block or stage)",
    ha="center",
    va="center",
    fontsize=6.0,
    color=C_MOD,
  )
  ax.text(
    (xs[0] + xs[-1]) / 2 + 0.375,
    1.63,
    "(AdaLN-Zero in transformer / state-space backbones)",
    ha="center",
    va="center",
    fontsize=5.6,
    color=C_MOD,
    style="italic",
  )
  arrow(ax, xs[-1] + 0.77, 0.59, 8.55, 0.59)
  ax.text(8.62, 0.59, r"$\hat{s}$", ha="left", va="center", fontsize=8)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--cn2", default="4.400000e-09")
  ap.add_argument("--row", type=int, default=0)
  ap.add_argument("--symbol", type=int, default=14)
  args = ap.parse_args()
  sig, pil = load(args.cn2, args.row, args.symbol)

  set_style()
  fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.45))
  fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.0, hspace=0.02)
  for ax, draw, lab in zip(axes, (panel_concat, panel_film), ("(a)", "(b)"), strict=False):
    ax.set_xlim(0, 9.0)
    ax.set_ylim(0, 2.25)
    ax.set_aspect("equal")
    ax.axis("off")
    draw(ax, sig, pil)
    ax.text(0.0, 2.22, lab, ha="left", va="top", fontsize=7, fontweight="bold")
  OUT.mkdir(parents=True, exist_ok=True)
  fig.savefig(OUT / "conditioning.pdf")
  fig.savefig(OUT / "conditioning.png", dpi=300)
  print("wrote", OUT / "conditioning.pdf")


if __name__ == "__main__":
  main()
