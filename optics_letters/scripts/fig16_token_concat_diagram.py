#!/usr/bin/env python3
"""Minimal schematic of token concatenation, same style as the conditioning
diagram.  Checked against csc/models/backbones/vit.py (``_reference_tokens``, ``token_concat`` and
``token_concat_mid`` paths):

(a) token_concat: signal and each pilot are patchified by the SAME patch embedding (which adds the
    positional code p(x)); every pilot token additionally gets a learned modality vector m and the
    learned embedding e(k) of its mode label.  The pilot tokens are appended to the signal tokens and
    every block mixes jointly; signal tokens (plus registers where present) are pooled for the head.
(b) token_concat_mid (ViT): the first half of the blocks sees the signal tokens alone; the pilot
    tokens join at block L/2.

Usage: python optics_letters/scripts/fig16_token_concat_diagram.py [--cn2 4.400000e-09]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from optics_letters.scripts._common import ROOT, set_style
from optics_letters.scripts.fig08_conditioning_diagram import (
  C_PIL,
  C_SIG,
  MODES,
  arrow,
  box,
  load,
  thumb,
)

OUT = ROOT / "optics_letters" / "figures" / "diagrams"
C_TOK = "#009E73"
FACE_SIG, FACE_PIL = "#D9D9D9", "#FBE3D6"


def token_row(ax, x, y, n, w, face, edge, lw=0.5):
  for i in range(n):
    ax.add_patch(Rectangle((x + i * w, y), w * 0.86, w * 0.86, fc=face, ec=edge, lw=lw, zorder=3))


def sequence(ax, x, y, w=0.075, n=4, with_pilots=True):
  """Signal tokens followed by K=4 groups of pilot tokens; returns right edge."""
  token_row(ax, x, y, n, w, FACE_SIG, C_SIG)
  ax.text(x + n * w / 2, y + 0.13, "signal", ha="center", va="bottom", fontsize=5.2)
  xe = x + n * w
  if with_pilots:
    for k in range(4):
      xk = xe + 0.06 + k * (n * w + 0.06)
      token_row(ax, xk, y, n, w, FACE_PIL, C_PIL)
      ax.text(
        xk + n * w / 2,
        y + 0.13,
        f"$k={k + 1}$",
        ha="center",
        va="bottom",
        fontsize=5.0,
        color=C_PIL,
      )
    xe = xe + 4 * (n * w + 0.06)
  return xe


def tokenizer(ax, sig, pil, x0=0.25):
  """Thumbnails -> shared patch embedding + p(x); pilots also + m + e(k)."""
  thumb(ax, sig, x0, 1.38, 0.5, edge=C_SIG, lw=0.8)
  ax.text(x0 + 0.25, 1.93, r"signal $Y$", ha="center", va="bottom", fontsize=6.2)
  for k in range(4):
    thumb(ax, pil[k], x0 + 0.62 + 0.4 * k, 1.44, 0.34, edge=C_PIL, lw=0.7)
    ax.text(x0 + 0.79 + 0.4 * k, 1.36, MODES[k], ha="center", va="top", fontsize=4.6, color=C_PIL)
  ax.text(
    x0 + 1.4,
    1.93,
    r"pilots $Y^{\mathrm{ref},k}$",
    ha="center",
    va="bottom",
    fontsize=6.2,
    color=C_PIL,
  )
  arrow(ax, x0 + 1.15, 1.2, x0 + 1.15, 1.03)
  box(ax, x0 - 0.05, 0.62, 2.4, 0.4, r"shared patch embedding $+\,p(\mathbf{x})$", fs=6.0)
  ax.text(
    x0 + 1.15, 0.5, r"pilot tokens: $+\,m+e(k)$", ha="center", va="top", fontsize=6.0, color=C_PIL
  )


def panel_input(ax, sig, pil):
  tokenizer(ax, sig, pil)
  arrow(ax, 2.62, 0.82, 2.85, 0.82)
  xe = sequence(ax, 2.9, 0.78)
  ax.text((2.9 + xe) / 2, 1.08, "joint token sequence", ha="center", va="bottom", fontsize=6.0)
  arrow(ax, xe + 0.05, 0.82, xe + 0.25, 0.82)
  box(
    ax,
    xe + 0.27,
    0.55,
    1.35,
    0.55,
    "blocks $1\\ldots L$\njoint mixing",
    fs=6.0,
    fc="#D5EFE6",
    ec=C_TOK,
  )
  arrow(ax, xe + 1.64, 0.82, xe + 1.85, 0.82)
  box(ax, xe + 1.87, 0.6, 0.95, 0.45, "pool signal\n(+ registers)", fs=5.5)
  arrow(ax, xe + 2.84, 0.82, xe + 3.05, 0.82)
  ax.text(xe + 3.1, 0.82, r"$\hat{s}$", ha="left", va="center", fontsize=8)


def panel_mid(ax, sig, pil):
  tokenizer(ax, sig, pil)
  # signal-only first half
  arrow(ax, 2.62, 0.95, 2.85, 1.25)
  xs = sequence(ax, 2.9, 1.25, with_pilots=False)
  arrow(ax, xs + 0.05, 1.29, xs + 0.25, 1.29)
  box(ax, xs + 0.27, 1.05, 1.25, 0.5, "blocks $1\\ldots L/2$\nsignal only", fs=6.0)
  # pilots wait, then join
  arrow(ax, 2.62, 0.7, 2.85, 0.42, color=C_PIL)
  for k in range(4):
    token_row(ax, 2.9 + k * 0.36, 0.38, 4, 0.075, FACE_PIL, C_PIL)
  ax.text(2.9 + 0.7, 0.3, "pilot tokens (held)", ha="center", va="top", fontsize=5.4, color=C_PIL)
  xj = xs + 1.75
  arrow(ax, xs + 1.54, 1.29, xj, 0.95)
  arrow(ax, 2.9 + 1.45, 0.42, xj, 0.75, color=C_PIL)
  ax.add_patch(plt.Circle((xj + 0.1, 0.85), 0.09, fc="white", ec=C_TOK, lw=0.8, zorder=3))
  ax.text(
    xj + 0.1, 0.85, r"$\oplus$", ha="center", va="center", fontsize=6.5, color=C_TOK, zorder=4
  )
  ax.text(xj + 0.1, 0.71, "append\nat $L/2$", ha="center", va="top", fontsize=5.4, color=C_TOK)
  arrow(ax, xj + 0.2, 0.85, xj + 0.4, 0.85)
  box(
    ax,
    xj + 0.42,
    0.6,
    1.35,
    0.5,
    "blocks $L/2{+}1\\ldots L$\njoint mixing",
    fs=6.0,
    fc="#D5EFE6",
    ec=C_TOK,
  )
  arrow(ax, xj + 1.79, 0.85, xj + 2.0, 0.85)
  box(ax, xj + 2.02, 0.63, 0.95, 0.45, "pool signal\n(+ registers)", fs=5.5)
  arrow(ax, xj + 2.99, 0.85, xj + 3.18, 0.85)
  ax.text(xj + 3.23, 0.85, r"$\hat{s}$", ha="left", va="center", fontsize=8)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--cn2", default="4.400000e-09")
  ap.add_argument("--row", type=int, default=0)
  ap.add_argument("--symbol", type=int, default=14)
  args = ap.parse_args()
  sig, pil = load(args.cn2, args.row, args.symbol)
  set_style()
  fig, axes = plt.subplots(2, 1, figsize=(7.0, 2.9))
  fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.0, hspace=0.04)
  for ax, draw, lab in zip(axes, (panel_input, panel_mid), ("(a)", "(b)"), strict=False):
    ax.set_xlim(0, 9.4)
    ax.set_ylim(0.15, 2.1)
    ax.set_aspect("equal")
    ax.axis("off")
    draw(ax, sig, pil)
    ax.text(0.0, 2.08, lab, ha="left", va="top", fontsize=7, fontweight="bold")
  OUT.mkdir(parents=True, exist_ok=True)
  fig.savefig(OUT / "token_concat_diagram.pdf")
  fig.savefig(OUT / "token_concat_diagram.png", dpi=300)
  print("wrote", OUT / "token_concat_diagram.pdf")


if __name__ == "__main__":
  main()
