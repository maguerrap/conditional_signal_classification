#!/usr/bin/env python3
"""Generate Figure 1 (`pipeline_architecture.png`): end-to-end conditional classification schematic.

Uses real anti-aliased `study50_pilots_hrmix` physics (1000x1000 grid, Cn2 = 2.5e-8 m^-2/3)
so the displayed clean beams (Y_0^{ref}, Y_0) and received turbulent speckle patterns
(Y^{ref}, Y) come directly from the exact anti-aliased propagator used in the paper.

Fixes two clarity issues from the earlier hand-drawn schematic:
  1. The top dashed arrow feeds ONLY the known mode label k (s^{ref}) into the Reference
     Encoder h_phi -- never the clean initial beam intensity Y_0^{ref}.
  2. Clean arrow routing and padded boxes with zero arrow-to-text overlap.

Writes:
  - optics_letters/arxiv/figures/pipeline_architecture.png (300 dpi)
  - optics_letters/figures/diagrams/pipeline_architecture.png (300 dpi)
  - optics_letters/figures/diagrams/pipeline_architecture.pdf
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from csc.generate.config import GenerateConfig
from csc.generate.lg import mode_basis, superpose
from csc.generate.simulate import Propagator


def generate_thumbnails() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Simulate clean and turbulent intensities for pilot LG_{1,4} and signal (1,0,1,1)."""
  cfg = GenerateConfig(
    resolution=1000,
    dx=5e-5,
    dz=2.5e-2,
    nz=100,
    pml_width=80,
    n_pilots=4,
    sensor_pool=1,
  )
  prop = Propagator(cfg)
  basis = np.asarray(mode_basis(cfg.simulation_config(), cfg.beam, cfg.modes))
  # Pilot: LG_{1,4} (mode 1, iconic double-ring profile); Signal: LG_{0,1} + LG_{0,-6} + LG_{1,9}
  coeff_sig = np.array([1.0, 0.0, 1.0, 1.0], dtype=np.complex64)
  psi0_ref = basis[1]
  psi0_sig = np.asarray(superpose(basis, coeff_sig))

  # Propagate both through the exact same anti-aliased turbulence realization (Cn2 = 2.5e-8)
  sym_out, pil_out = prop.run(coeff_sig, cn2=2.5e-8, seed=42)

  # Crop central 42% for crisp visual framing of the beams and speckle envelopes
  n = psi0_ref.shape[0]
  pad = int(0.29 * n)
  sl = slice(pad, n - pad)

  def _norm_sqrt(field: np.ndarray, gamma: float, clip_pct: float = 99.8) -> np.ndarray:
    inten = np.abs(field[sl, sl]) ** 2
    scale = float(np.percentile(inten, clip_pct)) + 1e-30
    inten = np.clip(inten / scale, 0.0, 1.0)
    return np.power(inten, gamma)

  y0_ref = _norm_sqrt(psi0_ref, gamma=0.62, clip_pct=100.0)
  y0_sig = _norm_sqrt(psi0_sig, gamma=0.62, clip_pct=100.0)
  y_ref = _norm_sqrt(pil_out[1], gamma=0.45, clip_pct=99.6)
  y_sig = _norm_sqrt(sym_out, gamma=0.45, clip_pct=99.6)
  return y0_ref, y0_sig, y_ref, y_sig


def draw_diagram(y0_ref: np.ndarray, y0_sig: np.ndarray, y_ref: np.ndarray, y_sig: np.ndarray) -> None:
  plt.rcParams.update(
    {
      "font.family": "sans-serif",
      "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
      "mathtext.fontset": "dejavusans",
    }
  )

  fig, ax = plt.subplots(figsize=(13.6, 3.85), dpi=300)
  ax.set_xlim(0.0, 13.6)
  ax.set_ylim(0.0, 3.85)
  ax.set_aspect("equal")
  ax.axis("off")

  # Color palette (clean academic style matching original Fig. 1)
  c_navy = "#1E3A5F"
  c_orange = "#C85A00"
  c_peach_fc = "#FDEEE2"
  c_peach_ec = "#F3CEB2"
  c_purple_txt = "#5C4B8A"
  c_purple_fc = "#EEEAF7"
  c_purple_ec = "#C5B9E0"
  c_green_txt = "#147A53"
  c_green_fc = "#E3F6EE"
  c_green_ec = "#A2DEC4"
  c_gray_fc = "#F2F2F2"
  c_gray_ec = "#CCCCCC"
  c_arrow = "#444444"

  def draw_thumb(img: np.ndarray, x: float, y: float, size: float, label: str, label_color: str = c_navy):
    ax.imshow(
      img,
      cmap="inferno",
      extent=(x, x + size, y, y + size),
      origin="lower",
      interpolation="bilinear",
      zorder=3,
    )
    ax.add_patch(
      Rectangle((x, y), size, size, fill=False, ec="#BDBDBD", lw=1.2, zorder=4)
    )
    ax.text(
      x + size / 2,
      y - 0.14,
      label,
      ha="center",
      va="top",
      fontsize=11,
      color=label_color,
      zorder=5,
    )

  def draw_box(x: float, y: float, w: float, h: float, title: str, subtitle: str, fc: str, ec: str, tc: str):
    ax.add_patch(
      FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        fc=fc,
        ec=ec,
        lw=1.6,
        zorder=2,
      )
    )
    ax.text(
      x + w / 2,
      y + h * 0.64,
      title,
      ha="center",
      va="center",
      fontsize=11.0,
      fontweight="bold",
      color=tc,
      zorder=5,
    )
    ax.text(
      x + w / 2,
      y + h * 0.30,
      subtitle,
      ha="center",
      va="center",
      fontsize=10.0,
      color=tc,
      zorder=5,
    )

  def draw_arrow(x0: float, y0: float, x1: float, y1: float, color: str = c_arrow, lw: float = 1.7, ls: str = "-"):
    ax.add_patch(
      FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>",
        mutation_scale=13,
        color=color,
        lw=lw,
        ls=ls,
        shrinkA=0,
        shrinkB=0,
        zorder=4,
      )
    )

  # Layout coordinates
  s = 1.24  # thumbnail size
  y_top = 1.98
  y_bot = 0.28
  x_in = 0.42

  # Dashed pilot highlight box around Y_0^{ref}
  pad_box = 0.14
  ax.add_patch(
    Rectangle(
      (x_in - pad_box, y_top - 0.44),
      s + 2 * pad_box,
      s + 0.56,
      fill=False,
      ec=c_navy,
      lw=1.5,
      ls="--",
      zorder=2,
    )
  )
  draw_thumb(y0_ref, x_in, y_top, s, r"Pilot $Y_0^{\mathrm{ref}}$")
  draw_thumb(y0_sig, x_in, y_bot, s, r"Signal $Y_0$")

  # Turbulent medium block
  x_med, y_med, w_med, h_med = 3.15, 0.22, 1.78, 3.00
  ax.add_patch(
    FancyBboxPatch(
      (x_med, y_med),
      w_med,
      h_med,
      boxstyle="round,pad=0.02,rounding_size=0.18",
      fc=c_peach_fc,
      ec=c_peach_ec,
      lw=1.6,
      zorder=2,
    )
  )
  ax.text(
    x_med + w_med / 2,
    y_med + h_med * 0.61,
    "Turbulent\nMedium",
    ha="center",
    va="center",
    fontsize=12.5,
    fontweight="bold",
    color=c_orange,
    zorder=5,
  )
  ax.text(
    x_med + w_med / 2,
    y_med + h_med * 0.34,
    r"$(\delta n,\, C_n^2)$",
    ha="center",
    va="center",
    fontsize=12.0,
    color=c_orange,
    zorder=5,
  )
  ax.text(
    x_med + w_med / 2,
    y_med + h_med * 0.16,
    "same realization",
    ha="center",
    va="center",
    fontsize=9.2,
    style="italic",
    color="#A8551A",
    zorder=5,
  )

  # Arrows into medium
  draw_arrow(x_in + s + 0.22, y_top + s / 2, x_med - 0.08, y_top + s / 2)
  draw_arrow(x_in + s + 0.22, y_bot + s / 2, x_med - 0.08, y_bot + s / 2)

  # Received turbulent patterns
  x_rec = 5.76
  draw_thumb(y_ref, x_rec, y_top, s, r"Received Pilot $Y^{\mathrm{ref}}$")
  draw_thumb(y_sig, x_rec, y_bot, s, r"Received Signal $Y$")

  # Arrows out of medium
  draw_arrow(x_med + w_med + 0.08, y_top + s / 2, x_rec - 0.08, y_top + s / 2)
  draw_arrow(x_med + w_med + 0.08, y_bot + s / 2, x_rec - 0.08, y_bot + s / 2)

  # Reference encoder & spatial backbone boxes (generous width -> zero overlap!)
  x_net = 8.15
  w_net = 2.85
  h_net = 0.90
  y_enc = y_top + (s - h_net) / 2
  y_bb = y_bot + (s - h_net) / 2

  draw_box(
    x_net,
    y_enc,
    w_net,
    h_net,
    r"Reference Encoder $h_\phi$",
    "(DeepSets)",
    c_purple_fc,
    c_purple_ec,
    c_purple_txt,
  )
  draw_box(
    x_net,
    y_bb,
    w_net,
    h_net,
    r"Spatial Backbone $f_\theta$",
    "(CNN / ResNet / ViT / FNO / ...)",
    c_green_fc,
    c_green_ec,
    c_green_txt,
  )

  # Arrows from received images to encoder & backbone (stopping cleanly at box edge)
  draw_arrow(x_rec + s + 0.08, y_top + s / 2, x_net - 0.08, y_top + s / 2)
  draw_arrow(x_rec + s + 0.08, y_bot + s / 2, x_net - 0.08, y_bot + s / 2)

  # Top dashed arrow: Known Mode Label s^{ref} ONLY (not clean Y_0^{ref}) -> h_phi
  y_dash = 3.52
  x_start_dash = x_in + s / 2
  x_end_dash = x_net + w_net / 2
  ax.plot(
    [x_start_dash, x_start_dash, x_end_dash],
    [y_top + s + 0.14, y_dash, y_dash],
    color=c_navy,
    lw=1.6,
    ls="--",
    zorder=3,
  )
  draw_arrow(x_end_dash, y_dash, x_end_dash, y_enc + h_net + 0.06, color=c_navy, lw=1.6, ls="--")
  ax.text(
    (x_start_dash + x_end_dash) / 2,
    y_dash + 0.09,
    r"Known Pilot Mode Label $s^{\mathrm{ref}}$",
    ha="center",
    va="bottom",
    fontsize=11.0,
    color=c_navy,
    zorder=5,
  )

  # Vertical conditioning arrow: h_phi -> f_theta
  draw_arrow(
    x_end_dash,
    y_enc - 0.04,
    x_end_dash,
    y_bb + h_net + 0.06,
    color=c_purple_txt,
    lw=1.9,
    ls="--",
  )
  ax.text(
    x_end_dash + 0.14,
    (y_enc + y_bb + h_net) / 2,
    "Conditioning $\\mathbf{z}$\n(FiLM / AdaLN-Zero)",
    ha="left",
    va="center",
    fontsize=9.6,
    color=c_purple_txt,
    zorder=5,
  )

  # Predicted mode output box
  x_out = 11.72
  w_out = 1.72
  h_out = 0.86
  y_out = y_bot + (s - h_out) / 2
  draw_box(
    x_out,
    y_out,
    w_out,
    h_out,
    "Predicted Mode",
    r"$\hat{s} \in \{1, \ldots, 15\}$",
    c_gray_fc,
    c_gray_ec,
    "#111111",
  )
  draw_arrow(x_net + w_net + 0.06, y_bot + s / 2, x_out - 0.08, y_bot + s / 2, color="#222222", lw=2.0)

  # Save outputs
  out_paths = [
    ROOT / "optics_letters" / "arxiv" / "figures" / "pipeline_architecture.png",
    ROOT / "optics_letters" / "figures" / "diagrams" / "pipeline_architecture.png",
    ROOT / "optics_letters" / "figures" / "diagrams" / "pipeline_architecture.pdf",
  ]
  for p in out_paths:
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    print(f"Wrote {p}", flush=True)
  plt.close(fig)


def main() -> int:
  y0_ref, y0_sig, y_ref, y_sig = generate_thumbnails()
  draw_diagram(y0_ref, y0_sig, y_ref, y_sig)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
