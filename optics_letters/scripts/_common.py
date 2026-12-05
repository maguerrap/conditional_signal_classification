#!/usr/bin/env python3
"""Shared paper plotting constants/helpers and hero figure entrypoint (`study50_pilots_hrmix`).

This module defines the shared style, constants (`BACKBONES`, `CN2`, `STRONG`, `RYTOV_COEF`,
`ARMS`), and run-loading helpers imported by the figure scripts in `optics_letters/scripts/` and table scripts in `scripts/paper/`. Running it as a
CLI delegates to `optics_letters/scripts/fig02_09_10_hero_and_all_backbones.py` (uniform 1000x1000x200 dataset `study50_pilots_hrmix`).
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "pilot_study"
DATA = ROOT / "data" / "v2" / "study50_pilots_hrmix"

CN2 = np.array(
  [
    4.4e-10,
    8.0e-10,
    1.4e-9,
    2.5e-9,
    4.4e-9,
    8.0e-9,
    1.4e-8,
    2.5e-8,
    4.4e-8,
    6.0e-8,
    7.0e-8,
    7.5e-8,
    8.0e-8,
  ]
)
STRONG = slice(9, 13)  # top-4 levels {6.0, 7.0, 7.5, 8.0}e-8
LRS = ("1e-4", "3e-4", "1e-3", "3e-3", "5e-3", "1e-2")
BACKBONES = {
  "cnn": "CNN-3",
  "resnet": "ResNet-18 (GN)",
  "convnext": "ConvNeXt-F",
  "shufflenet": "ShuffleNet-V2",
  "fno": "FNO-2D",
  "mixer": "MLP-Mixer",
  "vit": "ViT-Tiny",
  "swin": "Swin-Tiny",
  "funnel_vit": "Funnel-ViT",
  "vmamba": "VMamba",
}
HERO_BACKBONES = ("vit", "resnet", "shufflenet", "funnel_vit", "convnext", "fno")

# Plotted arms. "same_cn2_best" is a virtual arm: best of the candidate run arms below.
ARMS = {
  # key: (legend label, colour, linestyle, marker, candidate run arms)
  "plain": ("No pilots", "#000000", "-", "o", ("plain",)),
  "same_cn2_best": (
    r"Pilots from other realizations (same $C_n^2$), best mechanism",
    "#999999",
    "--",
    "s",
    ("same_cn2_spatial", "same_cn2_global"),
  ),
  "same_real_global": (
    "Same-realization pilots: set encoder + FiLM/AdaLN-Zero",
    "#0072B2",
    "-",
    "^",
    ("same_real_global",),
  ),
  "same_real_spatial": (
    "Same-realization pilots: channel concatenation",
    "#D55E00",
    "-",
    "D",
    ("same_real_spatial",),
  ),
}
CLASSICAL_COLOR = "#009E73"

# Plane-wave Rytov variance sigma_R^2 = 1.23 C_n^2 k_0^{7/6} n_0^{-5/6} L^{11/6}, k_0 = 2 pi / lambda (exact PWE).
N0, WAVELENGTH, PATH = 1.33, 632.8e-9, 2.5
RYTOV_COEF = 1.23 * (2 * np.pi / WAVELENGTH) ** (7 / 6) * N0 ** (-5 / 6) * PATH ** (11 / 6)


def set_style() -> None:
  """Optics Letters house style: Helvetica-like 6.5-8 pt, thin axes, embedded vector fonts."""
  for path in glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyreheros-*.otf"):
    font_manager.fontManager.addfont(path)
  mpl.rcParams.update(
    {
      "font.family": "sans-serif",
      "font.sans-serif": ["TeX Gyre Heros", "Helvetica", "Arial", "DejaVu Sans"],
      "mathtext.fontset": "custom",
      "mathtext.rm": "TeX Gyre Heros",
      "mathtext.it": "TeX Gyre Heros:italic",
      "mathtext.bf": "TeX Gyre Heros:bold",
      "font.size": 7,
      "axes.labelsize": 7,
      "axes.titlesize": 7,
      "xtick.labelsize": 6.5,
      "ytick.labelsize": 6.5,
      "legend.fontsize": 6.5,
      "axes.linewidth": 0.6,
      "xtick.major.width": 0.6,
      "ytick.major.width": 0.6,
      "xtick.minor.width": 0.4,
      "ytick.minor.width": 0.4,
      "xtick.direction": "in",
      "ytick.direction": "in",
      "ytick.right": True,
      "lines.linewidth": 1.1,
      "lines.markersize": 2.6,
      "savefig.dpi": 600,
      "pdf.fonttype": 42,
      "ps.fonttype": 42,
    }
  )


# ----------------------------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------------------------
def _latest_finished_run_per_seed(arm_dir: Path) -> list[Path]:
  """One finished run per seed (latest DONE run if a cell was re-run under a new config hash)."""
  runs = []
  for seed_dir in sorted(arm_dir.glob("seed*")):
    cands = [
      p
      for p in seed_dir.iterdir()
      if (p / "DONE").exists()
      and (p / "eval" / "best" / "results.h5").exists()
      and (p / "summary.json").exists()
    ]
    if cands:
      runs.append(max(cands, key=lambda p: p.stat().st_mtime))
  return runs


def _read_run(run: Path) -> dict:
  val = json.loads((run / "summary.json").read_text())["best_value"] * 100
  acc, xent = np.full(len(CN2), np.nan), np.full(len(CN2), np.nan)
  with h5py.File(run / "eval" / "best" / "results.h5", "r") as f:
    table = f["table"][:]
    overall = float(f["scalars/lg15/res50_bin20/test/all_cn2/accuracy"][()]) * 100
  for row in table:
    ds = row["dataset"].decode() if isinstance(row["dataset"], bytes) else row["dataset"]
    if "/cn2_" not in ds:
      continue
    i = int(np.argmin(np.abs(np.log(CN2) - np.log(row["cn2"]))))
    metric = row["metric"].decode() if isinstance(row["metric"], bytes) else row["metric"]
    if metric == "accuracy":
      acc[i] = row["value"] * 100
    elif metric == "nll":
      xent[i] = row["value"] / np.log(2)  # nats -> bits
  return {"val": val, "acc": acc, "xent": xent, "overall": overall}


def strong_gap(curves: dict, bb: str) -> float:
  return float(
    curves[(bb, "same_real_spatial")]["acc"][:, STRONG].mean()
    - curves[(bb, "plain")]["acc"][:, STRONG].mean()
  )


# ----------------------------------------------------------------------------------------------
# Classical zero-parameter pilot decoder, recomputed from the test shards (optional)
# ----------------------------------------------------------------------------------------------
def classical_template_accuracy() -> np.ndarray:
  """Incoherent subset-template matcher on raw intensity (cosine similarity), per C_n^2."""
  acc = np.zeros(len(CN2))
  for i, c in enumerate(CN2):
    with h5py.File(DATA / "test" / f"csc-v2_cn2-{c:.6e}_test.h5", "r") as f:
      sym = np.abs(f["psi_symbol"][:]) ** 2
      pil = np.abs(f["psi_pilot"][:]) ** 2
      coeffs = np.array(json.loads(f.attrs["class_coefficients"].split(":", 1)[1]))
    subsets = (np.abs(coeffs[:, :4]) > 0).astype(np.float64)
    r, k = sym.shape[:2]
    sym = sym.reshape(r, k, -1)
    pil = pil.reshape(r, k, 4, -1)
    templ = np.einsum("sj,rkjp->rksp", subsets / subsets.sum(1, keepdims=True), pil)
    num = np.einsum("rkp,rksp->rks", sym, templ)
    den = np.linalg.norm(sym, axis=-1)[..., None] * np.linalg.norm(templ, axis=-1) + 1e-30
    acc[i] = 100 * np.mean(np.argmax(num / den, axis=-1) == np.arange(k)[None, :])
  return acc


# ----------------------------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------------------------
def plot(
  curves: dict,
  arms: list[str],
  classical: np.ndarray | None,
  backbones: list[str],
  metric: str,
  out: Path,
  name: str,
) -> None:
  set_style()
  ncol = 3 if len(backbones) <= 6 else 5
  nrow = int(np.ceil(len(backbones) / ncol))
  height = 1.55 * nrow + 0.5
  fig, axes = plt.subplots(
    nrow, ncol, figsize=(7.0, height), sharex=True, sharey=True, squeeze=False
  )
  fig.subplots_adjust(
    left=0.075,
    right=0.985,
    bottom=0.12 if nrow == 2 else 0.2,
    top=1 - 0.5 / height,
    wspace=0.07,
    hspace=0.12,
  )
  letters = "abcdefghij"
  for idx, bb in enumerate(backbones):
    ax = axes[idx // ncol, idx % ncol]
    if metric == "acc":
      ax.axvspan(5.5e-8, 1.0e-7, color="0.93", zorder=0, lw=0)
    for key in arms:
      label, color, ls, marker, _ = ARMS[key]
      y = curves[(bb, key)][metric]
      mu, sd = y.mean(0), y.std(0, ddof=1)
      ax.fill_between(CN2, mu - sd, mu + sd, color=color, alpha=0.22, lw=0)
      ax.plot(
        CN2,
        mu,
        color=color,
        ls=ls,
        marker=marker,
        label=label,
        mfc="white" if key == "same_cn2_best" else color,
        mew=0.7,
      )
    if metric == "acc" and classical is not None:
      ax.plot(
        CN2, classical, color=CLASSICAL_COLOR, ls=":", lw=1.2, label="Template-matching decoder"
      )
    ax.set_xscale("log")
    ax.set_xlim(3.5e-10, 1.0e-7)
    ax.set_ylim((55, 101.5) if metric == "acc" else (0, 1.9))
    ax.text(
      0.04,
      0.05 if metric == "acc" else 0.95,
      f"({letters[idx]}) {BACKBONES[bb]}",
      transform=ax.transAxes,
      fontsize=7,
      fontweight="bold",
      va="bottom" if metric == "acc" else "top",
    )
    if metric == "acc":
      ax.text(
        0.04,
        0.16,
        rf"strong: +{strong_gap(curves, bb):.1f} pp",
        transform=ax.transAxes,
        fontsize=6,
        color="#D55E00",
      )
    if idx % ncol == 0:
      ax.set_ylabel("Test accuracy (%)" if metric == "acc" else "Cross-entropy (bits)")
    if idx // ncol == nrow - 1:
      ax.set_xlabel(r"$C_n^2$ (m$^{-2/3}$)")
    if idx // ncol == 0:
      top = ax.secondary_xaxis(
        "top", functions=(lambda x: x * RYTOV_COEF, lambda s: s / RYTOV_COEF)
      )
      top.tick_params(direction="in", which="both", labelsize=6)
      if idx % ncol == ncol // 2:
        top.set_xlabel(r"Rytov variance $\sigma_R^2$", labelpad=2)
  for j in range(len(backbones), nrow * ncol):
    axes[j // ncol, j % ncol].set_visible(False)

  handles, labels = axes[0, 0].get_legend_handles_labels()
  fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=len(handles) if len(handles) <= 3 else 2,
    frameon=False,
    bbox_to_anchor=(0.53, 1.0),
    columnspacing=1.6,
    handlelength=2.4,
    borderaxespad=0.1,
  )
  out.mkdir(parents=True, exist_ok=True)
  for ext in ("pdf", "png"):
    fig.savefig(out / f"{name}.{ext}")
  plt.close(fig)


def main() -> int:
  from optics_letters.scripts.fig02_09_10_hero_and_all_backbones import main as hrmix_main

  return hrmix_main()


if __name__ == "__main__":
  raise SystemExit(main())
