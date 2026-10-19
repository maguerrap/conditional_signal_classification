#!/usr/bin/env python3
"""Paper figures: per-backbone accuracy (hero) and cross-entropy (appendix) vs. C_n^2.

Hero (main text, double column, 2x3): ViT-Tiny, ResNet-18, ShuffleNet-V2, Funnel-ViT, ConvNeXt-F,
FNO-2D (chosen with the PI; ordered by strong-turbulence gap). Curves:
  - no pilots (plain),
  - same-realization pilots via set encoder + FiLM / AdaLN-Zero ("global"),
  - same-realization pilots via channel concatenation ("spatial").
Lines are means, bands +-1 sample std (ddof=1) over N=5 seeds.

Appendix: ``--backbones all`` (2x5 grid, all 10 backbones), ``--metric xent`` (test cross-entropy
in bits/symbol, an upper bound on H(l | A_Z) / H(l | A_Z, R)), and ``--with-cn2`` adds the
statistics-only control: pilots from *other* realizations at the same C_n^2. For that control the
best configuration over {channel concat, set encoder + FiLM/AdaLN} x {all learning rates on disk}
is used (selected on validation), so the control is as strong as the data allow.
``--classical`` adds the zero-parameter pilot template decoder (off by default).

Selection protocol (no test-set peeking): from-scratch 10k-step runs only, N=5 seeds required.
For every (backbone, arm) the configuration (learning rate, and for the C_n^2 control also the
mechanism) is chosen by mean *validation* accuracy over seeds (``summary.json: best_value``);
the test curves of that configuration are reported.

NOTE: this script never writes ``optics_letters/figures/hero/hero_data.json`` -- that file holds
the validation-best learning rates read by ``scripts/paper/run_p0_queue.sh`` and must stay fixed
while the queue runs. Plot data go to ``<name>_plot_data.json``.

Usage:
  python scripts/paper/plot_hero.py                                       # main-text hero
  python scripts/paper/plot_hero.py --backbones all --with-cn2 --name supp_acc_all \
      --out optics_letters/figures/supplement
  python scripts/paper/plot_hero.py --backbones all --with-cn2 --metric xent --name supp_xent_all \
      --out optics_letters/figures/supplement
"""

from __future__ import annotations

import argparse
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
DATA = ROOT / "data" / "v2" / "study50_pilots"

CN2 = np.array([4.4e-10, 8.0e-10, 1.4e-9, 2.5e-9, 4.4e-9, 8.0e-9, 1.4e-8, 2.5e-8, 4.4e-8,
                6.0e-8, 7.0e-8, 7.5e-8, 8.0e-8])
STRONG = slice(9, 13)  # top-4 levels {6.0, 7.0, 7.5, 8.0}e-8
LRS = ("1e-4", "3e-4", "1e-3", "3e-3", "5e-3", "1e-2")
BACKBONES = {
  "cnn": "CNN-3", "resnet": "ResNet-18 (GN)", "convnext": "ConvNeXt-F",
  "shufflenet": "ShuffleNet-V2", "fno": "FNO-2D", "mixer": "MLP-Mixer", "vit": "ViT-Tiny",
  "swin": "Swin-Tiny", "funnel_vit": "Funnel-ViT", "vmamba": "VMamba",
}
HERO_BACKBONES = ("vit", "resnet", "shufflenet", "funnel_vit", "convnext", "fno")

# Plotted arms. "same_cn2_best" is a virtual arm: best of the candidate run arms below.
ARMS = {
  # key: (legend label, colour, linestyle, marker, candidate run arms)
  "plain": ("No pilots", "#000000", "-", "o", ("plain",)),
  "same_cn2_best": (r"Pilots from other realizations (same $C_n^2$), best mechanism",
                    "#999999", "--", "s", ("same_cn2_spatial", "same_cn2_global")),
  "same_real_global": ("Same-realization pilots: set encoder + FiLM/AdaLN", "#0072B2", "-", "^",
                       ("same_real_global",)),
  "same_real_spatial": ("Same-realization pilots: channel concatenation", "#D55E00", "-", "D",
                        ("same_real_spatial",)),
}
CLASSICAL_COLOR = "#009E73"

# Plane-wave Rytov variance sigma_R^2 = 1.23 C_n^2 k^{7/6} L^{11/6}, k = 2 pi n0 / lambda.
# NOTE: uses the simulation parameters; flagged for double-checking in the manuscript.
N0, WAVELENGTH, PATH = 1.33, 632.8e-9, 2.5
RYTOV_COEF = 1.23 * (2 * np.pi * N0 / WAVELENGTH) ** (7 / 6) * PATH ** (11 / 6)


def set_style() -> None:
  """Optics Letters house style: Helvetica-like 6.5-8 pt, thin axes, embedded vector fonts."""
  for path in glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyreheros-*.otf"):
    font_manager.fontManager.addfont(path)
  mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["TeX Gyre Heros", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "TeX Gyre Heros",
    "mathtext.it": "TeX Gyre Heros:italic",
    "mathtext.bf": "TeX Gyre Heros:bold",
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True,
    "lines.linewidth": 1.1, "lines.markersize": 2.6,
    "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
  })


# ----------------------------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------------------------
def _latest_finished_run_per_seed(arm_dir: Path) -> list[Path]:
  """One finished run per seed (latest DONE run if a cell was re-run under a new config hash)."""
  runs = []
  for seed_dir in sorted(arm_dir.glob("seed*")):
    cands = [p for p in seed_dir.iterdir() if (p / "DONE").exists()
             and (p / "eval" / "best" / "results.h5").exists() and (p / "summary.json").exists()]
    if cands:
      runs.append(max(cands, key=lambda p: p.stat().st_mtime))
  return runs


def _read_run(run: Path) -> dict:
  val = json.loads((run / "summary.json").read_text())["best_value"] * 100
  acc, xent = np.full(len(CN2), np.nan), np.full(len(CN2), np.nan)
  with h5py.File(run / "eval" / "best" / "results.h5", "r") as f:
    table = f["table"][:]
    overall = float(f["scalars/lg15/res50_bin10/test/all_cn2/accuracy"][()]) * 100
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


def select_curves(min_seeds: int = 5) -> dict:
  """For each (backbone, plotted arm): pick (run arm, LR) by mean val accuracy over seeds."""
  out: dict = {}
  for bb in BACKBONES:
    for key, (*_, candidates) in ARMS.items():
      best = None
      for run_arm in candidates:
        for lr in LRS:
          arm_dir = RUNS / f"all_per_image_zscore_10k_lr{lr}" / bb / run_arm
          if not arm_dir.exists():
            continue
          recs = [_read_run(r) for r in _latest_finished_run_per_seed(arm_dir)]
          if len(recs) < min_seeds:
            continue
          val = float(np.mean([r["val"] for r in recs]))
          if best is None or val > best["val"]:
            best = {"run_arm": run_arm, "lr": lr, "val": val, "n": len(recs),
                    "acc": np.array([r["acc"] for r in recs]),
                    "xent": np.array([r["xent"] for r in recs]),
                    "overall": np.array([r["overall"] for r in recs])}
      if best is not None:
        out[(bb, key)] = best
  return out


def strong_gap(curves: dict, bb: str) -> float:
  return float(curves[(bb, "same_real_spatial")]["acc"][:, STRONG].mean()
               - curves[(bb, "plain")]["acc"][:, STRONG].mean())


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
def plot(curves: dict, arms: list[str], classical: np.ndarray | None, backbones: list[str],
         metric: str, out: Path, name: str) -> None:
  set_style()
  ncol = 3 if len(backbones) <= 6 else 5
  nrow = int(np.ceil(len(backbones) / ncol))
  height = 1.55 * nrow + 0.5
  fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, height), sharex=True, sharey=True,
                           squeeze=False)
  fig.subplots_adjust(left=0.075, right=0.985, bottom=0.12 if nrow == 2 else 0.2,
                      top=1 - 0.5 / height, wspace=0.07, hspace=0.12)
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
      ax.plot(CN2, mu, color=color, ls=ls, marker=marker, label=label,
              mfc="white" if key == "same_cn2_best" else color, mew=0.7)
    if metric == "acc" and classical is not None:
      ax.plot(CN2, classical, color=CLASSICAL_COLOR, ls=":", lw=1.2,
              label="Classical pilot decoder (no training)")
    ax.set_xscale("log")
    ax.set_xlim(3.5e-10, 1.0e-7)
    ax.set_ylim((55, 101.5) if metric == "acc" else (0, 1.9))
    ax.text(0.04, 0.05 if metric == "acc" else 0.95, f"({letters[idx]}) {BACKBONES[bb]}",
            transform=ax.transAxes, fontsize=7, fontweight="bold",
            va="bottom" if metric == "acc" else "top")
    if metric == "acc":
      ax.text(0.04, 0.16, rf"strong: +{strong_gap(curves, bb):.1f} pp", transform=ax.transAxes,
              fontsize=6, color="#D55E00")
    if idx % ncol == 0:
      ax.set_ylabel("Test accuracy (%)" if metric == "acc" else "Cross-entropy (bits)")
    if idx // ncol == nrow - 1:
      ax.set_xlabel(r"$C_n^2$ (m$^{-2/3}$)")
    if idx // ncol == 0:
      top = ax.secondary_xaxis("top", functions=(lambda x: x * RYTOV_COEF,
                                                 lambda s: s / RYTOV_COEF))
      top.tick_params(direction="in", which="both", labelsize=6)
      if idx % ncol == ncol // 2:
        top.set_xlabel(r"Rytov variance $\sigma_R^2$", labelpad=2)
  for j in range(len(backbones), nrow * ncol):
    axes[j // ncol, j % ncol].set_visible(False)

  handles, labels = axes[0, 0].get_legend_handles_labels()
  fig.legend(handles, labels, loc="upper center", ncol=len(handles) if len(handles) <= 3 else 2,
             frameon=False, bbox_to_anchor=(0.53, 1.0), columnspacing=1.6, handlelength=2.4,
             borderaxespad=0.1)
  out.mkdir(parents=True, exist_ok=True)
  for ext in ("pdf", "png"):
    fig.savefig(out / f"{name}.{ext}")
  plt.close(fig)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", type=Path, default=ROOT / "optics_letters" / "figures" / "hero")
  ap.add_argument("--backbones", default="hero",
                  help="'hero' (fixed six), 'all', or comma-separated list")
  ap.add_argument("--metric", default="acc", choices=("acc", "xent"))
  ap.add_argument("--with-cn2", action="store_true", help="add the same-C_n^2 control curve")
  ap.add_argument("--classical", action="store_true", help="add the classical pilot decoder")
  ap.add_argument("--name", default="hero")
  args = ap.parse_args()
  if args.name.endswith("hero_data"):
    raise SystemExit("refusing to overwrite hero_data.json (read by run_p0_queue.sh)")

  curves = select_curves()
  ranked = sorted(BACKBONES, key=lambda bb: -strong_gap(curves, bb))
  if args.backbones == "hero":
    backbones = [bb for bb in ranked if bb in HERO_BACKBONES]
  elif args.backbones == "all":
    backbones = ranked
  else:
    backbones = args.backbones.split(",")
  arms = ["plain"] + (["same_cn2_best"] if args.with_cn2 else []) + \
         ["same_real_global", "same_real_spatial"]
  classical = classical_template_accuracy() if (args.classical and args.metric == "acc") else None

  print(f"{'backbone':<11}{'gap':>6}" + "".join(f"{a:>30}" for a in ARMS))
  for bb in ranked:
    row = ""
    for a in ARMS:
      r = curves[(bb, a)]
      tag = f"{r['run_arm'].replace('same_cn2_', 'cn2_')},{r['lr']}" if a == "same_cn2_best" \
        else r["lr"]
      row += f"{r['overall'].mean():6.2f}±{r['overall'].std(ddof=1):4.2f} [{tag}]".rjust(30)
    print(f"{bb:<11}{strong_gap(curves, bb):6.1f}{row}")

  summary = {f"{bb}/{arm}": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                             for k, v in rec.items()} for (bb, arm), rec in curves.items()}
  summary["ranking_by_strong_gap"] = ranked
  if classical is not None:
    summary["classical_template_raw"] = classical.tolist()
  args.out.mkdir(parents=True, exist_ok=True)
  (args.out / f"{args.name}_plot_data.json").write_text(json.dumps(summary, indent=1))
  plot(curves, arms, classical, backbones, args.metric, args.out, args.name)
  print("wrote", args.out / args.name, "backbones:", backbones, "arms:", arms)


if __name__ == "__main__":
  main()
