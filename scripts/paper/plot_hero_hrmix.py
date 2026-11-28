#!/usr/bin/env python3
"""Paper figures on the corrected high-resolution dataset (study50_pilots_hrmix):
per-backbone accuracy (hero) and cross-entropy (appendix) vs. C_n^2.

Generates:
  - optics_letters/figures/hero/hero.pdf (.png) and hero_hrmix.pdf (.png) [2x3 main-text hero]
  - optics_letters/figures/supplement/supp_acc_all.pdf (.png) and supp_acc_all_hrmix.pdf (.png) [2x5 all 10 backbones]
  - optics_letters/figures/supplement/supp_xent_all.pdf (.png) and supp_xent_all_hrmix.pdf (.png) [2x5 cross-entropy]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.paper.plot_hero import (
  ARMS,
  BACKBONES,
  CLASSICAL_COLOR,
  CN2,
  HERO_BACKBONES,
  ROOT,
  RUNS,
  RYTOV_COEF,
  _latest_finished_run_per_seed,
  _read_run,
  set_style,
  strong_gap,
)

DATA_HR = ROOT / "data" / "v2" / "study50_pilots_hrmix"
BEST_LRS_JSON = ROOT / "configs" / "sweeps" / "best_lrs.json"


def _read_lr_from_run(run_dir: Path, fallback: str) -> str:
  cfg_path = run_dir / "config.json"
  if cfg_path.is_file():
    peak = json.loads(cfg_path.read_text())["optim"]["schedule"]["peak"]
    return f"{float(peak):g}"
  return fallback


def select_hrmix_curves(min_seeds: int = 5) -> dict:
  """Load the 10k-step N=5 validation-selected best-LR runs on study50_pilots_hrmix."""
  best_lrs = json.loads(BEST_LRS_JSON.read_text()) if BEST_LRS_JSON.is_file() else {}
  out: dict = {}
  for bb in BACKBONES:
    for key in ("plain", "same_real_global", "same_real_spatial"):
      arm_dir = RUNS / "all_per_image_zscore_10k_hrmix" / bb / key
      if not arm_dir.exists():
        continue
      run_dirs = _latest_finished_run_per_seed(arm_dir)
      recs = [_read_run(r) for r in run_dirs]
      if len(recs) < min_seeds:
        raise RuntimeError(f"Expected >={min_seeds} seeds for {bb}/{key} in {arm_dir}, found {len(recs)}")
      lr = best_lrs.get(f"{bb}/{key}", _read_lr_from_run(run_dirs[0], "1e-3"))
      out[(bb, key)] = {
        "run_arm": key,
        "lr": lr,
        "val": float(np.mean([r["val"] for r in recs])),
        "n": len(recs),
        "acc": np.array([r["acc"] for r in recs]),
        "xent": np.array([r["xent"] for r in recs]),
        "overall": np.array([r["overall"] for r in recs]),
      }
  return out


def classical_template_accuracy_hrmix() -> np.ndarray:
  """Incoherent subset-template matcher on raw intensity (cosine similarity), per C_n^2 on study50_pilots_hrmix."""
  manifest = json.loads((DATA_HR / "manifest.json").read_text())
  # Map cn2 -> test shard path from manifest
  test_shards: dict[int, Path] = {}
  for entry in manifest.get("shards", []):
    if entry.get("split") == "test":
      c = float(entry["cn2"])
      i = int(np.argmin(np.abs(np.log(CN2) - np.log(c))))
      p = Path(entry["path"])
      if not p.is_absolute():
        p = DATA_HR / p
      test_shards[i] = p

  acc = np.zeros(len(CN2))
  for i, c in enumerate(CN2):
    shard_path = test_shards.get(i, DATA_HR / "test" / f"csc-v2_cn2-{c:.6e}_test.h5")
    with h5py.File(shard_path, "r") as f:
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


def plot_hrmix(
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
  n_leg_items = len(arms) + (1 if (metric == "acc" and classical is not None) else 0)
  extra_top = 0.22 if n_leg_items > 3 else 0.0
  height = 1.55 * nrow + 0.5 + extra_top
  fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, height), sharex=True, sharey=True, squeeze=False)
  fig.subplots_adjust(
    left=0.075,
    right=0.985,
    bottom=0.12 if nrow == 2 else 0.2,
    top=1 - (0.5 + extra_top) / height,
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
        CN2,
        classical,
        color=CLASSICAL_COLOR,
        ls=":",
        lw=1.2,
        label="Classical pilot decoder (no training)",
      )
    if metric == "xent":
      ax.axhline(np.log2(15), color="0.45", ls="--", lw=0.8, zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(3.5e-10, 1.0e-7)
    ax.set_ylim((22, 102.0) if metric == "acc" else (0, 4.15))
    ax.text(
      0.04,
      0.05 if metric == "acc" else 0.88,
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
      top = ax.secondary_xaxis("top", functions=(lambda x: x * RYTOV_COEF, lambda s: s / RYTOV_COEF))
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
  ap = argparse.ArgumentParser()
  ap.add_argument(
    "--artifact-dir",
    type=Path,
    default=Path("/home/lzepedanunez_google_com/.gemini/antigravity/brain/3be0917e-7d5c-4250-b689-02b6688504c5"),
  )
  args = ap.parse_args()

  hero_dir = ROOT / "optics_letters" / "figures" / "hero"
  supp_dir = ROOT / "optics_letters" / "figures" / "supplement"
  hero_dir.mkdir(parents=True, exist_ok=True)
  supp_dir.mkdir(parents=True, exist_ok=True)

  curves = select_hrmix_curves()
  ranked = sorted(BACKBONES, key=lambda bb: -strong_gap(curves, bb))
  hero_bbs = [bb for bb in ranked if bb in HERO_BACKBONES]
  arms = ["plain", "same_real_global", "same_real_spatial"]
  classical = classical_template_accuracy_hrmix()

  print(f"{'backbone':<11}{'strong_gap':>11}" + "".join(f"{a:>26}" for a in arms))
  for bb in ranked:
    row = ""
    for a in arms:
      r = curves[(bb, a)]
      row += f"{r['overall'].mean():6.2f}±{r['overall'].std(ddof=1):4.2f} [{r['lr']}]".rjust(26)
    print(f"{bb:<11}{strong_gap(curves, bb):11.2f}{row}")

  # 1. Main-text 2x3 hero (both hero_hrmix.{pdf,png} and hero.{pdf,png})
  plot_hrmix(curves, arms, None, hero_bbs, "acc", hero_dir, "hero_hrmix")
  plot_hrmix(curves, arms, None, hero_bbs, "acc", hero_dir, "hero")

  # 2. Supplement 2x5 all-10-backbones accuracy (with classical template decoder) and cross-entropy
  plot_hrmix(curves, arms, classical, ranked, "acc", supp_dir, "supp_acc_all_hrmix")
  plot_hrmix(curves, arms, classical, ranked, "acc", supp_dir, "supp_acc_all")
  plot_hrmix(curves, arms, None, ranked, "xent", supp_dir, "supp_xent_all_hrmix")
  plot_hrmix(curves, arms, None, ranked, "xent", supp_dir, "supp_xent_all")

  summary = {
    f"{bb}/{arm}": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in rec.items()}
    for (bb, arm), rec in curves.items()
  }
  summary["ranking_by_strong_gap"] = ranked
  summary["classical_template_raw_hrmix"] = classical.tolist()
  (hero_dir / "hero_hrmix_plot_data.json").write_text(json.dumps(summary, indent=2))

  if args.artifact_dir.exists():
    for ext in ("pdf", "png"):
      shutil.copy2(hero_dir / f"hero_hrmix.{ext}", args.artifact_dir / f"hero_optics_letters_2x3_hrmix.{ext}")
      shutil.copy2(supp_dir / f"supp_acc_all_hrmix.{ext}", args.artifact_dir / f"supp_acc_all_2x5_hrmix.{ext}")

  print("Wrote hero_hrmix.{pdf,png}, hero.{pdf,png}, and supplement grids.")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

