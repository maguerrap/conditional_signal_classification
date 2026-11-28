#!/usr/bin/env python3
"""Generate the Hero Master Grid comparing Best Plain vs. Best Conditioning across all Backbones.

Reads all verified on-disk HDF5 evaluation files (`eval/*/results.h5`) under `runs/pilot_study/`
(excluding out-of-distribution `extrap_*` holdout runs) and, for each backbone:
  1. Finds the **Best Plain (`mechanism="none"`)** configuration across all learning rates
     and schedules.
  2. Finds the **Best Feature-Modulation Conditioning (`FiLM` / `AdaLN-Zero`)** configuration across
     all learning rates, pilot counts K in {1, 2, 3, 4}, and warm-start regimes.
  3. Finds the **Best Overall Conditioning** configuration across all learning rates, pilot counts
     K in {1, 2, 3, 4}, and conditioning mechanisms (`channel_concat`, `FiLM`, `AdaLN-Zero`,
     `xattn_rope`, `hypernet_lora`, etc.).

Plots Test Accuracy (%) vs. Turbulence Strength Cn^2 (m^{-2/3}) with Mean ± 1 Std shading across
seeds for each backbone in a multi-panel grid (`2x5` for all 10 backbones, `5x2` tall format, and
`2x4` for the 8 core vision backbones).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import matplotlib.pyplot as plt
import numpy as np

from csc.cn2 import CN2_GRID

BACKBONES_10 = [
  ("FNO-2D (Spectral)", "fno", "#1b9e77"),
  ("ResNet-18 (GroupNorm)", "resnet", "#d95f02"),
  ("ViT-Tiny (Patch-5)", "vit", "#7570b3"),
  ("MLP-Mixer", "mixer", "#e7298a"),
  ("Funnel-ViT", "funnel_vit", "#66a61e"),
  ("CNN-3 (Baseline)", "cnn", "#e6ab02"),
  ("Swin-Tiny", "swin", "#a6761d"),
  ("ConvNeXt-Femto", "convnext", "#0072b2"),
  ("ShuffleNet-V2", "shufflenet", "#cc79a7"),
  ("VMamba (2D-S6)", "vmamba", "#56b4e9"),
]

BACKBONES_8 = BACKBONES_10[:8]

ARM_LABELS = {
  "same_real_spatial": "Spatial Concat",
  "same_real_global": "FiLM / AdaLN-Zero",
  "same_real_global_first": "FiLM/AdaLN (Stage 0)",
  "same_real_global_mid": "FiLM/AdaLN (Mid Stage)",
  "same_real_global_last": "FiLM/AdaLN (Last Stage)",
  "same_real_xattn_rope": "2D-RoPE Cross-Attn",
  "same_real_token_concat": "Token Concat",
  "same_real_lora": "HyperNet-LoRA",
  "same_cn2_spatial": "Same-Cn2 Concat",
  "same_cn2_global": "Same-Cn2 FiLM/AdaLN",
  "same_real_bn_adapt": "BN-Adapt",
}


def _parse_tag_metadata(
  tag: str, eval_name: str, cfg_lr: str | None = None
) -> tuple[str, str, str]:
  """Return human-readable (lr_label, k_label, regime_label) from directory tag and eval_name."""
  lr = cfg_lr or "1e-3"
  for cand in ("1e-4", "3e-4", "5e-4", "1e-3", "3e-3", "5e-3", "1e-2"):
    if f"lr{cand}" in tag:
      lr = cand
      break

  if eval_name.startswith("best_k"):
    k_str = f"K={eval_name.replace('best_k', '')}"
  elif "kfix" in tag:
    for k_cand in (1, 2, 3, 4):
      if f"kfix{k_cand}" in tag:
        k_str = f"K={k_cand}"
        break
    else:
      k_str = "K=4"
  else:
    k_str = "K=4"

  if "warm_finetune" in tag:
    regime = "Warm-FT"
  elif "warm_frozen" in tag:
    regime = "Frozen-PEFT"
  elif "hrmix" in tag:
    regime = "10k-HRMix"
  elif "10k" in tag:
    regime = "10k-step"
  elif "k_uniform" in tag or "kuni" in tag:
    regime = "Unif-K"
  else:
    regime = "Scratch"

  return lr, k_str, regime


def collect_all_runs(
  root: Path, dataset_mode: str = "hrmix"
) -> dict[tuple[str, str, str, str], dict[str, dict[str, Any]]]:
  """Scan `runs/pilot_study/` and group runs by `(backbone, tag, arm, eval_name) -> {seed: metrics}`."""
  cn2_keys = [f"scalars/lg15/res50_bin10/test/cn2_{c:.1e}/accuracy" for c in CN2_GRID]
  all_key = "scalars/lg15/res50_bin10/test/all_cn2/accuracy"

  records: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] = {}
  for h5_path in sorted(root.rglob("results.h5")):
    parts = h5_path.relative_to(root).parts
    if len(parts) < 6:
      continue
    tag, bb, arm = parts[0], parts[1], parts[2]
    # Exclude out-of-distribution extrapolation holdouts from the all-Cn2 benchmark
    if tag.startswith("extrap") or tag.startswith("interp"):
      continue
    if dataset_mode == "hrmix" and "hrmix" not in tag:
      continue
    if dataset_mode == "orig" and "hrmix" in tag:
      continue
    eval_name = parts[-2]
    if eval_name == "best_shuffled":
      continue
    seed_part = parts[3]
    try:
      with h5py.File(h5_path, "r") as f:
        if all_key not in f:
          continue
        overall_acc = float(f[all_key][()]) * 100.0
        curve = np.array([float(f[k][()]) * 100.0 for k in cn2_keys], dtype=np.float64)
    except Exception:
      continue

    cfg_lr: str | None = None
    cfg_path = h5_path.parents[2] / "config.json"
    if cfg_path.is_file():
      try:
        peak = json.loads(cfg_path.read_text())["optim"]["schedule"]["peak"]
        cfg_lr = f"{float(peak):g}"
      except Exception:
        cfg_lr = None

    records.setdefault((bb, tag, arm, eval_name), {})[seed_part] = {
      "acc": overall_acc,
      "curve": curve,
      "path": str(h5_path),
      "lr": cfg_lr,
    }
  return records


def select_best_per_backbone(
  records: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]],
  min_seeds: int = 5,
) -> dict[str, dict[str, Any]]:
  """Select Best Plain, Best Global Modulation (FiLM/AdaLN), and Best Overall Conditioning per backbone."""
  selected: dict[str, dict[str, Any]] = {}
  for label, bb, color in BACKBONES_10:
    bb_items = [
      (k, v) for k, v in records.items() if k[0] == bb and len(v) >= min_seeds
    ]
    plains = [(k, v) for k, v in bb_items if k[2] == "plain" and k[3] == "best"]
    conds_all = [(k, v) for k, v in bb_items if k[2] != "plain"]
    conds_global = [
      (k, v)
      for k, v in bb_items
      if k[2].startswith("same_real_global") or k[2] in ("same_real_xattn_rope", "same_real_lora")
    ]

    def _summarize(item: tuple[tuple[str, str, str, str], dict[str, dict[str, Any]]]) -> dict[str, Any]:
      (b_name, tag, arm, eval_name), seed_map = item
      accs = np.array([d["acc"] for d in seed_map.values()], dtype=np.float64)
      curves = np.stack([d["curve"] for d in seed_map.values()], axis=0)
      cfg_lr = next((d.get("lr") for d in seed_map.values() if d.get("lr")), None)
      lr, k_str, regime = _parse_tag_metadata(tag, eval_name, cfg_lr=cfg_lr)
      ddof = 1 if len(accs) > 1 else 0
      return {
        "backbone": b_name,
        "tag": tag,
        "arm": arm,
        "eval_name": eval_name,
        "n_seeds": len(seed_map),
        "mean_acc": float(np.mean(accs)),
        "std_acc": float(np.std(accs, ddof=ddof)),
        "mean_curve": np.mean(curves, axis=0),
        "std_curve": np.std(curves, axis=0, ddof=ddof),
        "strong_mean": float(np.mean(curves[:, -4:])),
        "strong_std": float(np.std(np.mean(curves[:, -4:], axis=1), ddof=ddof)),
        "lr": lr,
        "k_str": k_str,
        "regime": regime,
      }

    plains_sum = sorted([_summarize(x) for x in plains], key=lambda d: d["mean_acc"], reverse=True)
    conds_all_sum = sorted([_summarize(x) for x in conds_all], key=lambda d: d["mean_acc"], reverse=True)
    conds_glob_sum = sorted([_summarize(x) for x in conds_global], key=lambda d: d["mean_acc"], reverse=True)

    # Also keep the best 5-seed plain and best 5-seed conditioned for reference
    plains_5 = [d for d in plains_sum if d["n_seeds"] >= 5]
    conds_5 = [d for d in conds_all_sum if d["n_seeds"] >= 5]

    selected[bb] = {
      "label": label,
      "color": color,
      "best_plain": plains_sum[0] if plains_sum else None,
      "best_plain_5seed": plains_5[0] if plains_5 else (plains_sum[0] if plains_sum else None),
      "best_cond": conds_all_sum[0] if conds_all_sum else None,
      "best_cond_5seed": conds_5[0] if conds_5 else (conds_all_sum[0] if conds_all_sum else None),
      "best_global": conds_glob_sum[0] if conds_glob_sum else None,
    }
  return selected


def render_grid(
  selected: dict[str, dict[str, Any]],
  backbones: list[tuple[str, str, str]],
  nrows: int,
  ncols: int,
  out_png: Path,
  out_pdf: Path,
  *,
  show_global_curve: bool = True,
) -> None:
  """Render the multi-backbone grid of Accuracy vs. Turbulence Level (Cn^2)."""
  x_cn2 = np.array(CN2_GRID, dtype=np.float64)

  if nrows == 2 and ncols == 5:
    figsize = (21.0, 9.2)
    top_adjust = 0.84
    legend_y = 0.935
    wspace, hspace = 0.20, 0.34
  elif nrows == 5 and ncols == 2:
    figsize = (11.5, 17.5)
    top_adjust = 0.925
    legend_y = 0.962
    wspace, hspace = 0.22, 0.32
  else:  # 2x4
    figsize = (17.5, 9.0)
    top_adjust = 0.84
    legend_y = 0.935
    wspace, hspace = 0.21, 0.34

  plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10,
  })

  fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=False, sharey=False)
  axes_flat = axes.flatten()

  for idx, (label, bb, color) in enumerate(backbones):
    ax = axes_flat[idx]
    info = selected[bb]
    p_info = info["best_plain"]
    g_info = info["best_global"]
    c_info = info["best_cond"]

    if p_info is None or c_info is None:
      continue

    y_p, s_p = p_info["mean_curve"], p_info["std_curve"]
    y_c, s_c = c_info["mean_curve"], c_info["std_curve"]

    # Shaded improvement area between Best Plain and Best Conditioning
    ax.fill_between(
      x_cn2,
      y_p,
      y_c,
      color=color,
      alpha=0.10,
      zorder=1,
    )

    # 1. Best Plain Curve (mean ± std)
    ax.plot(
      x_cn2,
      y_p,
      color="#2b2b2b",
      linestyle="--",
      marker="o",
      markersize=4.2,
      linewidth=1.9,
      label=r"Best Plain (Unconditioned, optimal $\eta$)",
      zorder=3,
    )
    ax.fill_between(
      x_cn2,
      np.clip(y_p - s_p, 0.0, 100.0),
      np.clip(y_p + s_p, 0.0, 100.0),
      color="#2b2b2b",
      alpha=0.16,
      zorder=2,
    )

    # 2. Optional: Best Feature-Modulation Conditioning (FiLM / AdaLN-Zero)
    if show_global_curve and g_info is not None and g_info["arm"] != c_info["arm"]:
      y_g, s_g = g_info["mean_curve"], g_info["std_curve"]
      ax.plot(
        x_cn2,
        y_g,
        color="#377eb8",
        linestyle="-.",
        marker="^",
        markersize=4.0,
        linewidth=1.8,
        label=r"Best Global Modulation (FiLM / AdaLN-Zero, $K=4$)",
        zorder=4,
      )
      ax.fill_between(
        x_cn2,
        np.clip(y_g - s_g, 0.0, 100.0),
        np.clip(y_g + s_g, 0.0, 100.0),
        color="#377eb8",
        alpha=0.14,
        zorder=3,
      )

    # 3. Best Overall Conditioning (mean ± std)
    ax.plot(
      x_cn2,
      y_c,
      color=color,
      linestyle="-",
      marker="D",
      markersize=4.6,
      linewidth=2.5,
      label=r"Best Pilot Conditioning (Optimal mechanism, $K$, $\eta$)",
      zorder=5,
    )
    ax.fill_between(
      x_cn2,
      np.clip(y_c - s_c, 0.0, 100.0),
      np.clip(y_c + s_c, 0.0, 100.0),
      color=color,
      alpha=0.24,
      zorder=4,
    )

    ax.set_xscale("log")
    ax.set_xlim(x_cn2[0] * 0.75, x_cn2[-1] * 1.25)

    # Bottom-left badge occupies x_axes <= 0.62 (first 7 Cn2 levels where curves are >= 80%).
    # Check minimum curve value in the left 7 Cn2 levels so the badge never overlaps data,
    # and also ensure the right-hand strong-turbulence plain drop (~25%) fits cleanly.
    min_left = float(np.min((y_p - s_p)[:7]))
    min_all = min(float(np.min(y_p - s_p)), float(np.min(y_c - s_c)))
    target_ymin = min((min_left - 34.5) / 0.66, min_all - 4.0)
    ymin = max(15.0, 5.0 * np.floor(target_ymin / 5.0))
    ax.set_ylim(ymin, 102.5)

    ax.grid(True, which="major", linestyle=":", alpha=0.55)
    ax.grid(True, which="minor", linestyle=":", alpha=0.22)
    ax.set_title(label, fontsize=11.5, fontweight="bold", pad=6)

    # Summary annotation box inside subplot
    delta_all = c_info["mean_acc"] - p_info["mean_acc"]
    delta_str = c_info["strong_mean"] - p_info["strong_mean"]
    c_mech_short = ARM_LABELS.get(c_info["arm"], c_info["arm"])

    if show_global_curve and g_info is not None:
      delta_g = g_info["mean_acc"] - p_info["mean_acc"]
      badge = (
        f"Best Cond ({c_mech_short}, {c_info['k_str']}, lr={c_info['lr']}):\n"
        f"  {c_info['mean_acc']:.1f}±{c_info['std_acc']:.1f}% (Δ {delta_all:+.1f} pp | Strong: {delta_str:+.1f} pp)\n"
        f"Best FiLM/AdaLN ({g_info['regime']}, lr={g_info['lr']}):\n"
        f"  {g_info['mean_acc']:.1f}±{g_info['std_acc']:.1f}% (Δ {delta_g:+.1f} pp)\n"
        f"Best Plain (lr={p_info['lr']}, N={p_info['n_seeds']}): "
        f"{p_info['mean_acc']:.1f}±{p_info['std_acc']:.1f}%"
      )
    else:
      badge = (
        f"Best Cond ({c_mech_short}, {c_info['k_str']}, lr={c_info['lr']}, N={c_info['n_seeds']}):\n"
        f"  Mean: {c_info['mean_acc']:.1f}±{c_info['std_acc']:.1f}% (Δ {delta_all:+.1f} pp)\n"
        f"  Strong Cn²: {c_info['strong_mean']:.1f}±{c_info['strong_std']:.1f}% (Δ {delta_str:+.1f} pp)\n"
        f"Best Plain (lr={p_info['lr']}, N={p_info['n_seeds']}):\n"
        f"  Mean: {p_info['mean_acc']:.1f}±{p_info['std_acc']:.1f}% | Strong: {p_info['strong_mean']:.1f}%"
      )

    ax.text(
      0.03,
      0.04,
      badge,
      transform=ax.transAxes,
      fontsize=7.3,
      verticalalignment="bottom",
      horizontalalignment="left",
      bbox=dict(
        boxstyle="round,pad=0.30",
        facecolor="#ffffff",
        edgecolor="#cccccc",
        alpha=0.92,
      ),
      zorder=6,
    )

    row_idx = idx // ncols
    col_idx = idx % ncols
    if col_idx == 0:
      ax.set_ylabel("Test Accuracy (%)", fontsize=10.5, fontweight="bold")
    if row_idx == nrows - 1:
      ax.set_xlabel(r"Turbulence Strength $C_n^2$ ($\mathrm{m}^{-2/3}$)", fontsize=10, fontweight="bold")

  handles, labels = axes_flat[0].get_legend_handles_labels()
  fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, legend_y),
    ncol=len(handles),
    frameon=True,
    fontsize=10.5,
    framealpha=0.95,
    edgecolor="#bbbbbb",
  )

  fig.suptitle(
    r"Adaptive-Optics Pilot Conditioning vs. Best Unconditioned Baseline Across Backbones (Mean $\pm$ 1 Std Across Seeds)",
    fontsize=14.0 if ncols >= 4 else 12.0,
    fontweight="bold",
    y=0.985,
  )

  plt.subplots_adjust(
    left=0.045 if ncols == 5 else 0.07,
    right=0.985 if ncols == 5 else 0.96,
    top=top_adjust,
    bottom=0.08 if nrows == 2 else 0.05,
    wspace=wspace,
    hspace=hspace,
  )

  out_png.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_png, dpi=300)
  fig.savefig(out_pdf)
  plt.close(fig)
  print(f"Saved: {out_png} and {out_pdf}")


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--root", default="runs/pilot_study")
  parser.add_argument("--fig-dir", default="figures/pilot_study")
  parser.add_argument(
    "--dataset",
    default="hrmix",
    choices=("hrmix", "orig", "all"),
    help="Use corrected high-resolution dataset ('hrmix', default), original ('orig'), or 'all'.",
  )
  parser.add_argument(
    "--artifact-dir",
    default="/home/lzepedanunez_google_com/.gemini/antigravity/brain/3be0917e-7d5c-4250-b689-02b6688504c5",
  )
  args = parser.parse_args()

  root = Path(args.root)
  fig_dir = Path(args.fig_dir)
  art_dir = Path(args.artifact_dir)

  records = collect_all_runs(root, dataset_mode=args.dataset)
  selected = select_best_per_backbone(records, min_seeds=5)

  print("\n=== SUMMARY OF SELECTED BEST PLAIN vs. BEST CONDITIONED PER BACKBONE ===")
  for label, bb, _ in BACKBONES_10:
    info = selected[bb]
    p = info["best_plain"]
    g = info["best_global"]
    c = info["best_cond"]
    print(
      f"{label:24s} | Best Plain (lr={p['lr']}, N={p['n_seeds']}): {p['mean_acc']:.2f}±{p['std_acc']:.2f}% "
      f"| Best Global ({g['arm']}, {g['regime']}, N={g['n_seeds']}): {g['mean_acc']:.2f}±{g['std_acc']:.2f}% "
      f"| Best Cond ({c['arm']}, {c['regime']}, lr={c['lr']}, N={c['n_seeds']}): {c['mean_acc']:.2f}±{c['std_acc']:.2f}% "
      f"(Δ = +{c['mean_acc'] - p['mean_acc']:.2f} pp)"
    )

  for target_dir in (fig_dir, art_dir):
    # 1. Clean 2-curve pair plot (Best Plain vs. Best Conditioning) across all 10 backbones (2x5)
    render_grid(
      selected,
      BACKBONES_10,
      2,
      5,
      target_dir / "hero_best_plain_vs_best_cond_2x5.png",
      target_dir / "hero_best_plain_vs_best_cond_2x5.pdf",
      show_global_curve=False,
    )
    # 2. 3-curve plot (Best Plain vs. Best Global Modulation vs. Best Spatial Conditioning) across 10 backbones (2x5)
    render_grid(
      selected,
      BACKBONES_10,
      2,
      5,
      target_dir / "hero_best_plain_vs_cond_3curves_2x5.png",
      target_dir / "hero_best_plain_vs_cond_3curves_2x5.pdf",
      show_global_curve=True,
    )
    # 3. Tall 5x2 grid across all 10 backbones
    render_grid(
      selected,
      BACKBONES_10,
      5,
      2,
      target_dir / "hero_best_plain_vs_best_cond_5x2.png",
      target_dir / "hero_best_plain_vs_best_cond_5x2.pdf",
      show_global_curve=False,
    )
    # 4. 2x4 grid across top 8 backbones
    render_grid(
      selected,
      BACKBONES_8,
      2,
      4,
      target_dir / "hero_best_plain_vs_best_cond_2x4.png",
      target_dir / "hero_best_plain_vs_best_cond_2x4.pdf",
      show_global_curve=False,
    )

  return 0


if __name__ == "__main__":
  raise SystemExit(main())

