#!/usr/bin/env python3
"""Generate the 5 Laguerre-Gaussian beam intensity grid figures for the arXiv manuscript.

Produces:
  - optics_letters/arxiv/figures/all_lg_beams_initial.png
  - optics_letters/arxiv/figures/all_lg_beams_turbulent_cn2_4.4e-10.png (500^2, dx=0.10mm, PML=40)
  - optics_letters/arxiv/figures/all_lg_beams_turbulent_cn2_4.4e-09.png (500^2, dx=0.10mm, PML=40)
  - optics_letters/arxiv/figures/all_lg_beams_turbulent_cn2_4.4e-08.png (1000^2, dx=0.05mm, PML=80)
  - optics_letters/arxiv/figures/all_lg_beams_turbulent_cn2_8.0e-08.png (1000^2, dx=0.05mm, PML=80)

All 15 nontrivial superpositions of the 4 basis modes ((0,1), (1,4), (0,-6), (1,9)) are
propagated cleanly (no transmitter jitter) through one shared 3D modified von Karman
turbulence realization per C_n^2 level using the exact anti-aliased `study50_pilots_hrmix`
grid parameters. Because the linear paraxial wave equation (n_2 = 0) obeys superposition,
the 4 basis modes are propagated through the medium once and combined linearly at z = Z;
a linearity check against direct propagation of class [1111] is run automatically.

Usage:
  JAX_PLATFORMS=cpu python scripts/paper/plot_lg_beams.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Default to CPU so running this script never collides with GPU training sweeps.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
if os.environ.get("JAX_PLATFORMS", "").lower() == "cpu":
  os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from csc.alphabet import DEFAULT_MODES, class_bit_table, class_labels  # noqa: E402
from csc.generate.config import GenerateConfig  # noqa: E402
from csc.generate.lg import mode_basis, superpose  # noqa: E402
from csc.generate.medium import build_volume  # noqa: E402
from csc.generate.simulate import Propagator  # noqa: E402

OUT_DIR = ROOT / "optics_letters" / "arxiv" / "figures"

# Exact hrmix grid specifications per turbulence level:
#   C_n^2 <  2.5e-8 -> 500x500, dx = 0.10 mm, pml_width = 40 (4 mm per side)
#   C_n^2 >= 2.5e-8 -> 1000x1000, dx = 0.05 mm, pml_width = 80 (4 mm per side)
LEVEL_SPECS: tuple[dict, ...] = (
  {
    "cn2": 4.4e-10,
    "tag": "4.4e-10",
    "cn2_tex": r"4.4\times 10^{-10}",
    "resolution": 500,
    "dx": 1.0e-4,
    "pml_width": 40,
    "seed": 48750,
  },
  {
    "cn2": 4.4e-9,
    "tag": "4.4e-09",
    "cn2_tex": r"4.4\times 10^{-9}",
    "resolution": 500,
    "dx": 1.0e-4,
    "pml_width": 40,
    "seed": 51750,
  },
  {
    "cn2": 4.4e-8,
    "tag": "4.4e-08",
    "cn2_tex": r"4.4\times 10^{-8}",
    "resolution": 1000,
    "dx": 5.0e-5,
    "pml_width": 80,
    "seed": 54750,
  },
  {
    "cn2": 8.0e-8,
    "tag": "8.0e-08",
    "cn2_tex": r"8.0\times 10^{-8}",
    "resolution": 1000,
    "dx": 5.0e-5,
    "pml_width": 80,
    "seed": 57750,
  },
)


def _mode_subtitle(bits: np.ndarray) -> str:
  active = [DEFAULT_MODES[i] for i, b in enumerate(bits) if b]
  if len(active) == len(DEFAULT_MODES):
    return "All 4 modes"
  return " + ".join(f"({p},{l})" for p, l in active)


def _render_grid(
  intensities: np.ndarray,
  suptitle: str,
  out_path: Path,
  *,
  gamma: float = 1.0,
) -> None:
  """Plot a 3x5 grid of the 15 LG superposition intensity frames."""
  bits_table = class_bit_table(len(DEFAULT_MODES))
  labels = class_labels(len(DEFAULT_MODES))

  fig, axes = plt.subplots(3, 5, figsize=(16.5, 10.4), dpi=150)
  fig.patch.set_facecolor("white")

  for idx, ax in enumerate(axes.flat):
    # Transpose so x is horizontal and y is vertical (standard Cartesian orientation).
    img = np.maximum(intensities[idx].T, 0.0)
    vmax = float(img.max()) or 1.0
    if gamma != 1.0:
      norm = PowerNorm(gamma=gamma, vmin=0.0, vmax=vmax)
      ax.imshow(img, cmap="inferno", origin="lower", norm=norm, interpolation="bilinear")
    else:
      ax.imshow(img, cmap="inferno", origin="lower", vmin=0.0, vmax=vmax, interpolation="bilinear")
    ax.set_title(
      f"LG [{labels[idx]}]\n{_mode_subtitle(bits_table[idx])}",
      fontsize=11,
      pad=5,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
      spine.set_visible(False)

  fig.suptitle(suptitle, fontsize=15, fontweight="bold", y=0.975)
  fig.subplots_adjust(left=0.015, right=0.985, bottom=0.02, top=0.845, wspace=0.10, hspace=0.22)

  out_path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_path, dpi=150, facecolor="white")
  plt.close(fig)
  print(f"wrote {out_path.relative_to(ROOT)}", flush=True)


def _propagate_all_15(
  cfg: GenerateConfig, cn2: float, seed: int, verify_linearity: bool
) -> np.ndarray:
  """Propagate the 4 basis modes through one medium and form all 15 superpositions at z = Z."""
  t0 = time.time()
  prop = Propagator(cfg)
  bits_table = class_bit_table(len(DEFAULT_MODES)).astype(np.complex64)

  # Propagate all 4 basis modes through the exact same 3D volume.
  import jax.numpy as jnp

  vol = build_volume(prop.sim_config, float(cn2), cfg.turbulence, int(seed))
  propagated_basis = np.asarray(prop._propagate(prop.basis, vol))

  if verify_linearity:
    # Verify linear superposition against direct propagation of class 14 ([1111]).
    c_all = bits_table[-1]
    direct = np.asarray(prop._propagate_one(superpose(prop.basis, jnp.asarray(c_all)), vol))
    linear = np.tensordot(c_all, propagated_basis, axes=(0, 0))
    rel_err = float(np.linalg.norm(direct - linear) / (np.linalg.norm(direct) + 1e-30))
    print(
      f"  linearity check (res={cfg.resolution}, cn2={cn2:.1e}): rel_L2_err = {rel_err:.3e}",
      flush=True,
    )
    if rel_err > 1e-4:
      raise RuntimeError(f"Linearity check failed: rel_L2_err={rel_err:.3e}")

  # Build all 15 superpositions at z = Z: (15, H, W).
  fields_15 = np.tensordot(bits_table, propagated_basis, axes=(1, 0))
  intensities = (np.abs(fields_15) ** 2).astype(np.float32)
  print(
    f"  propagated res={cfg.resolution} cn2={cn2:.1e} seed={seed} in {time.time() - t0:.1f}s",
    flush=True,
  )
  return intensities


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
  ap.add_argument("--gamma", type=float, default=0.5, help="PowerNorm gamma for turbulent panels")
  args = ap.parse_args()

  bits_table = class_bit_table(len(DEFAULT_MODES)).astype(np.complex64)

  # 1. Initial beam intensities at z = 0 (clean analytical basis, 500x500 grid).
  cfg_init = GenerateConfig(resolution=500, dx=1.0e-4, pml_width=40, n_pilots=0, sensor_pool=1)
  basis_0 = np.asarray(
    mode_basis(cfg_init.simulation_config(), cfg_init.beam, cfg_init.modes, z=0.0)
  )
  init_fields = np.tensordot(bits_table, basis_0, axes=(1, 0))
  init_intensities = (np.abs(init_fields) ** 2).astype(np.float32)
  _render_grid(
    init_intensities,
    (
      "Initial Intensity Profiles of 15 Nontrivial LG Mode Superpositions ($z = 0\\,\\mathrm{m}$)\n"
      "Modes: $(0,1),\\,(1,4),\\,(0,-6),\\,(1,9)$  |  "
      "$w_0 = 3.0\\,\\mathrm{mm},\\ I_0 = 2.0\\,\\mathrm{mW}$"
    ),
    args.out_dir / "all_lg_beams_initial.png",
    gamma=1.0,
  )

  # 2. Propagated turbulent intensities at Z = 2.50 m on exact hrmix grids.
  verified_res: set[int] = set()
  for spec in LEVEL_SPECS:
    res = int(spec["resolution"])
    dx = float(spec["dx"])
    pml = int(spec["pml_width"])
    cn2 = float(spec["cn2"])
    seed = int(spec["seed"])

    cfg = GenerateConfig(
      resolution=res,
      dx=dx,
      dz=2.5e-2,
      nz=100,
      pml_width=pml,
      n_pilots=0,
      sensor_pool=1,
    )
    verify = res not in verified_res
    intensities = _propagate_all_15(cfg, cn2, seed, verify_linearity=verify)
    verified_res.add(res)

    dx_mm = dx * 1.0e3
    suptitle = (
      "Turbulent Intensity Profiles of 15 Nontrivial LG Mode Superpositions "
      "($Z = 2.50\\,\\mathrm{m}$, $\\sqrt{I}$ scale)\n"
      f"$C_n^2 = {spec['cn2_tex']}\\,\\mathrm{{m}}^{{-2/3}},\\ "
      f"L_0 = 2.0\\,\\mathrm{{cm}},\\ l_0 = 1.0\\,\\mathrm{{mm}}$  |  "
      f"Grid ${res}\\times{res}$ ($\\Delta x = {dx_mm:.2f}\\,\\mathrm{{mm}}$)"
    )
    _render_grid(
      intensities,
      suptitle,
      args.out_dir / f"all_lg_beams_turbulent_cn2_{spec['tag']}.png",
      gamma=args.gamma,
    )

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
