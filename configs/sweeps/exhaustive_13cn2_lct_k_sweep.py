"""Exhaustive LCT Pilot Scaling Sweep (K in {1, 2, 3, 4}) across 8 Backbones and 5 Seeds.

Systematic evaluation of the Lightweight Conditioning Transformer (LCT, ~34k params)
across pilot beam budgets K in {1, 2, 3, 4}, 3 learning rates (3e-4, 1e-3, 3e-3),
and 5 random seeds (0, 1, 2, 3, 4) on all 13 physical turbulence levels.

Total configurations: 8 backbones x 4 pilot budgets x 3 LRs x 5 seeds = 480 jobs.
"""

from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path

# Add configs/sweeps and configs to path for _pairs and _base helpers
_SWEEPS_DIR = Path(__file__).resolve().parent
_CONFIGS_DIR = _SWEEPS_DIR.parent
for p in (str(_SWEEPS_DIR), str(_CONFIGS_DIR)):
  if p not in sys.path:
    sys.path.insert(0, p)

from _base import CONFIG_ROOT
from _pairs import (
    ORDER,
    _candidates,
    _first_valid,
    _training,
)

from csc.configs.base import CosineSchedule, OptimConfig
from csc.configs.data import DataConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.loader import load_module
from csc.configs.model import ConditioningConfig, ModelConfig

PILOT_BUDGETS = (1, 2, 3, 4)


def _lr_str(lr: float) -> str:
  """Convert learning rate float to standardized compact string format."""
  if abs(lr - 3e-4) < 1e-6:
    return "3e-4"
  if abs(lr - 1e-3) < 1e-6:
    return "1e-3"
  if abs(lr - 3e-3) < 1e-6:
    return "3e-3"
  return f"{lr:.1e}".replace(".0e", "e")


def _make_cond(
    mechanism: str,
    *,
    scope: str = "same_realization",
    encoder: str = "lct",
    embed_dim: int = 128,
    stages: tuple[int, ...] | None = None,
    k_max: int = 1,
    k_train: str = "fixed",
    init_scale: float = 0.0,
    include_target_in_pilots: bool = True,
    pilot_char_type: str = "index",
    num_modes: int = 15,
) -> ConditioningConfig:
  """Factory helper for building ConditioningConfig instances with LCT encoder."""
  if mechanism == "none":
    return ConditioningConfig(mechanism="none")

  return ConditioningConfig(
      mechanism=mechanism,
      encoder=encoder,
      scope=scope,
      embed_dim=embed_dim,
      k_max=k_max,
      k_train=k_train,
      stages=stages,
      init_scale=init_scale,
      include_target_in_pilots=include_target_in_pilots,
      pilot_char_type=pilot_char_type,
      num_modes=num_modes,
  )


def build_exhaustive_13cn2_lct_k_sweep(
    *,
    data_name: str = "study500",
    resolution: int = 50,
    learning_rates: tuple[float, ...] = (3e-4, 1e-3, 3e-3),
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    pilot_budgets: tuple[int, ...] = PILOT_BUDGETS,
    steps: int = 10000,
    backbones: tuple[str, ...] = ORDER,
    pack_root: str | None = "data/packs/pairs",
) -> list[ExperimentConfig]:
  """Build the exhaustive LCT pilot scaling sweep."""
  module = load_module(CONFIG_ROOT / "data" / f"{data_name}.py")
  base_data: DataConfig = module.get_config()
  native = base_data.array_resolution
  if native is None:
    raise ValueError(f"{data_name} does not pin array_resolution")

  target = resolution
  if native % target:
    raise ValueError(f"{target}px does not divide dataset {native}px")

  data = dataclasses.replace(base_data, array_resolution=target)
  if pack_root is not None:
    data = dataclasses.replace(
        data,
        memmap_dir=f"{pack_root}/{target}/train",
        val_memmap_dir=f"{pack_root}/{target}/val",
    )

  test_datasets = (*module.PER_CN2_TEST, f"{data_name}/test/all_cn2")
  evaluation = EvalConfig(
      datasets=test_datasets,
      save_predictions=True,
      bootstrap=1000,
      scope_sweep=("same_realization", "same_cn2", "shuffled"),
  )

  candidates = _candidates(target, native)
  tag = f"coarse{target}"

  jobs: list[ExperimentConfig] = []

  for peak_lr in learning_rates:
    lr_tag = _lr_str(peak_lr)

    optim = OptimConfig(
        name="adamw",
        weight_decay=1e-4,
        grad_clip_norm=1.0,
        schedule=CosineSchedule(
            peak=peak_lr,
            warmup_steps=500,
            warmup_init_frac=1e-2,
            end_frac=1e-2,
        ),
    )

    for seed in seeds:
      # eval_batch_size=50 divides 750-sample shards cleanly without remainder
      train_cfg = dataclasses.replace(_training(seed, steps), eval_batch_size=50)

      for bb in backbones:
        base_model = _first_valid(candidates[bb], target, bb)

        for k in pilot_budgets:
          if bb in ("vit", "swin"):
            dim = 192 if bb == "vit" else 128
            arm_name = f"adaln_lct_k{k}"
            cond = _make_cond(
                "adaln_zero",
                encoder="lct",
                embed_dim=dim,
                k_max=k,
                k_train="fixed",
                pilot_char_type="index",
            )
          else:
            dim = 128
            arm_name = f"film_lct_k{k}"
            cond = _make_cond(
                "film",
                encoder="lct",
                embed_dim=dim,
                k_max=k,
                k_train="fixed",
                pilot_char_type="index",
            )

          name = f"exhaustive_13cn2_lct_k_sweep/{tag}/{bb}/{arm_name}/lr_{lr_tag}/seed{seed}"
          model = dataclasses.replace(base_model, conditioning=cond)
          jobs.append(
              ExperimentConfig(
                  name=name,
                  model=model,
                  data=data,
                  train=train_cfg,
                  optim=optim,
                  eval=evaluation,
                  tags=(
                      "exhaustive_13cn2_lct_k_sweep",
                      tag,
                      bb,
                      arm_name,
                      f"lr_{lr_tag}",
                      f"seed{seed}",
                  ),
              )
          )

  return jobs


def from_environment() -> list[ExperimentConfig]:
  """Build the sweep described by environment variables."""
  raw_res = os.environ.get("CSC_EXHAUSTIVE_RESOLUTION", "50")
  resolution = int(raw_res)

  raw_lrs = os.environ.get("CSC_EXHAUSTIVE_LRS", "3e-4,1e-3,3e-3")
  learning_rates = tuple(float(s.strip()) for s in raw_lrs.split(","))

  raw_seeds = os.environ.get("CSC_EXHAUSTIVE_SEEDS", "0,1,2,3,4")
  seeds = tuple(int(s.strip()) for s in raw_seeds.split(","))

  raw_k = os.environ.get("CSC_EXHAUSTIVE_PILOTS", "1,2,3,4")
  pilot_budgets = tuple(int(s.strip()) for s in raw_k.split(","))

  raw_steps = int(os.environ.get("CSC_EXHAUSTIVE_STEPS", "10000"))
  data_config = os.environ.get("CSC_EXHAUSTIVE_DATA", "study500")
  packs = os.environ.get("CSC_EXHAUSTIVE_PACKS", "data/packs/pairs")

  return build_exhaustive_13cn2_lct_k_sweep(
      data_name=data_config,
      resolution=resolution,
      learning_rates=learning_rates,
      seeds=seeds,
      pilot_budgets=pilot_budgets,
      steps=raw_steps,
      pack_root=packs,
  )


def get_sweep() -> list[ExperimentConfig]:
  """Entrypoint for csc-sweep."""
  return from_environment()
