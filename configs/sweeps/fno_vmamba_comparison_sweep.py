"""Multi-Seed and Multi-Learning-Rate Comparison Sweep for FNO and VMamba.

Scientific Objective:
Statistically rigorous comparison (>= 5 seeds, 3 learning rates: 3e-4, 1e-3, 3e-3)
between:
1. Fourier Neural Operator (FNO-2D, SpectralConv wave operator):
   - Unconditional Baseline (plain)
   - FiLM-conditioned on channel pilots (K=4, same_cn2)
2. Vision Mamba (VMamba, 2D S6 selective state-space model):
   - Unconditional Baseline (plain)
   - AdaLN-Zero conditioned on channel pilots (K=4, same_cn2)

Each model is trained with Cosine decay schedule + linear warmup, then evaluated
across all 13 physical turbulence shards with bootstrap confidence intervals.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
import sys

_SWEEPS_DIR = Path(__file__).resolve().parent
_CONFIGS_DIR = _SWEEPS_DIR.parent
for p in (str(_SWEEPS_DIR), str(_CONFIGS_DIR)):
  if p not in sys.path:
    sys.path.insert(0, p)

from _base import CONFIG_ROOT
from _pairs import _training

from csc.configs.base import CosineSchedule, OptimConfig
from csc.configs.data import DataConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.loader import load_module
from csc.configs.model import ConditioningConfig

from csc.models.backbones.fno import FNO2DConfig
from csc.models.backbones.vmamba import VMambaConfig


def _lr_str(lr: float) -> str:
  """Convert learning rate float to standardized compact string format."""
  if abs(lr - 3e-4) < 1e-6:
    return "3e-4"
  if abs(lr - 1e-3) < 1e-6:
    return "1e-3"
  if abs(lr - 3e-3) < 1e-6:
    return "3e-3"
  return f"{lr:.1e}".replace(".0e", "e")


def build_fno_vmamba_sweep(
    data_name: str = "study500",
    resolution: int = 50,
    learning_rates: tuple[float, ...] = (3e-4, 1e-3, 3e-3),
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    steps: int = 15200,
    include_oracle: bool = False,
    pack_root: str | None = "data/packs/pairs",
) -> list[ExperimentConfig]:
  """Generate the list of experiment configs for FNO and VMamba comparison."""
  module = load_module(CONFIG_ROOT / "data" / f"{data_name}.py")
  data: DataConfig = module.get_config()

  if pack_root is not None:
    data = dataclasses.replace(
        data,
        array_resolution=resolution,
        memmap_dir=f"{pack_root}/{resolution}/train",
        val_memmap_dir=f"{pack_root}/{resolution}/val",
    )

  test_datasets = (*module.PER_CN2_TEST, f"lg15/res{data_name.replace('study', '')}_bin1/test/all_cn2")
  evaluation = EvalConfig(
      datasets=test_datasets,
      save_predictions=True,
      bootstrap=1000,
      scope_sweep=("same_realization", "same_cn2", "shuffled"),
  )

  # Model architecture definitions
  fno_base = FNO2DConfig(modes_x=12, modes_y=12, width=64, depth=4, norm_groups=4, dropout=0.3)
  vmamba_base = VMambaConfig(
      resolution=resolution,
      patch_size=5,
      dim=64,
      d_state=16,
      depth=4,
      dropout=0.1,
  )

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
            warmup_init_frac=0.0,
            end_frac=0.0,
        ),
    )

    for seed in seeds:
      # eval_batch_size=50 divides 750-sample shards cleanly without remainder
      train_cfg = dataclasses.replace(
          _training(seed, steps),
          batch_size=256,
          eval_batch_size=50,
          eval_every_steps=500,
          checkpoint_every_steps=1000,
          early_stopping_patience=20,
      )

      # --- 1. FNO Arm ---
      # 1.1 FNO Plain
      jobs.append(
          ExperimentConfig(
              name=f"fno_multiseed/fno/plain/lr_{lr_tag}/seed{seed}",
              model=dataclasses.replace(fno_base, conditioning=ConditioningConfig(mechanism="none")),
              data=data,
              train=train_cfg,
              optim=optim,
              eval=evaluation,
              tags=("fno_vmamba_multiseed", "fno", "plain", f"lr_{lr_tag}", f"seed{seed}"),
          )
      )
      # 1.2 FNO FiLM (K=4)
      jobs.append(
          ExperimentConfig(
              name=f"fno_multiseed/fno/film_k4/lr_{lr_tag}/seed{seed}",
              model=dataclasses.replace(
                  fno_base,
                  conditioning=ConditioningConfig(
                      mechanism="film",
                      encoder="cnn_deepsets",
                      scope="same_cn2",
                      embed_dim=128,
                      k_max=4,
                      k_train="uniform",
                      init_scale=0.0,
                  ),
              ),
              data=data,
              train=train_cfg,
              optim=optim,
              eval=evaluation,
              tags=("fno_vmamba_multiseed", "fno", "film_k4", f"lr_{lr_tag}", f"seed{seed}"),
          )
      )
      if include_oracle:
        jobs.append(
            ExperimentConfig(
                name=f"fno_multiseed/fno/oracle_cn2/lr_{lr_tag}/seed{seed}",
                model=dataclasses.replace(
                    fno_base,
                    conditioning=ConditioningConfig(mechanism="oracle_cn2", embed_dim=128),
                ),
                data=data,
                train=train_cfg,
                optim=optim,
                eval=evaluation,
                tags=("fno_vmamba_multiseed", "fno", "oracle_cn2", f"lr_{lr_tag}", f"seed{seed}"),
            )
        )

      # --- 2. VMamba Arm ---
      # 2.1 VMamba Plain
      jobs.append(
          ExperimentConfig(
              name=f"fno_multiseed/vmamba/plain/lr_{lr_tag}/seed{seed}",
              model=dataclasses.replace(
                  vmamba_base, conditioning=ConditioningConfig(mechanism="none")
              ),
              data=data,
              train=train_cfg,
              optim=optim,
              eval=evaluation,
              tags=("fno_vmamba_multiseed", "vmamba", "plain", f"lr_{lr_tag}", f"seed{seed}"),
          )
      )
      # 2.2 VMamba AdaLN (K=4)
      jobs.append(
          ExperimentConfig(
              name=f"fno_multiseed/vmamba/adaln_k4/lr_{lr_tag}/seed{seed}",
              model=dataclasses.replace(
                  vmamba_base,
                  conditioning=ConditioningConfig(
                      mechanism="adaln_zero",
                      encoder="cnn_deepsets",
                      scope="same_cn2",
                      embed_dim=128,
                      k_max=4,
                      k_train="uniform",
                      init_scale=0.0,
                  ),
              ),
              data=data,
              train=train_cfg,
              optim=optim,
              eval=evaluation,
              tags=("fno_vmamba_multiseed", "vmamba", "adaln_k4", f"lr_{lr_tag}", f"seed{seed}"),
          )
      )
      if include_oracle:
        jobs.append(
            ExperimentConfig(
                name=f"fno_multiseed/vmamba/oracle_cn2/lr_{lr_tag}/seed{seed}",
                model=dataclasses.replace(
                    vmamba_base,
                    conditioning=ConditioningConfig(mechanism="oracle_cn2", embed_dim=128),
                ),
                data=data,
                train=train_cfg,
                optim=optim,
                eval=evaluation,
                tags=("fno_vmamba_multiseed", "vmamba", "oracle_cn2", f"lr_{lr_tag}", f"seed{seed}"),
            )
        )

  return jobs


def from_environment() -> list[ExperimentConfig]:
  """Build the sweep described by environment variables."""
  raw_res = int(os.environ.get("CSC_RESOLUTION", "50"))
  raw_lrs = os.environ.get("CSC_LRS", "3e-4,1e-3,3e-3")
  learning_rates = tuple(float(s.strip()) for s in raw_lrs.split(","))

  raw_seeds = os.environ.get("CSC_SEEDS", "0,1,2,3,4")
  seeds = tuple(int(s.strip()) for s in raw_seeds.split(","))

  raw_steps = int(os.environ.get("CSC_STEPS", "15200"))
  raw_data = os.environ.get("CSC_DATA", "study500")
  include_oracle = os.environ.get("CSC_INCLUDE_ORACLE", "0").lower() in ("1", "true", "yes")

  pack_root = os.environ.get("CSC_PACKS", "data/packs/pairs") or None

  return build_fno_vmamba_sweep(
      data_name=raw_data,
      resolution=raw_res,
      learning_rates=learning_rates,
      seeds=seeds,
      steps=raw_steps,
      include_oracle=include_oracle,
      pack_root=pack_root,
  )


def get_sweep() -> list[ExperimentConfig]:
  """Entrypoint for csc-sweep."""
  return from_environment()
