"""Exhaustive pilot beam scaling sweep across 8 backbones, 3 learning rates, and 5 seeds.

Systematically trains and compares:
1. Fixed K=2: k_max=2, k_train="fixed"
2. Fixed K=3: k_max=3, k_train="fixed"
3. Fixed K=4: k_max=4, k_train="fixed"
4. Uniform Variable K: k_max=4, k_train="uniform" (randomly draws K in {1, 2, 3, 4} per sample)

Across all 8 architectural families:
- CNN, ResNet-18, ShuffleNet-V2, ConvNeXt-Femto, MLP-Mixer, ViT-Tiny, Swin-Tiny, Modal Projection
Across 3 learning rates ([3e-4, 1e-3, 3e-3]) and 5 seeds (0, 1, 2, 3, 4).
Total = 8 backbones x 4 regimes x 3 LRs x 5 seeds = 480 configurations.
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

REGIMES = [
  ("fixed_k2", 2, "fixed"),
  ("fixed_k3", 3, "fixed"),
  ("fixed_k4", 4, "fixed"),
  ("uniform_k4", 4, "uniform"),
]

# Best performing conditioning configurations per backbone from the exhaustive study
BEST_CONFIGS = {
  "resnet": {"mechanism": "film", "stages": (-1,), "embed_dim": 128, "label": "FiLM Late"},
  "cnn": {"mechanism": "film", "stages": (-1,), "embed_dim": 128, "label": "FiLM Late"},
  "shufflenet": {"mechanism": "film", "stages": None, "embed_dim": 128, "label": "FiLM All"},
  "mixer": {"mechanism": "film", "stages": None, "embed_dim": 128, "label": "FiLM All"},
  "convnext": {"mechanism": "film", "stages": None, "embed_dim": 128, "label": "FiLM All"},
  "modal_projection": {"mechanism": "film", "stages": None, "embed_dim": 128, "label": "FiLM All"},
  "vit": {"mechanism": "adaln_zero", "stages": None, "embed_dim": 192, "label": "AdaLN All"},
  "swin": {"mechanism": "adaln_zero", "stages": None, "embed_dim": 128, "label": "AdaLN All"},
}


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
  encoder: str = "cnn_deepsets",
  embed_dim: int = 128,
  stages: tuple[int, ...] | None = (-1,),
  k_max: int = 4,
  k_train: str = "fixed",
  init_scale: float = 0.0,
  include_target_in_pilots: bool = True,
  pilot_char_type: str = "learned",
) -> ConditioningConfig:
  """Factory helper for building ConditioningConfig instances for pilot scaling sweep."""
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
  )


def build_pilot_scaling_sweep(
  *,
  data_name: str = "study500",
  resolution: int = 50,
  learning_rates: tuple[float, ...] = (3e-4, 1e-3, 3e-3),
  seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
  steps: int = 10000,
  backbones: tuple[str, ...] = ORDER,
  pack_root: str | None = "data/packs/pairs",
) -> list[ExperimentConfig]:
  """Build the exhaustive pilot scaling sweep across 8 backbones."""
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
    scope_sweep=("same_realization",),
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
      train_cfg = dataclasses.replace(_training(seed, steps), eval_batch_size=50)

      for bb in backbones:
        base_model = _first_valid(candidates[bb], target, bb)

        # Select best performing conditioning option for this backbone
        opt = BEST_CONFIGS[bb]
        mech_name = opt["mechanism"]
        stages = opt["stages"]
        dim = opt["embed_dim"]

        for regime_name, k_max, k_train in REGIMES:
          cond = _make_cond(
            mechanism=mech_name,
            embed_dim=dim,
            k_max=k_max,
            k_train=k_train,
            stages=stages,
          )

          name = f"pilot_scaling_sweep/{tag}/{bb}/{regime_name}/lr_{lr_tag}/seed{seed}"
          model = dataclasses.replace(base_model, conditioning=cond)

          jobs.append(
            ExperimentConfig(
              name=name,
              model=model,
              data=data,
              train=train_cfg,
              optim=optim,
              eval=evaluation,
              tags=("pilot_scaling_sweep", tag, bb, regime_name, f"lr_{lr_tag}", f"seed{seed}"),
            )
          )

  return jobs


def from_environment() -> list[ExperimentConfig]:
  """Build the sweep described by environment variables."""
  raw_res = os.environ.get("CSC_PILOT_SCALING_RESOLUTION", "50")
  resolution = int(raw_res)

  raw_lrs = os.environ.get("CSC_PILOT_SCALING_LRS", "3e-4,1e-3,3e-3")
  learning_rates = tuple(float(s.strip()) for s in raw_lrs.split(","))

  raw_seeds = os.environ.get("CSC_PILOT_SCALING_SEEDS", "0,1,2,3,4")
  seeds = tuple(int(s.strip()) for s in raw_seeds.split(","))

  raw_steps = int(os.environ.get("CSC_PILOT_SCALING_STEPS", "10000"))
  raw_data = os.environ.get("CSC_PILOT_SCALING_DATA", "study500")

  raw_bb = os.environ.get("CSC_PILOT_SCALING_BACKBONES")
  backbones = tuple(b.strip() for b in raw_bb.split(",")) if raw_bb else ORDER

  pack_root = os.environ.get("CSC_PILOT_SCALING_PACKS", "data/packs/pairs") or None

  return build_pilot_scaling_sweep(
    data_name=raw_data,
    resolution=resolution,
    learning_rates=learning_rates,
    seeds=seeds,
    steps=raw_steps,
    backbones=backbones,
    pack_root=pack_root,
  )


def get_sweep() -> list[ExperimentConfig]:
  """Entrypoint for csc-sweep."""
  return from_environment()

