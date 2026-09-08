"""Exhaustive conditioning sweep for 13 turbulence levels with Learning Rate Sweep & 5 Seeds.

Systematic evaluation of 59 conditioning variants across 8 backbones, 3 learning rates
([3e-4, 1e-3, 3e-3]), and 5 random seeds (0, 1, 2, 3, 4), totaling 885 training runs.
Pinned to 50px resolution (coarse50) with complete zero-overlap isolation
(runs/exhaustive_13cn2_lrsweep) and Cosine learning rate schedule with linear ramp-up.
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
  K_MAX,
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
  scope: str = "same_cn2",
  encoder: str = "cnn_deepsets",
  embed_dim: int = 128,
  lora_rank: int = 8,
  stages: tuple[int, ...] | None = None,
  init_scale: float = 0.0,
  aux_cn2_weight: float = 0.0,
) -> ConditioningConfig:
  """Factory helper for building ConditioningConfig instances."""
  if mechanism == "none":
    return ConditioningConfig(mechanism="none")
  if mechanism == "oracle_cn2":
    return ConditioningConfig(
      mechanism="oracle_cn2",
      embed_dim=embed_dim,
      stages=stages,
      init_scale=init_scale,
    )
  if mechanism == "channel_concat":
    return ConditioningConfig(
      mechanism="channel_concat",
      scope=scope,
      k_max=K_MAX,
      k_train="uniform",
    )
  if mechanism == "bn_adapt":
    return ConditioningConfig(
      mechanism="bn_adapt",
      scope=scope,
      k_max=K_MAX,
      k_train="uniform",
    )

  return ConditioningConfig(
    mechanism=mechanism,
    encoder=encoder,
    scope=scope,
    embed_dim=embed_dim,
    k_max=K_MAX,
    k_train="uniform",
    lora_rank=lora_rank,
    stages=stages,
    init_scale=init_scale,
    aux_cn2_weight=aux_cn2_weight,
  )


def build_exhaustive_13cn2_lrsweep(
  *,
  data_name: str = "study500",
  resolution: int = 50,
  learning_rates: tuple[float, ...] = (3e-4, 1e-3, 3e-3),
  seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
  steps: int = 10000,
  backbones: tuple[str, ...] = ORDER,
  pack_root: str | None = "data/packs/pairs",
) -> list[ExperimentConfig]:
  """Build the exhaustive conditioning sweep for 13 turbulence levels with LR sweep & 5 seeds.

  Args:
    data_name: Name of the registered base dataset module under configs/data/ (default: study500).
    resolution: Downsampled spatial resolution in pixels (default: 50).
    learning_rates: Tuple of peak learning rates to sweep (default: 3e-4, 1e-3, 3e-3).
    seeds: Tuple of random seeds for parameter init & shuffling (default: 0, 1, 2, 3, 4).
    steps: Total training steps per run (default: 10,000).
    backbones: Tuple of backbones to include (default: ORDER containing all 8 architectures).
    pack_root: Directory containing pre-packed memmaps (default: data/packs/pairs).

  Returns:
    List of 885 ExperimentConfig objects.
  """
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
    scope_sweep=("same_cn2", "shuffled"),
  )

  candidates = _candidates(target, native)
  tag = f"coarse{target}"

  jobs: list[ExperimentConfig] = []

  for peak_lr in learning_rates:
    lr_tag = _lr_str(peak_lr)

    # Cosine schedule with linear warmup: 500-step ramp-up (5% of 10,000 steps)
    # warmup_init_frac=1e-2 and end_frac=1e-2 ensure minimum LR stays at >= 3e-6 at 3e-4,
    # safely above float32 machine epsilon (~1.19e-7) to prevent gradient truncation.
    # grad_clip_norm=1.0 protects transformers and zero-init projections at 3e-3.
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
      # Set eval_batch_size=50 so 750-sample shards divide exactly (15 batches, 0 remainder)
      train_cfg = dataclasses.replace(_training(seed, steps), eval_batch_size=50)

      for bb in backbones:
        base_model = _first_valid(candidates[bb], target, bb)

        # --- Arm 1: Core Mechanisms per Architecture ---
        mech_variants: list[tuple[str, ConditioningConfig]] = [
          ("plain", _make_cond("none")),
          ("bn_adapt", _make_cond("bn_adapt")),
          ("oracle_cn2", _make_cond("oracle_cn2")),
        ]

        if bb in ("cnn", "resnet", "convnext", "shufflenet", "mixer", "modal_projection"):
          mech_variants.append(("film", _make_cond("film")))

        if bb in ("resnet", "convnext"):
          late_stage = (len(base_model.channels) - 1,)
          mech_variants.append(("film_late", _make_cond("film", stages=late_stage)))

        if bb == "cnn":
          mech_variants.append(("channel_concat", _make_cond("channel_concat")))
          mech_variants.append(("hypernet_lora_r8", _make_cond("hypernet_lora", lora_rank=8)))

        if bb == "resnet":
          mech_variants.append(("hypernet_lora_r4", _make_cond("hypernet_lora", lora_rank=4)))
          mech_variants.append(("hypernet_lora_r16", _make_cond("hypernet_lora", lora_rank=16)))

        if bb in ("convnext", "shufflenet"):
          mech_variants.append(("hypernet_lora_r8", _make_cond("hypernet_lora", lora_rank=8)))

        if bb in ("vit", "swin"):
          mech_variants.append(("adaln", _make_cond("adaln", embed_dim=192 if bb == "vit" else 128)))
          mech_variants.append(
            ("adaln_zero", _make_cond("adaln_zero", embed_dim=192 if bb == "vit" else 128))
          )

        if bb == "vit":
          mech_variants.append(("xattn", _make_cond("xattn", embed_dim=192)))
          mech_variants.append(
            ("token_concat_resampled", _make_cond("token_concat_resampled", embed_dim=192))
          )
          mech_variants.append(("hypernet_lora_r8", _make_cond("hypernet_lora", lora_rank=8)))

        # --- Arm 2: Representation & Loss Ablations ---
        if bb in ("cnn", "resnet"):
          mech_variants.append(
            ("film_cnn_mean", _make_cond("film", encoder="cnn_mean"))
          )
          mech_variants.append(
            ("film_aux_cn2", _make_cond("film", aux_cn2_weight=0.05))
          )
          if bb == "resnet":
            mech_variants.append(
              ("film_init01", _make_cond("film", init_scale=0.01))
            )

        if bb == "vit":
          mech_variants.append(
            ("adaln_zero_cnn_mean", _make_cond("adaln_zero", encoder="cnn_mean", embed_dim=192))
          )
          mech_variants.append(
            ("adaln_zero_aux_cn2", _make_cond("adaln_zero", aux_cn2_weight=0.05, embed_dim=192))
          )
          mech_variants.append(
            ("adaln_zero_init01", _make_cond("adaln_zero", init_scale=0.01, embed_dim=192))
          )

        # --- Arm 3: Scope Controls (global) ---
        if bb in ("cnn", "resnet", "vit", "swin", "mixer", "modal_projection"):
          primary_mech = "adaln_zero" if bb in ("vit", "swin") else "film"
          mech_variants.append(
            ("global_ctrl", _make_cond(primary_mech, scope="global", embed_dim=192 if bb == "vit" else 128))
          )

        for arm_name, cond in mech_variants:
          # Structured hierarchical name prefix containing architecture, arm, lr, and seed
          name = f"exhaustive_13cn2_lrsweep/{tag}/{bb}/{arm_name}/lr_{lr_tag}/seed{seed}"
          model = dataclasses.replace(base_model, conditioning=cond)
          jobs.append(
            ExperimentConfig(
              name=name,
              model=model,
              data=data,
              train=train_cfg,
              optim=optim,
              eval=evaluation,
              tags=("exhaustive_13cn2_lrsweep", tag, bb, arm_name, f"lr_{lr_tag}", f"seed{seed}"),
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

  raw_steps = int(os.environ.get("CSC_EXHAUSTIVE_STEPS", "10000"))
  raw_data = os.environ.get("CSC_EXHAUSTIVE_DATA", "study500")

  raw_bb = os.environ.get("CSC_EXHAUSTIVE_BACKBONES")
  backbones = tuple(b.strip() for b in raw_bb.split(",")) if raw_bb else ORDER

  pack_root = os.environ.get("CSC_EXHAUSTIVE_PACKS", "data/packs/pairs") or None

  return build_exhaustive_13cn2_lrsweep(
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

