"""The exhaustive conditioning sweep: systematic comparison of all conditioning variants.

Expands beyond the single-technique pair study to evaluate:
1. Core mechanisms per backbone:
   - Convolutional/MLP: plain, bn_adapt, channel_concat, film (all stages),
     film_late (last stage), hypernet_lora (rank 4, 8, 16), oracle_cn2.
   - Transformers: plain, bn_adapt, adaln, adaln_zero, xattn,
     token_concat_resampled, hypernet_lora, oracle_cn2.
2. Representation & Regularization ablations:
   - cnn_mean vs cnn_deepsets reference pooling.
   - aux_cn2_weight=0.05 target-normalized auxiliary loss.
   - init_scale=0.01 step-0 gradient bypass vs 0.0 identity start.
3. Rigorous Controls:
   - scope="global" for unmatched turbulence realizations.
   - scope_sweep=("same_cn2", "shuffled") evaluated for all models at test time.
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

from csc.configs.base import ConstantSchedule, OptimConfig
from csc.configs.data import DataConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.loader import load_module
from csc.configs.model import ConditioningConfig, ModelConfig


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


def build_exhaustive_sweep(
  *,
  data_name: str = "study500",
  resolution: int | None = 50,
  seeds: tuple[int, ...] = (0, 1),
  steps: int = 10000,
  backbones: tuple[str, ...] = ORDER,
  pack_root: str | None = "data/packs/pairs",
) -> list[ExperimentConfig]:
  """Build the full exhaustive conditioning sweep across architectures and variants."""
  module = load_module(CONFIG_ROOT / "data" / f"{data_name}.py")
  base_data: DataConfig = module.get_config()
  native = base_data.array_resolution
  if native is None:
    raise ValueError(f"{data_name} does not pin array_resolution")

  target = native if resolution is None else resolution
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
  optim = OptimConfig(name="adamw", weight_decay=1e-4, schedule=ConstantSchedule(peak=1e-3))
  candidates = _candidates(target, native)
  tag = "native" if resolution is None else f"coarse{target}"

  jobs: list[ExperimentConfig] = []

  for seed in seeds:
    train_cfg = _training(seed, steps)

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
        # Late-stage FiLM ablation to cure deep convnet capacity overparameterization
        late_stage = (len(base_model.channels) - 1,)
        mech_variants.append(("film_late", _make_cond("film", stages=late_stage)))

      if bb == "cnn":
        mech_variants.append(("channel_concat", _make_cond("channel_concat")))
        mech_variants.append(("hypernet_lora_r8", _make_cond("hypernet_lora", lora_rank=8)))

      if bb == "resnet":
        # Test low-rank restriction to prevent overfitting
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

      # --- Arm 2: Representation & Loss Ablations (Selected Trunks) ---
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
        name = f"exhaustive/{tag}/{bb}/{arm_name}/seed{seed}"
        model = dataclasses.replace(base_model, conditioning=cond)
        jobs.append(
          ExperimentConfig(
            name=name,
            model=model,
            data=data,
            train=train_cfg,
            optim=optim,
            eval=evaluation,
            tags=("exhaustive", tag, bb, arm_name, f"seed{seed}"),
          )
        )

  return jobs


def from_environment() -> list[ExperimentConfig]:
  """Build the sweep described by environment variables."""
  raw_res = os.environ.get("CSC_EXHAUSTIVE_RESOLUTION", "50")
  resolution = None if raw_res == "native" else int(raw_res)

  raw_seeds = os.environ.get("CSC_EXHAUSTIVE_SEEDS", "0,1")
  seeds = tuple(int(s.strip()) for s in raw_seeds.split(","))

  raw_steps = int(os.environ.get("CSC_EXHAUSTIVE_STEPS", "10000"))
  raw_data = os.environ.get("CSC_EXHAUSTIVE_DATA", "study500")

  raw_bb = os.environ.get("CSC_EXHAUSTIVE_BACKBONES")
  backbones = tuple(b.strip() for b in raw_bb.split(",")) if raw_bb else ORDER

  pack_root = os.environ.get("CSC_EXHAUSTIVE_PACKS", "data/packs/pairs") or None

  return build_exhaustive_sweep(
    data_name=raw_data,
    resolution=resolution,
    seeds=seeds,
    steps=raw_steps,
    backbones=backbones,
    pack_root=pack_root,
  )


def get_sweep() -> list[ExperimentConfig]:
  """Entrypoint for csc-sweep."""
  return from_environment()
