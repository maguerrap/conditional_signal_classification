"""Master Unified Conditioning Sweep on 13 Turbulence Levels at 50px.

Comprehensive single-shot benchmark answering:
1. Physical Conditioning Gain & Baseline Capacity Superiority:
   Conditioned models vs. 3 unconditioned capacity tiers (plain_base, plain_medium, plain_large).
2. Mechanism Face-Off:
   Feature modulation (FiLM & AdaLN-Zero) vs. 1D & 2D-RoPE cross-attention vs.
   channel concatenation vs. token concatenation (direct & resampled) vs.
   LoRA hypernetworks (rank 4, 8, 16) vs. BN recalibration.
3. Pilot Scaling & Rapid Saturation:
   K in {1, 2, 3, 4} vs. Adaptive Uniform K.
4. Learning Rate Interaction & Sensitivity:
   Full grid over lr in {3e-4, 1e-3, 3e-3} with Cosine schedule + linear warmup.
"""

from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path

# Add configs/sweeps and configs to path
_SWEEPS_DIR = Path(__file__).resolve().parent
_CONFIGS_DIR = _SWEEPS_DIR.parent
for p in (str(_SWEEPS_DIR), str(_CONFIGS_DIR)):
  if p not in sys.path:
    sys.path.insert(0, p)

from _base import CONFIG_ROOT
from _pairs import ORDER, _training

from csc.configs.base import CosineSchedule, OptimConfig
from csc.configs.data import DataConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.loader import load_module
from csc.configs.model import ConditioningConfig, ModelConfig

from csc.models.backbones.cnn import CNNConfig
from csc.models.backbones.convnext import ConvNeXtConfig
from csc.models.backbones.mixer import MixerConfig
from csc.models.backbones.modal_projection import ModalProjectionConfig
from csc.models.backbones.resnet import ResNetConfig
from csc.models.backbones.shufflenet import ShuffleNetV2Config
from csc.models.backbones.swin import SwinConfig
from csc.models.backbones.vit import ViTConfig


def _lr_str(lr: float) -> str:
  """Convert learning rate float to standardized compact string format."""
  if abs(lr - 3e-4) < 1e-6:
    return "3e-4"
  if abs(lr - 1e-3) < 1e-6:
    return "1e-3"
  if abs(lr - 3e-3) < 1e-6:
    return "3e-3"
  return f"{lr:.1e}".replace(".0e", "e")


def _get_capacity_models(resolution: int = 50) -> dict[str, dict[str, ModelConfig]]:
  """Return validated base, medium, and large configurations for all 8 backbones at 50px."""
  res = resolution
  return {
    "cnn": {
      "base": CNNConfig(channels=(20, 40, 80), norm_groups=4, mlp_hidden=(80, 40), dropout=0.3),
      "med": CNNConfig(channels=(32, 64, 128), norm_groups=4, mlp_hidden=(128, 64), dropout=0.3),
      "lrg": CNNConfig(channels=(48, 96, 192), norm_groups=4, mlp_hidden=(192, 96), dropout=0.3),
    },
    "resnet": {
      "base": ResNetConfig(channels=(64, 128, 256, 512), blocks_per_stage=(2, 2, 2, 2), norm_groups=8, dropout=0.1),
      "med": ResNetConfig(channels=(96, 192, 384, 768), blocks_per_stage=(2, 2, 2, 2), norm_groups=8, dropout=0.1),
      "lrg": ResNetConfig(channels=(128, 256, 512, 1024), blocks_per_stage=(2, 2, 2, 2), norm_groups=8, dropout=0.1),
    },
    "convnext": {
      "base": ConvNeXtConfig(channels=(48, 96, 192), blocks_per_stage=(2, 2, 6), stem_patch=2, dropout=0.1),
      "med": ConvNeXtConfig(channels=(64, 128, 256), blocks_per_stage=(3, 3, 9), stem_patch=2, dropout=0.1),
      "lrg": ConvNeXtConfig(channels=(96, 192, 384), blocks_per_stage=(3, 3, 9), stem_patch=2, dropout=0.1),
    },
    "shufflenet": {
      "base": ShuffleNetV2Config(stage_features=(48, 96, 192), stem_pool=False, final_features=512, dropout=0.3),
      "med": ShuffleNetV2Config(stage_features=(64, 128, 256), stem_pool=False, final_features=768, dropout=0.3),
      "lrg": ShuffleNetV2Config(stage_features=(96, 192, 384), stem_pool=False, final_features=1024, dropout=0.3),
    },
    "mixer": {
      "base": MixerConfig(resolution=res, patch_size=5, dim=192, depth=8, dropout=0.1),
      "med": MixerConfig(resolution=res, patch_size=5, dim=256, depth=10, dropout=0.1),
      "lrg": MixerConfig(resolution=res, patch_size=5, dim=384, depth=12, dropout=0.1),
    },
    "modal_projection": {
      "base": ModalProjectionConfig(resolution=res, w0_pixels=3.0, hidden=(64, 32), whiten=True, dropout=0.1),
      "med": ModalProjectionConfig(resolution=res, w0_pixels=3.0, hidden=(128, 64), whiten=True, dropout=0.1),
      "lrg": ModalProjectionConfig(resolution=res, w0_pixels=3.0, hidden=(256, 128), whiten=True, dropout=0.1),
    },
    "vit": {
      "base": ViTConfig(resolution=res, patch_size=5, dim=192, depth=6, num_heads=3, dropout=0.1),
      "med": ViTConfig(resolution=res, patch_size=5, dim=256, depth=8, num_heads=4, dropout=0.1),
      "lrg": ViTConfig(resolution=res, patch_size=5, dim=384, depth=10, num_heads=6, dropout=0.1),
    },
    "swin": {
      "base": SwinConfig(resolution=res, patch_size=5, window=5, dim=96, blocks_per_stage=(2, 6), num_heads=(3, 6), dropout=0.1),
      "med": SwinConfig(resolution=res, patch_size=5, window=5, dim=128, blocks_per_stage=(2, 8), num_heads=(4, 8), dropout=0.1),
      "lrg": SwinConfig(resolution=res, patch_size=5, window=5, dim=160, blocks_per_stage=(2, 10), num_heads=(5, 10), dropout=0.1),
    },
  }


def _make_cond(
  mechanism: str,
  *,
  scope: str = "same_realization",
  encoder: str = "cnn_deepsets",
  embed_dim: int = 128,
  lora_rank: int = 8,
  stages: tuple[int, ...] | None = None,
  k_max: int = 1,
  k_train: str = "fixed",
  init_scale: float = 0.0,
  include_target_in_pilots: bool = True,
  pilot_char_type: str = "index",
  num_modes: int = 15,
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
      k_max=k_max,
      k_train=k_train,
    )
  if mechanism == "token_concat":
    return ConditioningConfig(
      mechanism="token_concat",
      scope=scope,
      k_max=k_max,
      k_train=k_train,
    )
  if mechanism == "token_concat_resampled":
    return ConditioningConfig(
      mechanism="token_concat_resampled",
      scope=scope,
      embed_dim=embed_dim,
      k_max=k_max,
      k_train=k_train,
    )
  if mechanism == "bn_adapt":
    return ConditioningConfig(
      mechanism="bn_adapt",
      scope=scope,
      k_max=k_max,
      k_train=k_train,
    )

  return ConditioningConfig(
    mechanism=mechanism,
    encoder=encoder,
    scope=scope,
    embed_dim=embed_dim,
    k_max=k_max,
    k_train=k_train,
    lora_rank=lora_rank,
    stages=stages,
    init_scale=init_scale,
    include_target_in_pilots=include_target_in_pilots,
    pilot_char_type=pilot_char_type,
    num_modes=num_modes,
  )


def build_master_unified_sweep(
  *,
  data_name: str = "study500",
  resolution: int = 50,
  learning_rates: tuple[float, ...] = (3e-4, 1e-3, 3e-3),
  seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
  steps: int = 10000,
  backbones: tuple[str, ...] = ORDER,
  pack_root: str | None = "data/packs/pairs",
) -> list[ExperimentConfig]:
  """Construct the unified master sweep matrix."""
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

  capacity_models = _get_capacity_models(target)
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
      # eval_batch_size=50 divides 750-sample shards cleanly (15 batches, 0 remainder)
      train_cfg = dataclasses.replace(_training(seed, steps), eval_batch_size=50)

      for bb in backbones:
        base_model = capacity_models[bb]["base"]
        med_model = capacity_models[bb]["med"]
        lrg_model = capacity_models[bb]["lrg"]

        # Backbones embedding dimension for modulation/attention
        emb_dim = 192 if bb == "vit" else (128 if bb == "swin" else 128)

        # -------------------------------------------------------------
        # Arm 1: Capacity Baselines & Scientific Controls
        # -------------------------------------------------------------
        # plain baselines (base, medium, large capacity)
        jobs.append(
          ExperimentConfig(
            name=f"master_unified/{tag}/{bb}/plain_base/lr_{lr_tag}/seed{seed}",
            model=dataclasses.replace(base_model, conditioning=_make_cond("none")),
            data=data,
            train=train_cfg,
            optim=optim,
            eval=evaluation,
            tags=("master_unified", tag, bb, "plain_base", f"lr_{lr_tag}", f"seed{seed}"),
          )
        )
        jobs.append(
          ExperimentConfig(
            name=f"master_unified/{tag}/{bb}/plain_medium/lr_{lr_tag}/seed{seed}",
            model=dataclasses.replace(med_model, conditioning=_make_cond("none")),
            data=data,
            train=train_cfg,
            optim=optim,
            eval=evaluation,
            tags=("master_unified", tag, bb, "plain_medium", f"lr_{lr_tag}", f"seed{seed}"),
          )
        )
        jobs.append(
          ExperimentConfig(
            name=f"master_unified/{tag}/{bb}/plain_large/lr_{lr_tag}/seed{seed}",
            model=dataclasses.replace(lrg_model, conditioning=_make_cond("none")),
            data=data,
            train=train_cfg,
            optim=optim,
            eval=evaluation,
            tags=("master_unified", tag, bb, "plain_large", f"lr_{lr_tag}", f"seed{seed}"),
          )
        )
        # oracle upper bound & global unmatched null control
        primary_mech = "adaln_zero" if bb in ("vit", "swin") else "film"
        jobs.append(
          ExperimentConfig(
            name=f"master_unified/{tag}/{bb}/oracle_cn2/lr_{lr_tag}/seed{seed}",
            model=dataclasses.replace(base_model, conditioning=_make_cond("oracle_cn2", embed_dim=emb_dim)),
            data=data,
            train=train_cfg,
            optim=optim,
            eval=evaluation,
            tags=("master_unified", tag, bb, "oracle_cn2", f"lr_{lr_tag}", f"seed{seed}"),
          )
        )
        jobs.append(
          ExperimentConfig(
            name=f"master_unified/{tag}/{bb}/global_ctrl/lr_{lr_tag}/seed{seed}",
            model=dataclasses.replace(base_model, conditioning=_make_cond(primary_mech, scope="global", embed_dim=emb_dim)),
            data=data,
            train=train_cfg,
            optim=optim,
            eval=evaluation,
            tags=("master_unified", tag, bb, "global_ctrl", f"lr_{lr_tag}", f"seed{seed}"),
          )
        )

        # -------------------------------------------------------------
        # Arm 2: Feature Modulation & Pilot Scaling (K=1..4, uniform)
        # -------------------------------------------------------------
        mech_variants: list[tuple[str, ConditioningConfig]] = []

        if bb in ("cnn", "resnet", "convnext", "shufflenet", "mixer", "modal_projection"):
          # LCT scaling K=1..4 and adaptive uniform
          mech_variants.append(("film_lct_k1", _make_cond("film", encoder="lct", embed_dim=emb_dim, k_max=1, k_train="fixed")))
          mech_variants.append(("film_lct_k2", _make_cond("film", encoder="lct", embed_dim=emb_dim, k_max=2, k_train="fixed")))
          mech_variants.append(("film_lct_k3", _make_cond("film", encoder="lct", embed_dim=emb_dim, k_max=3, k_train="fixed")))
          mech_variants.append(("film_lct_k4", _make_cond("film", encoder="lct", embed_dim=emb_dim, k_max=4, k_train="fixed")))
          mech_variants.append(("film_lct_uniform", _make_cond("film", encoder="lct", embed_dim=emb_dim, k_max=4, k_train="uniform")))

          # CNN Set Encoder scaling
          mech_variants.append(("film_cnn_k1", _make_cond("film", encoder="cnn_deepsets", embed_dim=emb_dim, k_max=1, k_train="fixed")))
          mech_variants.append(("film_cnn_k4", _make_cond("film", encoder="cnn_deepsets", embed_dim=emb_dim, k_max=4, k_train="fixed")))
          mech_variants.append(("film_cnn_uniform", _make_cond("film", encoder="cnn_deepsets", embed_dim=emb_dim, k_max=4, k_train="uniform")))

          # Late stage FiLM ablation for deep convnets
          if bb in ("resnet", "convnext"):
            late_stage = (len(base_model.channels) - 1,)
            mech_variants.append(("film_late_lct_k4", _make_cond("film", encoder="lct", stages=late_stage, embed_dim=emb_dim, k_max=4, k_train="fixed")))

        elif bb in ("vit", "swin"):
          # AdaLN-Zero with LCT scaling K=1..4 and adaptive uniform
          mech_variants.append(("adaln_lct_k1", _make_cond("adaln_zero", encoder="lct", embed_dim=emb_dim, k_max=1, k_train="fixed")))
          mech_variants.append(("adaln_lct_k2", _make_cond("adaln_zero", encoder="lct", embed_dim=emb_dim, k_max=2, k_train="fixed")))
          mech_variants.append(("adaln_lct_k3", _make_cond("adaln_zero", encoder="lct", embed_dim=emb_dim, k_max=3, k_train="fixed")))
          mech_variants.append(("adaln_lct_k4", _make_cond("adaln_zero", encoder="lct", embed_dim=emb_dim, k_max=4, k_train="fixed")))
          mech_variants.append(("adaln_lct_uniform", _make_cond("adaln_zero", encoder="lct", embed_dim=emb_dim, k_max=4, k_train="uniform")))

          # AdaLN-Zero with CNN Set Encoder
          mech_variants.append(("adaln_cnn_k1", _make_cond("adaln_zero", encoder="cnn_deepsets", embed_dim=emb_dim, k_max=1, k_train="fixed")))
          mech_variants.append(("adaln_cnn_k4", _make_cond("adaln_zero", encoder="cnn_deepsets", embed_dim=emb_dim, k_max=4, k_train="fixed")))
          mech_variants.append(("adaln_cnn_uniform", _make_cond("adaln_zero", encoder="cnn_deepsets", embed_dim=emb_dim, k_max=4, k_train="uniform")))

        # -------------------------------------------------------------
        # Arm 3: Direct Spatial & Sequence Merging
        # -------------------------------------------------------------
        if bb == "cnn":
          mech_variants.append(("channel_concat_k1", _make_cond("channel_concat", k_max=1, k_train="fixed")))
          mech_variants.append(("channel_concat_k2", _make_cond("channel_concat", k_max=2, k_train="fixed")))
          mech_variants.append(("channel_concat_k4", _make_cond("channel_concat", k_max=4, k_train="fixed")))
          mech_variants.append(("channel_concat_uniform", _make_cond("channel_concat", k_max=4, k_train="uniform")))

        if bb == "vit":
          mech_variants.append(("token_concat_k1", _make_cond("token_concat", k_max=1, k_train="fixed")))
          mech_variants.append(("token_concat_k2", _make_cond("token_concat", k_max=2, k_train="fixed")))
          mech_variants.append(("token_concat_k4", _make_cond("token_concat", k_max=4, k_train="fixed")))
          mech_variants.append(("token_concat_resampled_k4", _make_cond("token_concat_resampled", embed_dim=emb_dim, k_max=4, k_train="fixed")))

        # -------------------------------------------------------------
        # Arm 4: Attention & Hypernetwork Paradigms
        # -------------------------------------------------------------
        if bb == "vit":
          mech_variants.append(("xattn_1d_k1", _make_cond("xattn", embed_dim=emb_dim, k_max=1, k_train="fixed")))
          mech_variants.append(("xattn_1d_k2", _make_cond("xattn", embed_dim=emb_dim, k_max=2, k_train="fixed")))
          mech_variants.append(("xattn_1d_k4", _make_cond("xattn", embed_dim=emb_dim, k_max=4, k_train="fixed")))
          mech_variants.append(("xattn_rope_k1", _make_cond("xattn_rope", embed_dim=emb_dim, k_max=1, k_train="fixed")))
          mech_variants.append(("xattn_rope_k2", _make_cond("xattn_rope", embed_dim=emb_dim, k_max=2, k_train="fixed")))
          mech_variants.append(("xattn_rope_k4", _make_cond("xattn_rope", embed_dim=emb_dim, k_max=4, k_train="fixed")))
          mech_variants.append(("hypernet_lora_r8", _make_cond("hypernet_lora", embed_dim=emb_dim, lora_rank=8, k_max=4, k_train="fixed")))

        if bb == "resnet":
          mech_variants.append(("hypernet_lora_r4", _make_cond("hypernet_lora", embed_dim=emb_dim, lora_rank=4, k_max=4, k_train="fixed")))
          mech_variants.append(("hypernet_lora_r8", _make_cond("hypernet_lora", embed_dim=emb_dim, lora_rank=8, k_max=4, k_train="fixed")))
          mech_variants.append(("hypernet_lora_r16", _make_cond("hypernet_lora", embed_dim=emb_dim, lora_rank=16, k_max=4, k_train="fixed")))
          mech_variants.append(("bn_adapt", _make_cond("bn_adapt", k_max=4, k_train="fixed")))

        if bb == "convnext":
          mech_variants.append(("hypernet_lora_r8", _make_cond("hypernet_lora", embed_dim=emb_dim, lora_rank=8, k_max=4, k_train="fixed")))

        if bb == "cnn":
          mech_variants.append(("bn_adapt", _make_cond("bn_adapt", k_max=4, k_train="fixed")))

        for arm_name, cond in mech_variants:
          jobs.append(
            ExperimentConfig(
              name=f"master_unified/{tag}/{bb}/{arm_name}/lr_{lr_tag}/seed{seed}",
              model=dataclasses.replace(base_model, conditioning=cond),
              data=data,
              train=train_cfg,
              optim=optim,
              eval=evaluation,
              tags=("master_unified", tag, bb, arm_name, f"lr_{lr_tag}", f"seed{seed}"),
            )
          )

  return jobs


def from_environment() -> list[ExperimentConfig]:
  """Build the sweep described by environment variables."""
  raw_res = os.environ.get("CSC_MASTER_RESOLUTION", "50")
  resolution = int(raw_res)

  raw_lrs = os.environ.get("CSC_MASTER_LRS", "3e-4,1e-3,3e-3")
  learning_rates = tuple(float(s.strip()) for s in raw_lrs.split(","))

  raw_seeds = os.environ.get("CSC_MASTER_SEEDS", "0,1,2,3,4")
  seeds = tuple(int(s.strip()) for s in raw_seeds.split(","))

  raw_steps = int(os.environ.get("CSC_MASTER_STEPS", "10000"))
  raw_data = os.environ.get("CSC_MASTER_DATA", "study500")

  raw_bb = os.environ.get("CSC_MASTER_BACKBONES")
  backbones = tuple(b.strip() for b in raw_bb.split(",")) if raw_bb else ORDER

  pack_root = os.environ.get("CSC_MASTER_PACKS", "data/packs/pairs") or None

  return build_master_unified_sweep(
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

