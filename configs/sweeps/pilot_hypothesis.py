"""Controlled sweep testing the adaptive-optics pilot conditioning hypothesis.

Compares five matched arms per architecture and seed on the 13-shard 50x50 basis-pilot dataset
(``configs/data/study50_pilots.py``):

1. ``plain``: Unconditioned baseline (``mechanism="none"``).
2. ``same_cn2_global``: Statistical channel conditioning with global pooling
   (``film`` / ``adaln_zero``, ``scope="same_cn2"``).
3. ``same_real_global``: Same-realization pilot conditioning with global pooling
   (``film`` / ``adaln_zero``, ``scope="same_realization"``).
4. ``same_cn2_spatial``: Statistical channel conditioning with spatial alignment
   (``channel_concat``, ``scope="same_cn2"``).
5. ``same_real_spatial``: Adaptive-optics pilot conditioning with spatial alignment
   (``channel_concat``, ``scope="same_realization"``).
"""

from __future__ import annotations

import dataclasses
import os

from _base import CONFIG_ROOT

from csc.configs.base import CosineSchedule, OptimConfig, TrainConfig
from csc.configs.data import AugmentConfig, DataConfig, NormaliseConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.loader import load_module
from csc.configs.model import ConditioningConfig, ModelConfig
from csc.models.backbones.cnn import CNNConfig
from csc.models.backbones.convnext import ConvNeXtConfig
from csc.models.backbones.fno import FNO2DConfig
from csc.models.backbones.funnel_vit import FunnelViTConfig
from csc.models.backbones.mixer import MixerConfig
from csc.models.backbones.modal_projection import ModalProjectionConfig
from csc.models.backbones.resnet import ResNetConfig
from csc.models.backbones.shufflenet import ShuffleNetV2Config
from csc.models.backbones.swin import SwinConfig
from csc.models.backbones.vit import ViTConfig
from csc.models.backbones.vmamba import VMambaConfig

K_MAX = 4
RESOLUTION = 50

_SCENARIO_VIEWS = {
  "all": ("train/all_cn2", "val/all_cn2", "test/all_cn2"),
  "extrap": ("train/cn2_extrap_holdout", "val/cn2_extrap_holdout", "test/cn2_extrap_only"),
  "interp": ("train/cn2_interp_holdout", "val/cn2_interp_holdout", "test/cn2_interp_only"),
}

GLOBAL_MECHANISMS = {
  "cnn": "film",
  "resnet": "film",
  "convnext": "film",
  "fno": "film",
  "shufflenet": "film",
  "mixer": "film",
  "modal_projection": "film",
  "vit": "adaln_zero",
  "swin": "adaln_zero",
  "funnel_vit": "adaln_zero",
  "vmamba": "adaln_zero",
}

BACKBONE_NUM_STAGES = {
  "cnn": 3,
  "resnet": 3,
  "convnext": 3,
  "fno": 4,
  "shufflenet": 4,
  "mixer": 6,
  "modal_projection": 1,
  "vit": 6,
  "swin": 2,
  "funnel_vit": 3,
  "vmamba": 4,
}

DEFAULT_BACKBONES = (
  "cnn",
  "resnet",
  "fno",
  "convnext",
  "shufflenet",
  "mixer",
  "vit",
  "swin",
  "funnel_vit",
  "vmamba",
)
DEFAULT_ARMS = (
  "plain",
  "same_cn2_global",
  "same_real_global",
  "same_cn2_spatial",
  "same_real_spatial",
)


def _build_backbone(name: str, resolution: int = RESOLUTION) -> ModelConfig:
  if name == "cnn":
    return CNNConfig(channels=(32, 64, 128), norm_groups=4, mlp_hidden=(128, 64), dropout=0.2)
  if name == "resnet":
    return ResNetConfig(
      channels=(64, 128, 256),
      blocks_per_stage=(2, 2, 2),
      stem_features=64,
      norm_groups=8,
      dropout=0.1,
    )
  if name == "convnext":
    return ConvNeXtConfig(
      channels=(48, 96, 192),
      blocks_per_stage=(2, 2, 4),
      stem_patch=2,
      dropout=0.1,
    )
  if name == "fno":
    return FNO2DConfig(
      modes_x=12,
      modes_y=12,
      width=64,
      depth=4,
      norm_groups=4,
      mlp_hidden=(128, 64),
      dropout=0.2,
    )
  if name == "shufflenet":
    return ShuffleNetV2Config(
      stem_features=24,
      stage_features=(48, 96, 192),
      final_features=256,
      blocks_per_stage=2,
      norm_groups=4,
      stem_stride=1,
      stem_pool=False,
      dropout=0.1,
    )
  if name == "mixer":
    return MixerConfig(
      resolution=resolution,
      patch_size=5,
      dim=192,
      depth=6,
      token_ratio=0.5,
      channel_ratio=4.0,
      dropout=0.1,
    )
  if name == "modal_projection":
    return ModalProjectionConfig(
      resolution=resolution,
      w0_pixels=3.0,
      hidden=(64, 32),
      whiten=True,
      learnable_basis=False,
      dropout=0.1,
    )
  if name == "vit":
    return ViTConfig(
      resolution=resolution,
      patch_size=5,
      dim=192,
      depth=6,
      num_heads=3,
      dropout=0.1,
    )
  if name == "swin":
    return SwinConfig(
      resolution=resolution,
      patch_size=5,
      window=5,
      dim=96,
      blocks_per_stage=(2, 4),
      num_heads=(3, 6),
      dropout=0.1,
    )
  if name == "funnel_vit":
    return FunnelViTConfig(
      resolution=resolution,
      patch_size=5,
      dim=192,
      blocks_per_stage=(2, 2, 2),
      num_heads=3,
      dropout=0.1,
    )
  if name == "vmamba":
    return VMambaConfig(
      resolution=resolution,
      patch_size=5,
      dim=64,
      d_state=16,
      depth=4,
      mlp_ratio=2.0,
      mlp_hidden=(128, 64),
      dropout=0.2,
    )
  raise ValueError(f"Unknown backbone {name!r}")


def _conditioning_for_arm(
  backbone: str,
  arm: str,
  k_train: str = "fixed",
  k_max: int = K_MAX,
  init_scale: float = 0.02,
) -> ConditioningConfig:
  if arm == "plain":
    return ConditioningConfig(mechanism="none")

  global_mech = GLOBAL_MECHANISMS[backbone]
  num_stages = BACKBONE_NUM_STAGES[backbone]
  if arm == "same_cn2_global":
    return ConditioningConfig(
      mechanism=global_mech,
      encoder="cnn_deepsets",
      scope="same_cn2",
      embed_dim=128,
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="index",
      num_modes=4,
      init_scale=init_scale,
    )
  if arm == "same_real_global":
    return ConditioningConfig(
      mechanism=global_mech,
      encoder="cnn_deepsets",
      scope="same_realization",
      embed_dim=128,
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="index",
      num_modes=4,
      init_scale=init_scale,
    )
  if arm == "same_real_global_first":
    return ConditioningConfig(
      mechanism=global_mech,
      encoder="cnn_deepsets",
      scope="same_realization",
      embed_dim=128,
      stages=(0,),
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="index",
      num_modes=4,
      init_scale=init_scale,
    )
  if arm == "same_real_global_mid":
    mid_idx = max(0, num_stages // 2) if num_stages > 2 else 0
    return ConditioningConfig(
      mechanism=global_mech,
      encoder="cnn_deepsets",
      scope="same_realization",
      embed_dim=128,
      stages=(mid_idx,),
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="index",
      num_modes=4,
      init_scale=init_scale,
    )
  if arm == "same_real_global_last":
    return ConditioningConfig(
      mechanism=global_mech,
      encoder="cnn_deepsets",
      scope="same_realization",
      embed_dim=128,
      stages=(-1,),
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="index",
      num_modes=4,
      init_scale=init_scale,
    )
  if arm == "same_real_global_lct":
    return ConditioningConfig(
      mechanism=global_mech,
      encoder="lct",
      scope="same_realization",
      embed_dim=128,
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="index",
      num_modes=4,
      init_scale=init_scale,
    )
  if arm == "same_real_global_fct":
    return ConditioningConfig(
      mechanism=global_mech,
      encoder="fct",
      scope="same_realization",
      embed_dim=128,
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="index",
      num_modes=4,
      init_scale=init_scale,
    )
  if arm == "same_real_global_mean":
    return ConditioningConfig(
      mechanism=global_mech,
      encoder="cnn_mean",
      scope="same_realization",
      embed_dim=128,
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="index",
      num_modes=4,
      init_scale=init_scale,
    )
  if arm == "same_real_film":
    return ConditioningConfig(
      mechanism="film",
      encoder="cnn_deepsets",
      scope="same_realization",
      embed_dim=128,
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="index",
      num_modes=4,
      init_scale=init_scale,
    )
  if arm == "same_real_adaln":
    return ConditioningConfig(
      mechanism="adaln",
      encoder="cnn_deepsets",
      scope="same_realization",
      embed_dim=128,
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="index",
      num_modes=4,
      init_scale=init_scale,
    )
  if arm == "same_cn2_spatial":
    return ConditioningConfig(
      mechanism="channel_concat",
      scope="same_cn2",
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="none",
      num_modes=4,
    )
  if arm == "same_real_spatial":
    return ConditioningConfig(
      mechanism="channel_concat",
      scope="same_realization",
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="none",
      num_modes=4,
    )
  if arm == "same_cn2_lora":
    return ConditioningConfig(
      mechanism="hypernet_lora",
      encoder="cnn_deepsets",
      scope="same_cn2",
      embed_dim=128,
      lora_rank=16,
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="index",
      num_modes=4,
      init_scale=init_scale,
    )
  if arm == "same_real_lora":
    return ConditioningConfig(
      mechanism="hypernet_lora",
      encoder="cnn_deepsets",
      scope="same_realization",
      embed_dim=128,
      lora_rank=16,
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="index",
      num_modes=4,
      init_scale=init_scale,
    )
  if arm == "same_cn2_xattn_rope":
    return ConditioningConfig(
      mechanism="xattn_rope",
      scope="same_cn2",
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="index",
      num_modes=4,
      init_scale=init_scale,
    )
  if arm == "same_real_xattn_rope":
    return ConditioningConfig(
      mechanism="xattn_rope",
      scope="same_realization",
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="index",
      num_modes=4,
      init_scale=init_scale,
    )
  if arm == "same_real_xattn":
    return ConditioningConfig(
      mechanism="xattn",
      scope="same_realization",
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="index",
      num_modes=4,
      init_scale=init_scale,
    )
  if arm == "same_real_token_concat":
    return ConditioningConfig(
      mechanism="token_concat",
      scope="same_realization",
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="index",
      num_modes=4,
      init_scale=init_scale,
    )
  if arm == "same_real_resampled":
    return ConditioningConfig(
      mechanism="token_concat_resampled",
      scope="same_realization",
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="index",
      num_modes=4,
      init_scale=init_scale,
    )
  if arm == "same_real_bn_adapt":
    return ConditioningConfig(
      mechanism="bn_adapt",
      scope="same_realization",
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="none",
      num_modes=4,
    )
  if arm == "oracle_cn2":
    return ConditioningConfig(
      mechanism="oracle_cn2",
      scope="same_realization",
      embed_dim=128,
      k_max=k_max,
      k_train=k_train,
      pilot_char_type="none",
      num_modes=4,
      init_scale=init_scale,
    )
  raise ValueError(f"Unknown arm {arm!r}")


def _resolve_warmstart_ckpt(warmstart_spec: str, backbone: str, seed: int) -> str | None:
  if not warmstart_spec:
    return None
  # Support either a single root dir or "cnn:path1,resnet:path2,..."
  root = warmstart_spec
  if ":" in warmstart_spec:
    mapping = {}
    for item in warmstart_spec.split(","):
      if ":" in item:
        k, v = item.split(":", 1)
        mapping[k.strip()] = v.strip()
    root = mapping.get(backbone, "")
  if not root:
    return None
  seed_dir = (CONFIG_ROOT.parent / root / backbone / "plain" / f"seed{seed}").resolve()
  direct = seed_dir / "checkpoints" / "best"
  if (direct / "state").exists():
    return str(direct)
  matches = sorted(seed_dir.glob("*/checkpoints/best/state"))
  if matches:
    return str(matches[-1].parent)
  return str(direct)


def get_sweep() -> list[ExperimentConfig]:
  scenario = os.environ.get("CSC_PILOT_SCENARIO", "all")
  norm_kind = os.environ.get("CSC_PILOT_NORM", "per_image_zscore")
  steps = int(os.environ.get("CSC_PILOT_STEPS", "2000"))
  k_train = os.environ.get("CSC_PILOT_K_TRAIN", "fixed")
  k_max = int(os.environ.get("CSC_PILOT_K_MAX", str(K_MAX)))
  init_scale = float(os.environ.get("CSC_PILOT_INIT_SCALE", "0.02"))
  warmstart_spec = os.environ.get("CSC_PILOT_WARMSTART_ROOT", "").strip()
  freeze_backbone = os.environ.get("CSC_PILOT_FREEZE_BACKBONE", "0").strip().lower() in (
    "1",
    "true",
    "yes",
  )
  seeds = tuple(int(s) for s in os.environ.get("CSC_PILOT_SEEDS", "0,1,2").split(","))
  backbones = tuple(
    os.environ.get("CSC_PILOT_BACKBONES", ",".join(DEFAULT_BACKBONES)).split(",")
  )
  arms = tuple(os.environ.get("CSC_PILOT_ARMS", ",".join(DEFAULT_ARMS)).split(","))

  module = load_module(CONFIG_ROOT / "data" / "study50_pilots.py")
  base_data: DataConfig = module.get_config()
  family = module.FAMILY
  train_view, val_view, extra_test = (f"{family}/{v}" for v in _SCENARIO_VIEWS[scenario])

  # Clean detector noise only (no random rotation/shift unless requested) so spatial pilot
  # alignment matches the physical single-camera optical setup.
  augment_mode = os.environ.get("CSC_PILOT_AUGMENT", "detector")
  if augment_mode == "none":
    augment = AugmentConfig()
  elif augment_mode == "detector":
    augment = AugmentConfig(shot_noise_photons=1e6, read_sigma=0.02)
  else:
    augment = base_data.augment

  data = dataclasses.replace(
    base_data,
    dataset=train_view,
    val_dataset=val_view,
    normalise=NormaliseConfig(kind=norm_kind),
    augment=augment,
    workers=int(os.environ.get("CSC_PILOT_WORKERS", "0")),
    prefetch=4,
  )

  test_datasets = (*module.PER_CN2_TEST, extra_test)
  evaluation = EvalConfig(datasets=test_datasets, save_predictions=False, bootstrap=200)
  peak_lr = float(os.environ.get("CSC_PILOT_LR", "1e-3"))
  warmup_steps = int(os.environ.get("CSC_PILOT_WARMUP", str(max(100, steps // 20))))
  optim = OptimConfig(
    name="adamw",
    weight_decay=1e-4,
    grad_clip_norm=1.0,
    schedule=CosineSchedule(
      peak=peak_lr,
      warmup_steps=warmup_steps,
      warmup_init_frac=1e-2,
      end_frac=0.01,
    ),
  )

  suffix = os.environ.get("CSC_PILOT_TAG_SUFFIX", "")
  pilot_subset_env = os.environ.get("CSC_PILOT_SUBSET", "").strip()
  pilot_subset = (
    tuple(int(x) for x in pilot_subset_env.split(",") if x.strip())
    if pilot_subset_env
    else None
  )
  tag = f"{scenario}_{norm_kind}{suffix}"
  jobs: list[ExperimentConfig] = []
  for seed in seeds:
    for backbone in backbones:
      base_model = _build_backbone(backbone, RESOLUTION)
      base_model.validate_for_input(RESOLUTION, RESOLUTION)
      pretrained_ckpt = _resolve_warmstart_ckpt(warmstart_spec, backbone, seed)
      for arm in arms:
        cond = _conditioning_for_arm(
          backbone, arm, k_train=k_train, k_max=k_max, init_scale=init_scale
        )
        if pilot_subset is not None and cond.enabled:
          cond = dataclasses.replace(cond, pilot_subset=pilot_subset)
        jobs.append(
          ExperimentConfig(
            name=f"pilot_study/{tag}/{backbone}/{arm}/seed{seed}",
            model=dataclasses.replace(base_model, conditioning=cond),
            data=data,
            train=TrainConfig(
              num_epochs=None,
              num_steps=steps,
              batch_size=64,
              seed=seed,
              log_every_steps=200,
              eval_every_steps=int(os.environ.get("CSC_PILOT_EVAL_EVERY", "500")),
              checkpoint_every_steps=steps,
              best_metric="val/accuracy",
              best_metric_mode="max",
              pretrained_checkpoint=pretrained_ckpt if arm != "plain" else None,
              freeze_backbone=freeze_backbone if arm != "plain" else False,
            ),
            optim=optim,
            eval=evaluation,
            tags=("pilot_study", tag, scenario, norm_kind, backbone, arm, f"seed{seed}"),
          )
        )
  return jobs
