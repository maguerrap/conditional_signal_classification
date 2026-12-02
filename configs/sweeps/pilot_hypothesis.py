"""Controlled sweep testing the adaptive-optics pilot conditioning hypothesis.

Compares five matched arms per architecture and seed on the 13-shard 50x50 anti-aliased
basis-pilot dataset (`study50_pilots_hrmix`, configured via ``configs/data/study50_pilots.py``):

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


#: Capacity control ("large" models, CSC_PILOT_SIZE=large): every backbone widened by ~2x,
#: i.e. roughly 4x the parameters, with depth, patching and resolution unchanged. Opt-in only;
#: the default ("base") configs -- and therefore the hashes of all existing runs -- are unchanged.
_LARGE_OVERRIDES = {
  "cnn": dict(channels=(64, 128, 256), mlp_hidden=(256, 128)),
  "resnet": dict(channels=(128, 256, 512), stem_features=128),
  "convnext": dict(channels=(96, 192, 384)),
  "shufflenet": dict(stem_features=48, stage_features=(96, 192, 384), final_features=512),
  "fno": dict(width=128, mlp_hidden=(256, 128)),
  "mixer": dict(dim=384),
  "vit": dict(dim=384, num_heads=6),
  "swin": dict(dim=192, num_heads=(6, 12)),
  "funnel_vit": dict(dim=384, num_heads=6),
  "vmamba": dict(dim=128, mlp_hidden=(256, 128)),
}


def _scale_backbone(cfg: ModelConfig, name: str, size: str) -> ModelConfig:
  if size == "base":
    return cfg
  if size != "large":
    raise ValueError(f"unknown CSC_PILOT_SIZE {size!r}; expected 'base' or 'large'")
  return dataclasses.replace(cfg, **_LARGE_OVERRIDES[name])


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
  if arm in ("same_real_token_concat", "same_real_token_concat_mid"):
    return ConditioningConfig(
      mechanism="token_concat" if arm == "same_real_token_concat" else "token_concat_mid",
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


def _get_single_sweep(env_overrides: dict[str, str] | None = None) -> list[ExperimentConfig]:
  env = dict(os.environ)
  if env_overrides:
    env.update(env_overrides)
  scenario = env.get("CSC_PILOT_SCENARIO", "all")
  norm_kind = env.get("CSC_PILOT_NORM", "per_image_zscore")
  steps = int(env.get("CSC_PILOT_STEPS", "2000"))
  k_train = env.get("CSC_PILOT_K_TRAIN", "fixed")
  k_max = int(env.get("CSC_PILOT_K_MAX", str(K_MAX)))
  init_scale = float(env.get("CSC_PILOT_INIT_SCALE", "0.02"))
  warmstart_spec = env.get("CSC_PILOT_WARMSTART_ROOT", "").strip()
  freeze_backbone = env.get("CSC_PILOT_FREEZE_BACKBONE", "0").strip().lower() in (
    "1",
    "true",
    "yes",
  )
  seeds = tuple(int(s) for s in env.get("CSC_PILOT_SEEDS", "0,1,2").split(","))
  backbones = tuple(
    env.get("CSC_PILOT_BACKBONES", ",".join(DEFAULT_BACKBONES)).split(",")
  )
  arms = tuple(env.get("CSC_PILOT_ARMS", ",".join(DEFAULT_ARMS)).split(","))

  module = load_module(CONFIG_ROOT / "data" / "study50_pilots.py")
  base_data: DataConfig = module.get_config()
  family = module.FAMILY
  train_view, val_view, extra_test = (f"{family}/{v}" for v in _SCENARIO_VIEWS[scenario])

  # Augmentation mode: "none" uses AugmentConfig() defaults (roll/shift + 1e6 shot + 0.02 read);
  # "detector" sets shot_noise_photons=1e6, read_sigma=0.02 while inheriting AugmentConfig's
  # default small camera-frame roll (±5°) and shift (±3 px). Photon-budget sweeps override this
  # below with roll_deg=(0, 0), shift_px=(0, 0), and eval_detector_noise=True.
  augment_mode = env.get("CSC_PILOT_AUGMENT", "detector")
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
    workers=int(env.get("CSC_PILOT_WORKERS", "0")),
    prefetch=4,
  )

  test_datasets = (*module.PER_CN2_TEST, extra_test)
  evaluation = EvalConfig(datasets=test_datasets, save_predictions=False, bootstrap=200)
  lr_env = env.get("CSC_PILOT_LR", "1e-3").strip()
  best_lrs: dict[str, str] = {}
  if lr_env.lower() in ("best", "best_e8clean"):
    import json

    best_lrs_json = CONFIG_ROOT / "sweeps" / "best_lrs.json"
    best_lrs = {str(k): str(v) for k, v in json.loads(best_lrs_json.read_text()).items()}

  warmup_steps = int(env.get("CSC_PILOT_WARMUP", str(max(100, steps // 20))))

  def _make_optim(backbone: str, arm: str) -> OptimConfig:
    if lr_env.lower() in ("best", "best_e8clean"):
      key = f"{backbone}/{arm}"
      if key not in best_lrs:
        raise KeyError(f"Missing best LR in best_lrs.json for {key!r}")
      if lr_env.lower() == "best_e8clean" and backbone == "vmamba":
        peak_lr = 1e-3
      else:
        peak_lr = float(best_lrs[key])
    else:
      peak_lr = float(lr_env)
    return OptimConfig(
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

  suffix = env.get("CSC_PILOT_TAG_SUFFIX", "")
  photons_env = env.get("CSC_PILOT_PHOTONS", "").strip()
  equal_photons = env.get("CSC_PILOT_EQUAL_PHOTONS", "0").strip().lower() in (
    "1",
    "true",
    "yes",
  )
  read_sigma = float(env.get("CSC_PILOT_READ_SIGMA", "0.02"))
  pilot_subset_env = env.get("CSC_PILOT_SUBSET", "").strip()
  pilot_subsets_multi = env.get("CSC_PILOT_SUBSETS", "").strip()
  if pilot_subsets_multi:
    subset_specs: list[tuple[str, tuple[int, ...] | None]] = [
      (f"_p{int(p.strip())}", (int(p.strip()),))
      for p in pilot_subsets_multi.split(",")
      if p.strip()
    ]
  else:
    pilot_subset = (
      tuple(int(x) for x in pilot_subset_env.split(",") if x.strip())
      if pilot_subset_env
      else None
    )
    subset_specs = [("", pilot_subset)]

  jobs: list[ExperimentConfig] = []
  for sub_sfx, cur_subset in subset_specs:
    tag = f"{scenario}_{norm_kind}{suffix}{sub_sfx}"
    for seed in seeds:
      for backbone in backbones:
        base_model = _scale_backbone(
          _build_backbone(backbone, RESOLUTION), backbone, env.get("CSC_PILOT_SIZE", "base")
        )
        base_model.validate_for_input(RESOLUTION, RESOLUTION)
        pretrained_ckpt = _resolve_warmstart_ckpt(warmstart_spec, backbone, seed)
        for arm in arms:
          cond = _conditioning_for_arm(
            backbone, arm, k_train=k_train, k_max=k_max, init_scale=init_scale
          )
          if cur_subset is not None and cond.enabled:
            cond = dataclasses.replace(cond, pilot_subset=cur_subset)
          if photons_env:
            base_photons = float(photons_env)
            eff_photons = (
              base_photons / (1.0 + k_max) if (equal_photons and cond.enabled) else base_photons
            )
            cur_data = dataclasses.replace(
              data,
              eval_detector_noise=True,
              augment=AugmentConfig(
                roll_deg=(0.0, 0.0),
                rotate_deg=None,
                shift_px=(0.0, 0.0),
                crop_frac=None,
                shot_noise_photons=eff_photons,
                read_sigma=read_sigma,
              ),
            )
          else:
            cur_data = data
          jobs.append(
            ExperimentConfig(
              name=f"pilot_study/{tag}/{backbone}/{arm}/seed{seed}",
              model=dataclasses.replace(base_model, conditioning=cond),
              data=cur_data,
              train=TrainConfig(
                num_epochs=None,
                num_steps=steps,
                batch_size=64,
                seed=seed,
                log_every_steps=200,
                eval_every_steps=int(env.get("CSC_PILOT_EVAL_EVERY", "500")),
                checkpoint_every_steps=steps,
                best_metric="val/accuracy",
                best_metric_mode="max",
                pretrained_checkpoint=pretrained_ckpt if arm != "plain" else None,
                freeze_backbone=freeze_backbone if arm != "plain" else False,
              ),
              optim=_make_optim(backbone, arm),
              eval=evaluation,
              tags=("pilot_study", tag, scenario, norm_kind, backbone, arm, f"seed{seed}"),
            )
          )
  return jobs


def get_sweep() -> list[ExperimentConfig]:
  multi = os.environ.get("CSC_PILOT_MULTI_QUEUE", "").strip().lower()
  bb10 = ",".join(DEFAULT_BACKBONES)
  bb4 = "resnet,vit,fno,vmamba"
  base_10k = {
    "CSC_PILOT_STEPS": "10000",
    "CSC_PILOT_WARMUP": "500",
    "CSC_PILOT_SEEDS": "0,1,2,3,4",
  }
  if multi == "hrmix_all":
    blocks: list[dict[str, str]] = [
      # E2a: Fixed-K in {1, 2, 3} across all 10 backbones x 2 arms
      *(
        {
          **base_10k,
          "CSC_PILOT_SCENARIO": "all",
          "CSC_PILOT_K_MAX": str(k),
          "CSC_PILOT_K_TRAIN": "fixed",
          "CSC_PILOT_LR": "best",
          "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_kfix{k}",
          "CSC_PILOT_BACKBONES": bb10,
          "CSC_PILOT_ARMS": "same_real_spatial,same_real_global",
          "CSC_PILOT_SUBSET": "",
          "CSC_PILOT_SUBSETS": "",
        }
        for k in (1, 2, 3)
      ),
      # E2b: Variable-K (k_train=uniform) across all 10 backbones x 2 arms
      {
        **base_10k,
        "CSC_PILOT_SCENARIO": "all",
        "CSC_PILOT_K_MAX": "4",
        "CSC_PILOT_K_TRAIN": "uniform",
        "CSC_PILOT_LR": "best",
        "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_kuni",
        "CSC_PILOT_BACKBONES": bb10,
        "CSC_PILOT_ARMS": "same_real_spatial,same_real_global",
        "CSC_PILOT_SUBSET": "",
        "CSC_PILOT_SUBSETS": "",
      },
      # E2c: Single-pilot identity (K=1, p in 0,1,2,3) across 4 backbones x 2 arms
      {
        **base_10k,
        "CSC_PILOT_SCENARIO": "all",
        "CSC_PILOT_K_MAX": "1",
        "CSC_PILOT_K_TRAIN": "fixed",
        "CSC_PILOT_LR": "best",
        "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_k1",
        "CSC_PILOT_BACKBONES": bb4,
        "CSC_PILOT_ARMS": "same_real_spatial,same_real_global",
        "CSC_PILOT_SUBSET": "",
        "CSC_PILOT_SUBSETS": "0,1,2,3",
      },
      # E3a: Extrapolation to unseen strong turbulence at lr=1e-3 (5 arms x 10 backbones)
      {
        **base_10k,
        "CSC_PILOT_SCENARIO": "extrap",
        "CSC_PILOT_K_MAX": "4",
        "CSC_PILOT_K_TRAIN": "fixed",
        "CSC_PILOT_LR": "1e-3",
        "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_lr1e-3",
        "CSC_PILOT_BACKBONES": bb10,
        "CSC_PILOT_ARMS": "plain,same_cn2_global,same_cn2_spatial,same_real_global,same_real_spatial",
        "CSC_PILOT_SUBSET": "",
        "CSC_PILOT_SUBSETS": "",
      },
      # E3b: Extrapolation to unseen strong turbulence at best-LR (plain & same_real_spatial)
      {
        **base_10k,
        "CSC_PILOT_SCENARIO": "extrap",
        "CSC_PILOT_K_MAX": "4",
        "CSC_PILOT_K_TRAIN": "fixed",
        "CSC_PILOT_LR": "best",
        "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_bestlr",
        "CSC_PILOT_BACKBONES": bb10,
        "CSC_PILOT_ARMS": "plain,same_real_spatial",
        "CSC_PILOT_SUBSET": "",
        "CSC_PILOT_SUBSETS": "",
      },
    ]
    out: list[ExperimentConfig] = []
    for b in blocks:
      out.extend(_get_single_sweep(b))
    return out

  if multi == "e4_hrmix":
    base_20k = {
      "CSC_PILOT_STEPS": "20000",
      "CSC_PILOT_WARMUP": "1000",
      "CSC_PILOT_SEEDS": "0,1,2,3,4",
      "CSC_PILOT_SCENARIO": "all",
      "CSC_PILOT_K_MAX": "4",
      "CSC_PILOT_K_TRAIN": "fixed",
      "CSC_PILOT_BACKBONES": bb10,
      "CSC_PILOT_ARMS": "plain",
      "CSC_PILOT_SUBSET": "",
      "CSC_PILOT_SUBSETS": "",
    }
    base_warm = {
      **base_10k,
      "CSC_PILOT_SCENARIO": "all",
      "CSC_PILOT_K_MAX": "4",
      "CSC_PILOT_K_TRAIN": "fixed",
      "CSC_PILOT_LR": "1e-3",
      "CSC_PILOT_WARMSTART_ROOT": "runs/pilot_study/all_per_image_zscore_10k_hrmix",
      "CSC_PILOT_BACKBONES": bb10,
      "CSC_PILOT_ARMS": "same_real_global,same_real_spatial",
      "CSC_PILOT_SUBSET": "",
      "CSC_PILOT_SUBSETS": "",
    }
    return [
      *_get_single_sweep({**base_20k, "CSC_PILOT_LR": "best", "CSC_PILOT_TAG_SUFFIX": "_20k_hrmix_bestlr"}),
      *_get_single_sweep({
        **base_warm,
        "CSC_PILOT_FREEZE_BACKBONE": "1",
        "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_warm_frozen",
      }),
      *_get_single_sweep({
        **base_warm,
        "CSC_PILOT_FREEZE_BACKBONE": "0",
        "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_warm_finetune",
      }),
    ]

  if multi == "e8_all":
    photon_levels = ("1e2", "3e2", "1e3", "3e3", "1e4")
    e8_blocks: list[dict[str, str]] = [
      # Priority 1: plain + same_real_spatial (per-frame & equal-total-photon) across 4 backbones
      *(
        {
          **base_10k,
          "CSC_PILOT_SCENARIO": "all",
          "CSC_PILOT_K_MAX": "4",
          "CSC_PILOT_K_TRAIN": "fixed",
          "CSC_PILOT_LR": "best",
          "CSC_PILOT_PHOTONS": p,
          "CSC_PILOT_EQUAL_PHOTONS": "0",
          "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_phot{p}",
          "CSC_PILOT_BACKBONES": bb4,
          "CSC_PILOT_ARMS": "plain,same_real_spatial",
          "CSC_PILOT_SUBSET": "",
          "CSC_PILOT_SUBSETS": "",
        }
        for p in photon_levels
      ),
      *(
        {
          **base_10k,
          "CSC_PILOT_SCENARIO": "all",
          "CSC_PILOT_K_MAX": "4",
          "CSC_PILOT_K_TRAIN": "fixed",
          "CSC_PILOT_LR": "best",
          "CSC_PILOT_PHOTONS": p,
          "CSC_PILOT_EQUAL_PHOTONS": "1",
          "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_eqphot{p}",
          "CSC_PILOT_BACKBONES": bb4,
          "CSC_PILOT_ARMS": "same_real_spatial",
          "CSC_PILOT_SUBSET": "",
          "CSC_PILOT_SUBSETS": "",
        }
        for p in photon_levels
      ),
      # Priority 2: same_real_global (per-frame & equal-total-photon) across 4 backbones
      *(
        {
          **base_10k,
          "CSC_PILOT_SCENARIO": "all",
          "CSC_PILOT_K_MAX": "4",
          "CSC_PILOT_K_TRAIN": "fixed",
          "CSC_PILOT_LR": "best",
          "CSC_PILOT_PHOTONS": p,
          "CSC_PILOT_EQUAL_PHOTONS": "0",
          "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_phot{p}",
          "CSC_PILOT_BACKBONES": bb4,
          "CSC_PILOT_ARMS": "same_real_global",
          "CSC_PILOT_SUBSET": "",
          "CSC_PILOT_SUBSETS": "",
        }
        for p in photon_levels
      ),
      *(
        {
          **base_10k,
          "CSC_PILOT_SCENARIO": "all",
          "CSC_PILOT_K_MAX": "4",
          "CSC_PILOT_K_TRAIN": "fixed",
          "CSC_PILOT_LR": "best",
          "CSC_PILOT_PHOTONS": p,
          "CSC_PILOT_EQUAL_PHOTONS": "1",
          "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_eqphot{p}",
          "CSC_PILOT_BACKBONES": bb4,
          "CSC_PILOT_ARMS": "same_real_global",
          "CSC_PILOT_SUBSET": "",
          "CSC_PILOT_SUBSETS": "",
        }
        for p in photon_levels
      ),
    ]
    out_e8: list[ExperimentConfig] = []
    for b in e8_blocks:
      out_e8.extend(_get_single_sweep(b))
    return out_e8

  if multi == "e8_clean":
    # Clean, protocol-matched, shortcut-free photon-budget sweep (pure Poisson shot noise,
    # read_sigma=0.0, roll=0, shift=0, eval_detector_noise=True across ALL photon levels
    # including a protocol-matched 1e6 anchor; VMamba LR=1e-3 to prevent low-photon collapse).
    photon_levels_low = ("1e2", "3e2", "1e3", "3e3", "1e4")
    e8c_base = {
      **base_10k,
      "CSC_PILOT_SCENARIO": "all",
      "CSC_PILOT_K_MAX": "4",
      "CSC_PILOT_K_TRAIN": "fixed",
      "CSC_PILOT_LR": "best_e8clean",
      "CSC_PILOT_READ_SIGMA": "0.0",
      "CSC_PILOT_BACKBONES": bb4,
      "CSC_PILOT_SUBSET": "",
      "CSC_PILOT_SUBSETS": "",
    }
    e8c_blocks: list[dict[str, str]] = [
      # 1. Protocol-matched 1e6 anchor (plain, same_real_spatial, same_real_global + eqphot1e6)
      {
        **e8c_base,
        "CSC_PILOT_PHOTONS": "1e6",
        "CSC_PILOT_EQUAL_PHOTONS": "0",
        "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_e8clean_phot1e6",
        "CSC_PILOT_ARMS": "plain,same_real_spatial,same_real_global",
      },
      {
        **e8c_base,
        "CSC_PILOT_PHOTONS": "1e6",
        "CSC_PILOT_EQUAL_PHOTONS": "1",
        "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_e8clean_eqphot1e6",
        "CSC_PILOT_ARMS": "same_real_spatial",
      },
      # 2. Lower photon budgets: plain + same_real_spatial (per-frame)
      *(
        {
          **e8c_base,
          "CSC_PILOT_PHOTONS": p,
          "CSC_PILOT_EQUAL_PHOTONS": "0",
          "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_e8clean_phot{p}",
          "CSC_PILOT_ARMS": "plain,same_real_spatial",
        }
        for p in photon_levels_low
      ),
      # 3. Lower photon budgets: same_real_spatial (equal-total P/5)
      *(
        {
          **e8c_base,
          "CSC_PILOT_PHOTONS": p,
          "CSC_PILOT_EQUAL_PHOTONS": "1",
          "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_e8clean_eqphot{p}",
          "CSC_PILOT_ARMS": "same_real_spatial",
        }
        for p in photon_levels_low
      ),
    ]
    out_e8c: list[ExperimentConfig] = []
    for b in e8c_blocks:
      out_e8c.extend(_get_single_sweep(b))
    return out_e8c

  if multi == "hrmix_lrsweep":
    # Full 6-LR validation sweep directly on `study50_pilots_hrmix` (seed=0) for all 30
    # (backbone, arm) pairs, skipping the 1 LR per pair already trained in `10k_hrmix`.
    import json

    best_lrs_json = CONFIG_ROOT / "sweeps" / "best_lrs.json"
    existing_lrs = {str(k): float(v) for k, v in json.loads(best_lrs_json.read_text()).items()}
    lr_grid = ("1e-4", "3e-4", "1e-3", "3e-3", "5e-3", "1e-2")
    core_arms = ("plain", "same_real_global", "same_real_spatial")
    out_lr: list[ExperimentConfig] = []
    for bb in DEFAULT_BACKBONES:
      for arm in core_arms:
        cur = existing_lrs.get(f"{bb}/{arm}")
        for lr_str in lr_grid:
          if cur is not None and abs(float(lr_str) - cur) < 1e-12:
            continue
          out_lr.extend(
            _get_single_sweep(
              {
                "CSC_PILOT_STEPS": "10000",
                "CSC_PILOT_WARMUP": "500",
                "CSC_PILOT_SEEDS": "0",
                "CSC_PILOT_SCENARIO": "all",
                "CSC_PILOT_K_MAX": "4",
                "CSC_PILOT_K_TRAIN": "fixed",
                "CSC_PILOT_LR": lr_str,
                "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_lrsweep_lr{lr_str}",
                "CSC_PILOT_BACKBONES": bb,
                "CSC_PILOT_ARMS": arm,
                "CSC_PILOT_SUBSET": "",
                "CSC_PILOT_SUBSETS": "",
              }
            )
          )
    return out_lr

  if multi in ("hrmix_rerun_core", "hrmix_rerun_downstream"):
    # Packed mega-queues for Option 3 targeted re-runs (zero idle drain between small sweeps).
    import json

    sweep_json = CONFIG_ROOT.parent / "optics_letters" / "figures" / "hrmix_lr_sweep.json"
    changed = json.loads(sweep_json.read_text())["changed"]
    changed_plain = [c for c in changed if c["arm"] == "plain"]
    changed_spatial = [c for c in changed if c["arm"] == "same_real_spatial"]
    changed_global = [c for c in changed if c["arm"] == "same_real_global"]
    lr_grid = ("1e-4", "3e-4", "1e-3", "3e-3", "5e-3", "1e-2")
    bb4_set = {"resnet", "vit", "fno", "vmamba"}
    e8_bestlr_set = {"resnet", "vit", "fno"}

    base_rerun = {
      "CSC_PILOT_STEPS": "10000",
      "CSC_PILOT_WARMUP": "500",
      "CSC_PILOT_SEEDS": "0,1,2,3,4",
      "CSC_PILOT_SCENARIO": "all",
      "CSC_PILOT_K_MAX": "4",
      "CSC_PILOT_K_TRAIN": "fixed",
      "CSC_PILOT_LR": "best",
      "CSC_PILOT_SUBSET": "",
      "CSC_PILOT_SUBSETS": "",
      "CSC_PILOT_PHOTONS": "",
      "CSC_PILOT_EQUAL_PHOTONS": "0",
      "CSC_PILOT_READ_SIGMA": "0.02",
      "CSC_PILOT_WARMSTART_ROOT": "",
      "CSC_PILOT_FREEZE_BACKBONE": "0",
      "CSC_PILOT_SIZE": "base",
    }

    blocks: list[dict[str, str]] = []
    if multi == "hrmix_rerun_core":
      for arm_name, subset in (
        ("plain", changed_plain),
        ("same_real_global", changed_global),
        ("same_real_spatial", changed_spatial),
      ):
        if subset:
          blocks.append(
            {
              **base_rerun,
              "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix",
              "CSC_PILOT_BACKBONES": ",".join(c["backbone"] for c in subset),
              "CSC_PILOT_ARMS": arm_name,
            }
          )
    else:
      # Downstream hrmix-manifest sweeps packed into one continuous 48-slot queue
      if changed_plain:
        bbs_p = ",".join(c["backbone"] for c in changed_plain)
        blocks.append(
          {
            **base_rerun,
            "CSC_PILOT_STEPS": "20000",
            "CSC_PILOT_WARMUP": "1000",
            "CSC_PILOT_TAG_SUFFIX": "_20k_hrmix_bestlr",
            "CSC_PILOT_BACKBONES": bbs_p,
            "CSC_PILOT_ARMS": "plain",
          }
        )
        for freeze, tag_sfx in (("1", "_10k_hrmix_warm_frozen"), ("0", "_10k_hrmix_warm_finetune")):
          blocks.append(
            {
              **base_rerun,
              "CSC_PILOT_LR": "1e-3",
              "CSC_PILOT_WARMSTART_ROOT": "runs/pilot_study/all_per_image_zscore_10k_hrmix",
              "CSC_PILOT_FREEZE_BACKBONE": freeze,
              "CSC_PILOT_TAG_SUFFIX": tag_sfx,
              "CSC_PILOT_BACKBONES": bbs_p,
              "CSC_PILOT_ARMS": "same_real_global,same_real_spatial",
            }
          )
        blocks.append(
          {
            **base_rerun,
            "CSC_PILOT_SCENARIO": "extrap",
            "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_bestlr",
            "CSC_PILOT_BACKBONES": bbs_p,
            "CSC_PILOT_ARMS": "plain",
          }
        )
        runs_root = CONFIG_ROOT.parent / "runs" / "pilot_study"
        for c in changed_plain:
          bb = c["backbone"]
          idx = lr_grid.index(c["new_lr"])
          for lr_n in lr_grid[max(0, idx - 1) : min(len(lr_grid), idx + 2)]:
            d = runs_root / f"all_per_image_zscore_10k_hrmix_large_lr{lr_n}" / bb / "plain"
            n_done = len(list(d.glob("seed*/*/DONE"))) if d.exists() else 0
            if n_done < 5:
              blocks.append(
                {
                  **base_rerun,
                  "CSC_PILOT_SIZE": "large",
                  "CSC_PILOT_LR": lr_n,
                  "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_large_lr{lr_n}",
                  "CSC_PILOT_BACKBONES": bb,
                  "CSC_PILOT_ARMS": "plain",
                }
              )

      for arm_name, subset in (
        ("same_real_global", changed_global),
        ("same_real_spatial", changed_spatial),
      ):
        if not subset:
          continue
        bbs = ",".join(c["backbone"] for c in subset)
        for k in (1, 2, 3):
          blocks.append(
            {
              **base_rerun,
              "CSC_PILOT_K_MAX": str(k),
              "CSC_PILOT_K_TRAIN": "fixed",
              "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_kfix{k}",
              "CSC_PILOT_BACKBONES": bbs,
              "CSC_PILOT_ARMS": arm_name,
            }
          )
        blocks.append(
          {
            **base_rerun,
            "CSC_PILOT_K_MAX": "4",
            "CSC_PILOT_K_TRAIN": "uniform",
            "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_kuni",
            "CSC_PILOT_BACKBONES": bbs,
            "CSC_PILOT_ARMS": arm_name,
          }
        )
        bbs4 = ",".join(c["backbone"] for c in subset if c["backbone"] in bb4_set)
        if bbs4:
          blocks.append(
            {
              **base_rerun,
              "CSC_PILOT_K_MAX": "1",
              "CSC_PILOT_K_TRAIN": "fixed",
              "CSC_PILOT_SUBSETS": "0,1,2,3",
              "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_k1",
              "CSC_PILOT_BACKBONES": bbs4,
              "CSC_PILOT_ARMS": arm_name,
            }
          )
        if arm_name == "same_real_spatial":
          blocks.append(
            {
              **base_rerun,
              "CSC_PILOT_SCENARIO": "extrap",
              "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_bestlr",
              "CSC_PILOT_BACKBONES": bbs,
              "CSC_PILOT_ARMS": "same_real_spatial",
            }
          )

      # Include clean E8 for any changed resnet/vit/fno arms (--resume skips untouched cells)
      e8_changed = [c for c in changed if c["backbone"] in e8_bestlr_set]
      if e8_changed:
        photon_levels_low = ("1e2", "3e2", "1e3", "3e3", "1e4")
        e8c_base = {
          **base_rerun,
          "CSC_PILOT_LR": "best_e8clean",
          "CSC_PILOT_READ_SIGMA": "0.0",
          "CSC_PILOT_BACKBONES": bb4,
        }
        blocks.extend(
          [
            {
              **e8c_base,
              "CSC_PILOT_PHOTONS": "1e6",
              "CSC_PILOT_EQUAL_PHOTONS": "0",
              "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_e8clean_phot1e6",
              "CSC_PILOT_ARMS": "plain,same_real_spatial,same_real_global",
            },
            {
              **e8c_base,
              "CSC_PILOT_PHOTONS": "1e6",
              "CSC_PILOT_EQUAL_PHOTONS": "1",
              "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_e8clean_eqphot1e6",
              "CSC_PILOT_ARMS": "same_real_spatial",
            },
            *(
              {
                **e8c_base,
                "CSC_PILOT_PHOTONS": p,
                "CSC_PILOT_EQUAL_PHOTONS": "0",
                "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_e8clean_phot{p}",
                "CSC_PILOT_ARMS": "plain,same_real_spatial",
              }
              for p in photon_levels_low
            ),
            *(
              {
                **e8c_base,
                "CSC_PILOT_PHOTONS": p,
                "CSC_PILOT_EQUAL_PHOTONS": "1",
                "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_e8clean_eqphot{p}",
                "CSC_PILOT_ARMS": "same_real_spatial",
              }
              for p in photon_levels_low
            ),
          ]
        )

    out_rerun: list[ExperimentConfig] = []
    for b in blocks:
      out_rerun.extend(_get_single_sweep(b))
    return out_rerun

  if multi == "hrmix_lrsweep_full":
    # Fresh 6-LR validation sweep (all 180 runs: 10 backbones x 3 core arms x 6 LRs, seed=0).
    lr_grid = ("1e-4", "3e-4", "1e-3", "3e-3", "5e-3", "1e-2")
    core_arms = ("plain", "same_real_global", "same_real_spatial")
    out_full_lr: list[ExperimentConfig] = []
    for bb in DEFAULT_BACKBONES:
      for arm in core_arms:
        for lr_str in lr_grid:
          out_full_lr.extend(
            _get_single_sweep(
              {
                "CSC_PILOT_STEPS": "10000",
                "CSC_PILOT_WARMUP": "500",
                "CSC_PILOT_SEEDS": "0",
                "CSC_PILOT_SCENARIO": "all",
                "CSC_PILOT_K_MAX": "4",
                "CSC_PILOT_K_TRAIN": "fixed",
                "CSC_PILOT_LR": lr_str,
                "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_lrsweep_lr{lr_str}",
                "CSC_PILOT_BACKBONES": bb,
                "CSC_PILOT_ARMS": arm,
                "CSC_PILOT_SUBSET": "",
                "CSC_PILOT_SUBSETS": "",
              }
            )
          )
    return out_full_lr

  if multi == "hrmix_core_all":
    # Wave 1: all 150 core 10k runs (10 backbones x 3 core arms x 5 seeds at best_lrs.json).
    return _get_single_sweep(
      {
        "CSC_PILOT_STEPS": "10000",
        "CSC_PILOT_WARMUP": "500",
        "CSC_PILOT_SEEDS": "0,1,2,3,4",
        "CSC_PILOT_SCENARIO": "all",
        "CSC_PILOT_K_MAX": "4",
        "CSC_PILOT_K_TRAIN": "fixed",
        "CSC_PILOT_LR": "best",
        "CSC_PILOT_SIZE": "base",
        "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix",
        "CSC_PILOT_BACKBONES": ",".join(DEFAULT_BACKBONES),
        "CSC_PILOT_ARMS": "plain,same_real_global,same_real_spatial",
        "CSC_PILOT_SUBSET": "",
        "CSC_PILOT_SUBSETS": "",
      }
    )

  if multi == "hrmix_appendix_all":
    # Waves 2, 3, 4, 5, 6, 8 packed into ONE continuous 48-slot mega-queue (requires Wave 1 plain ckpts).
    import json

    best_lrs = {
      str(k): str(v) for k, v in json.loads((CONFIG_ROOT / "sweeps" / "best_lrs.json").read_text()).items()
    }
    lr_grid = ("1e-4", "3e-4", "1e-3", "3e-3", "5e-3", "1e-2")
    all_bbs = ",".join(DEFAULT_BACKBONES)
    base_app = {
      "CSC_PILOT_STEPS": "10000",
      "CSC_PILOT_WARMUP": "500",
      "CSC_PILOT_SEEDS": "0,1,2,3,4",
      "CSC_PILOT_SCENARIO": "all",
      "CSC_PILOT_K_MAX": "4",
      "CSC_PILOT_K_TRAIN": "fixed",
      "CSC_PILOT_LR": "best",
      "CSC_PILOT_SUBSET": "",
      "CSC_PILOT_SUBSETS": "",
      "CSC_PILOT_PHOTONS": "",
      "CSC_PILOT_EQUAL_PHOTONS": "0",
      "CSC_PILOT_READ_SIGMA": "0.02",
      "CSC_PILOT_WARMSTART_ROOT": "",
      "CSC_PILOT_FREEZE_BACKBONE": "0",
      "CSC_PILOT_SIZE": "base",
    }
    blocks_app: list[dict[str, str]] = [
      # Wave 2: 20k plain + warm_frozen + warm_finetune (250 runs)
      {
        **base_app,
        "CSC_PILOT_STEPS": "20000",
        "CSC_PILOT_WARMUP": "1000",
        "CSC_PILOT_TAG_SUFFIX": "_20k_hrmix_bestlr",
        "CSC_PILOT_BACKBONES": all_bbs,
        "CSC_PILOT_ARMS": "plain",
      },
      {
        **base_app,
        "CSC_PILOT_LR": "1e-3",
        "CSC_PILOT_WARMSTART_ROOT": "runs/pilot_study/all_per_image_zscore_10k_hrmix",
        "CSC_PILOT_FREEZE_BACKBONE": "1",
        "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_warm_frozen",
        "CSC_PILOT_BACKBONES": all_bbs,
        "CSC_PILOT_ARMS": "same_real_global,same_real_spatial",
      },
      {
        **base_app,
        "CSC_PILOT_LR": "1e-3",
        "CSC_PILOT_WARMSTART_ROOT": "runs/pilot_study/all_per_image_zscore_10k_hrmix",
        "CSC_PILOT_FREEZE_BACKBONE": "0",
        "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_warm_finetune",
        "CSC_PILOT_BACKBONES": all_bbs,
        "CSC_PILOT_ARMS": "same_real_global,same_real_spatial",
      },
    ]
    # Wave 3: Capacity control (width-doubled plain at base LR + adjacent grid neighbors)
    for bb in DEFAULT_BACKBONES:
      idx = lr_grid.index(best_lrs[f"{bb}/plain"])
      for lr_n in lr_grid[max(0, idx - 1) : min(len(lr_grid), idx + 2)]:
        blocks_app.append(
          {
            **base_app,
            "CSC_PILOT_SIZE": "large",
            "CSC_PILOT_LR": lr_n,
            "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_large_lr{lr_n}",
            "CSC_PILOT_BACKBONES": bb,
            "CSC_PILOT_ARMS": "plain",
          }
        )
    # Wave 4: E2 K-scaling (kfix1,2,3 + kuni + k1_p0..3 = 560 runs)
    for k in (1, 2, 3):
      blocks_app.append(
        {
          **base_app,
          "CSC_PILOT_K_MAX": str(k),
          "CSC_PILOT_K_TRAIN": "fixed",
          "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_kfix{k}",
          "CSC_PILOT_BACKBONES": all_bbs,
          "CSC_PILOT_ARMS": "same_real_global,same_real_spatial",
        }
      )
    blocks_app.extend(
      [
        {
          **base_app,
          "CSC_PILOT_K_MAX": "4",
          "CSC_PILOT_K_TRAIN": "uniform",
          "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_kuni",
          "CSC_PILOT_BACKBONES": all_bbs,
          "CSC_PILOT_ARMS": "same_real_global,same_real_spatial",
        },
        {
          **base_app,
          "CSC_PILOT_K_MAX": "1",
          "CSC_PILOT_K_TRAIN": "fixed",
          "CSC_PILOT_SUBSETS": "0,1,2,3",
          "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_k1",
          "CSC_PILOT_BACKBONES": bb4,
          "CSC_PILOT_ARMS": "same_real_global,same_real_spatial",
        },
        # Wave 5: E3 OOD Extrapolation (lr1e-3 all 5 arms + bestlr plain & spatial = 350 runs)
        {
          **base_app,
          "CSC_PILOT_SCENARIO": "extrap",
          "CSC_PILOT_LR": "1e-3",
          "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_lr1e-3",
          "CSC_PILOT_BACKBONES": all_bbs,
          "CSC_PILOT_ARMS": ",".join(DEFAULT_ARMS),
        },
        {
          **base_app,
          "CSC_PILOT_SCENARIO": "extrap",
          "CSC_PILOT_LR": "best",
          "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_bestlr",
          "CSC_PILOT_BACKBONES": all_bbs,
          "CSC_PILOT_ARMS": "plain,same_real_spatial",
        },
      ]
    )
    # Wave 6: E11 Token Concatenation (6 LRs x 5 seeds = 150 runs)
    for lr_str in lr_grid:
      blocks_app.append(
        {
          **base_app,
          "CSC_PILOT_LR": lr_str,
          "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_tok_lr{lr_str}",
          "CSC_PILOT_BACKBONES": "vit,funnel_vit,swin,vmamba",
          "CSC_PILOT_ARMS": "same_real_token_concat",
        }
      )
      blocks_app.append(
        {
          **base_app,
          "CSC_PILOT_LR": lr_str,
          "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_tok_lr{lr_str}",
          "CSC_PILOT_BACKBONES": "vit",
          "CSC_PILOT_ARMS": "same_real_token_concat_mid",
        }
      )
    # Wave 8: E8 Clean Pure-Poisson Photon Budget (380 runs)
    photon_levels_low = ("1e2", "3e2", "1e3", "3e3", "1e4")
    e8c_base = {
      **base_app,
      "CSC_PILOT_LR": "best_e8clean",
      "CSC_PILOT_READ_SIGMA": "0.0",
      "CSC_PILOT_BACKBONES": bb4,
    }
    blocks_app.extend(
      [
        {
          **e8c_base,
          "CSC_PILOT_PHOTONS": "1e6",
          "CSC_PILOT_EQUAL_PHOTONS": "0",
          "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_e8clean_phot1e6",
          "CSC_PILOT_ARMS": "plain,same_real_spatial,same_real_global",
        },
        {
          **e8c_base,
          "CSC_PILOT_PHOTONS": "1e6",
          "CSC_PILOT_EQUAL_PHOTONS": "1",
          "CSC_PILOT_TAG_SUFFIX": "_10k_hrmix_e8clean_eqphot1e6",
          "CSC_PILOT_ARMS": "same_real_spatial",
        },
        *(
          {
            **e8c_base,
            "CSC_PILOT_PHOTONS": p,
            "CSC_PILOT_EQUAL_PHOTONS": "0",
            "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_e8clean_phot{p}",
            "CSC_PILOT_ARMS": "plain,same_real_spatial",
          }
          for p in photon_levels_low
        ),
        *(
          {
            **e8c_base,
            "CSC_PILOT_PHOTONS": p,
            "CSC_PILOT_EQUAL_PHOTONS": "1",
            "CSC_PILOT_TAG_SUFFIX": f"_10k_hrmix_e8clean_eqphot{p}",
            "CSC_PILOT_ARMS": "same_real_spatial",
          }
          for p in photon_levels_low
        ),
      ]
    )
    out_app: list[ExperimentConfig] = []
    for b in blocks_app:
      out_app.extend(_get_single_sweep(b))
    return out_app

  if multi:
    raise ValueError(
      f"Unknown CSC_PILOT_MULTI_QUEUE={multi!r}; expected one of "
      "'hrmix_all', 'e4_hrmix', 'e8_all', 'e8_clean', 'hrmix_lrsweep', "
      "'hrmix_lrsweep_full', 'hrmix_core_all', 'hrmix_appendix_all', "
      "'hrmix_rerun_core', 'hrmix_rerun_downstream', or empty"
    )

  return _get_single_sweep()
