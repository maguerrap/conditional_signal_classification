"""Modulation-Only PEFT Sweep (Parameter-Efficient Adaptation of Frozen Backbones).

Scientific Investigation:
Can a pre-trained unconditioned backbone be adapted to physical channel variations
purely by training newly inserted modulation layers (FiLM / AdaLN-Zero) initialized
at identity, while keeping 100% of the backbone weights strictly frozen?

Arms:
1. peft_frozen_lct_k4: Frozen backbone, LCT K=4 conditioning, init_scale=0.0.
2. peft_frozen_lct_uniform: Frozen backbone, LCT uniform K conditioning, init_scale=0.0.
3. peft_full_ft_lct_k4: Full fine-tuning (backbone unfrozen), initialized from plain checkpoint.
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
from _pairs import ORDER, _training

from csc.configs.base import CosineSchedule, OptimConfig, TrainConfig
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


def _get_base_models(resolution: int = 50) -> dict[str, ModelConfig]:
  """Return base model configs for all 8 backbones."""
  res = resolution
  return {
      "cnn": CNNConfig(channels=(20, 40, 80), norm_groups=4, mlp_hidden=(80, 40), dropout=0.3),
      "resnet": ResNetConfig(
          channels=(64, 128, 256, 512),
          blocks_per_stage=(2, 2, 2, 2),
          norm_groups=8,
          dropout=0.1,
      ),
      "convnext": ConvNeXtConfig(
          channels=(48, 96, 192), blocks_per_stage=(2, 2, 6), stem_patch=2, dropout=0.1
      ),
      "shufflenet": ShuffleNetV2Config(
          stage_features=(48, 96, 192), stem_pool=False, final_features=512, dropout=0.3
      ),
      "mixer": MixerConfig(resolution=res, patch_size=5, dim=192, depth=8, dropout=0.1),
      "modal_projection": ModalProjectionConfig(
          resolution=res, w0_pixels=3.0, hidden=(64, 32), whiten=True, dropout=0.1
      ),
      "vit": ViTConfig(
          resolution=res, patch_size=5, dim=192, depth=6, num_heads=3, dropout=0.1
      ),
      "swin": SwinConfig(
          resolution=res,
          patch_size=5,
          window=5,
          dim=96,
          blocks_per_stage=(2, 6),
          num_heads=(3, 6),
          dropout=0.1,
      ),
  }


def _find_pretrained_plain_checkpoint(bb: str, lr_tag: str, seed: int) -> str:
  """Locate pre-trained plain_base best checkpoint."""
  pattern = f"runs/master_unified_conditioning/master_unified/coarse50/{bb}/plain_base/lr_{lr_tag}/seed{seed}/*/checkpoints/best"
  matches = sorted(Path(".").glob(pattern))
  if not matches:
    matches = sorted(
        Path("/home/lzepedanunez_google_com/conditional_signal_classification").glob(pattern)
    )
  if not matches:
    raise FileNotFoundError(
        f"No pretrained plain_base checkpoint found for {bb} lr={lr_tag} seed={seed}"
    )
  return str(matches[0].resolve())


def build_modulation_peft_sweep(
    *,
    data_name: str = "study500",
    resolution: int = 50,
    learning_rates: tuple[float, ...] = (3e-4, 1e-3, 3e-3),
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    steps: int = 5000,
    backbones: tuple[str, ...] = ORDER,
    pack_root: str | None = "data/packs/pairs",
) -> list[ExperimentConfig]:
  """Construct modulation-only PEFT sweep matrix."""
  module = load_module(CONFIG_ROOT / "data" / f"{data_name}.py")
  base_data: DataConfig = module.get_config()
  target = resolution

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

  base_models = _get_base_models(target)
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
            warmup_steps=min(500, steps // 10),
            warmup_init_frac=1e-2,
            end_frac=1e-2,
        ),
    )

    for seed in seeds:
      for bb in backbones:
        base_model = base_models[bb]
        emb_dim = 192 if bb == "vit" else (128 if bb == "swin" else 128)
        primary_mech = "adaln_zero" if bb in ("vit", "swin") else "film"
        ckpt_path = _find_pretrained_plain_checkpoint(bb, lr_tag, seed)

        # Base train config
        base_train = dataclasses.replace(_training(seed, steps), eval_batch_size=50)

        # 1. PEFT Frozen LCT K=4
        cond_k4 = ConditioningConfig(
            mechanism=primary_mech,
            encoder="lct",
            embed_dim=emb_dim,
            k_max=4,
            k_train="fixed",
            init_scale=0.0,
        )
        train_frozen_k4 = dataclasses.replace(
            base_train,
            pretrained_checkpoint=ckpt_path,
            freeze_backbone=True,
        )
        jobs.append(
            ExperimentConfig(
                name=f"modulation_peft/{tag}/{bb}/peft_frozen_lct_k4/lr_{lr_tag}/seed{seed}",
                model=dataclasses.replace(base_model, conditioning=cond_k4),
                data=data,
                train=train_frozen_k4,
                optim=optim,
                eval=evaluation,
                tags=(
                    "modulation_peft",
                    tag,
                    bb,
                    "peft_frozen_lct_k4",
                    f"lr_{lr_tag}",
                    f"seed{seed}",
                ),
            )
        )

        # 2. PEFT Frozen LCT Uniform K
        cond_uniform = ConditioningConfig(
            mechanism=primary_mech,
            encoder="lct",
            embed_dim=emb_dim,
            k_max=4,
            k_train="uniform",
            init_scale=0.0,
        )
        train_frozen_uniform = dataclasses.replace(
            base_train,
            pretrained_checkpoint=ckpt_path,
            freeze_backbone=True,
        )
        jobs.append(
            ExperimentConfig(
                name=f"modulation_peft/{tag}/{bb}/peft_frozen_lct_uniform/lr_{lr_tag}/seed{seed}",
                model=dataclasses.replace(base_model, conditioning=cond_uniform),
                data=data,
                train=train_frozen_uniform,
                optim=optim,
                eval=evaluation,
                tags=(
                    "modulation_peft",
                    tag,
                    bb,
                    "peft_frozen_lct_uniform",
                    f"lr_{lr_tag}",
                    f"seed{seed}",
                ),
            )
        )

        # 3. Full Fine-Tuning LCT K=4 (unfrozen backbone baseline)
        train_full_ft = dataclasses.replace(
            base_train,
            pretrained_checkpoint=ckpt_path,
            freeze_backbone=False,
        )
        jobs.append(
            ExperimentConfig(
                name=f"modulation_peft/{tag}/{bb}/peft_full_ft_lct_k4/lr_{lr_tag}/seed{seed}",
                model=dataclasses.replace(base_model, conditioning=cond_k4),
                data=data,
                train=train_full_ft,
                optim=optim,
                eval=evaluation,
                tags=(
                    "modulation_peft",
                    tag,
                    bb,
                    "peft_full_ft_lct_k4",
                    f"lr_{lr_tag}",
                    f"seed{seed}",
                ),
            )
        )

  return jobs


def from_environment() -> list[ExperimentConfig]:
  """Build the sweep described by environment variables."""
  raw_res = int(os.environ.get("CSC_PEFT_RESOLUTION", "50"))
  raw_lrs = os.environ.get("CSC_PEFT_LRS", "3e-4,1e-3,3e-3")
  learning_rates = tuple(float(s.strip()) for s in raw_lrs.split(","))

  raw_seeds = os.environ.get("CSC_PEFT_SEEDS", "0,1,2,3,4")
  seeds = tuple(int(s.strip()) for s in raw_seeds.split(","))

  raw_steps = int(os.environ.get("CSC_PEFT_STEPS", "5000"))
  raw_data = os.environ.get("CSC_PEFT_DATA", "study500")

  raw_bb = os.environ.get("CSC_PEFT_BACKBONES")
  backbones = tuple(b.strip() for b in raw_bb.split(",")) if raw_bb else ORDER

  pack_root = os.environ.get("CSC_PEFT_PACKS", "data/packs/pairs") or None

  return build_modulation_peft_sweep(
      data_name=raw_data,
      resolution=raw_res,
      learning_rates=learning_rates,
      seeds=seeds,
      steps=raw_steps,
      backbones=backbones,
      pack_root=pack_root,
  )


def get_sweep() -> list[ExperimentConfig]:
  """Entrypoint for csc-sweep."""
  return from_environment()
