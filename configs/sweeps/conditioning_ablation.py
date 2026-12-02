"""The central study: does conditioning help, and if so, why?

Every cell shares a backbone, a schedule and an evaluation protocol, so the only thing that varies
is how -- or whether -- the model sees a reference measurement of the channel.  Three of the cells
are controls rather than contenders, and they are what turn "FiLM helps" into an explanation:

``none``
    The unconditional floor.

``bn_adapt``
    Reference statistics used for input normalisation, zero learnable parameters.  If a learned
    mechanism only matches this, it is a statement about normalisation, not channel estimation.

``oracle_cn2``
    Conditioned on the true turbulence strength.  A ceiling: matching it means the conditioning
    network learned nothing beyond ``log10(Cn2)``.

Three seeds per cell, because differences smaller than the seed spread are not differences.
"""

import dataclasses

from _base import TEST_DATASETS, base_config

from csc.configs.base import CosineSchedule, OptimConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.model import ConditioningConfig
from csc.models.backbones.cnn import CNNConfig
from csc.models.backbones.vit import ViTConfig

SEEDS = (0, 1, 2)

#: Mechanism per backbone: FiLM is per-channel and suits a convnet, AdaLN-Zero and the token-level
#: mechanisms suit a transformer.  The three shared cells are the controls.
CONVNET_MECHANISMS = ("none", "film", "bn_adapt", "oracle_cn2")
TRANSFORMER_MECHANISMS = ("none", "adaln_zero", "xattn", "token_concat", "bn_adapt", "oracle_cn2")


def _conditioning(mechanism: str, embed_dim: int) -> ConditioningConfig:
  """Settings for one mechanism, holding everything else fixed.

  Args:
    mechanism: which conditioning mechanism the cell is testing.
    embed_dim: width of the conditioning embedding; ignored when there is none.

  Returns:
    The conditioning config for that cell.
  """
  if mechanism == "none":
    return ConditioningConfig(mechanism="none")
  if mechanism == "oracle_cn2":
    return ConditioningConfig(mechanism="oracle_cn2", embed_dim=embed_dim)
  return ConditioningConfig(
    mechanism=mechanism,
    encoder="cnn_deepsets",
    scope="same_cn2",
    embed_dim=embed_dim,
    k_max=4,
    k_train="uniform",
  )


def get_sweep() -> list[ExperimentConfig]:
  """Build the conditioning ablation.

  Returns:
    One experiment per cell, each with a name unique within the sweep.
  """
  transformer_optim = OptimConfig(
    name="adamw", weight_decay=0.05, schedule=CosineSchedule(peak=3e-4, warmup_steps=1000)
  )
  evaluation = EvalConfig(
    datasets=TEST_DATASETS,
    save_predictions=True,
    bootstrap=1000,
    scope_sweep=("same_realization", "same_cn2", "global", "shuffled"),
  )

  jobs: list[ExperimentConfig] = []
  for mechanism in CONVNET_MECHANISMS:
    for seed in SEEDS:
      conditioning = _conditioning(mechanism, embed_dim=128)
      config = base_config(
        f"cond_ablation/cnn/{mechanism}/seed{seed}",
        CNNConfig(dropout=0.5, conditioning=conditioning),
        tags=("ablation", "convnet", mechanism),
        eval=dataclasses.replace(evaluation, k_sweep=(1, 2, 4) if conditioning.k_max > 1 else ()),
      )
      jobs.append(dataclasses.replace(config, train=dataclasses.replace(config.train, seed=seed)))

  for mechanism in TRANSFORMER_MECHANISMS:
    for seed in SEEDS:
      conditioning = _conditioning(mechanism, embed_dim=192)
      config = base_config(
        f"cond_ablation/vit/{mechanism}/seed{seed}",
        ViTConfig(
          resolution=100,
          patch_size=10,
          dim=192,
          depth=6,
          num_heads=3,
          dropout=0.1,
          conditioning=conditioning,
        ),
        tags=("ablation", "transformer", mechanism),
        optim=transformer_optim,
        eval=dataclasses.replace(evaluation, k_sweep=(1, 2, 4) if conditioning.k_max > 1 else ()),
      )
      jobs.append(dataclasses.replace(config, train=dataclasses.replace(config.train, seed=seed)))

  return jobs
