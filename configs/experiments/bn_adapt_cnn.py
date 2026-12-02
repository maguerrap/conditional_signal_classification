"""The floor: normalise the symbol using its own reference set's statistics.

Zero learnable parameters -- the parameter count is identical to ``cnn_baseline``.  If this matches
FiLM, then the learned conditioning network is not earning its parameters and the result is a
statement about input normalisation rather than about channel estimation.
"""

from _base import base_config

from csc.configs.experiment import ExperimentConfig
from csc.configs.model import ConditioningConfig
from csc.models.backbones.cnn import CNNConfig


def get_config() -> ExperimentConfig:
  """Build the reference-set normalisation floor.

  Returns:
    The experiment, with the house training and evaluation settings applied.
  """
  return base_config(
    "bn_adapt_cnn",
    CNNConfig(
      dropout=0.5,
      conditioning=ConditioningConfig(
        mechanism="bn_adapt", scope="same_cn2", k_max=4, k_train="uniform"
      ),
    ),
    tags=("control", "floor", "convnet"),
    notes="Parameter-free conditioning baseline; same parameter count as cnn_baseline.",
  )
