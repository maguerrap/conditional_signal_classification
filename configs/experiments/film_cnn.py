"""FiLM-conditioned CNN: the legacy conditional model, with the design flaws removed.

Three changes from the original beyond the framework port:

* ``k_train="uniform"`` means one model covers every K, replacing the previous approach of
  training a separate model per conditioning count.
* ``scope="same_cn2"`` draws references from other samples at the same turbulence strength, which
  is what the paper describes and what the legacy loader did -- but the draw is now deterministic
  and the target is excluded from its own reference set, neither of which was true before.
* An auxiliary Cn2 regression head makes the conditioning embedding interpretable, so it can be
  plotted against the true turbulence strength.
"""

from _base import TEST_DATASETS, base_config

from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.configs.model import ConditioningConfig
from csc.models.backbones.cnn import CNNConfig


def get_config() -> ExperimentConfig:
  """Build the FiLM-conditioned CNN.

  Returns:
    The experiment, with the house training and evaluation settings applied.
  """
  return base_config(
    "film_cnn",
    CNNConfig(
      dropout=0.5,
      conditioning=ConditioningConfig(
        mechanism="film",
        encoder="cnn_deepsets",
        scope="same_cn2",
        k_max=4,
        k_train="uniform",
        aux_cn2_weight=0.1,
      ),
    ),
    tags=("conditional", "film", "convnet"),
    eval=EvalConfig(
      datasets=TEST_DATASETS,
      save_predictions=True,
      bootstrap=1000,
      k_sweep=(1, 2, 4),
      scope_sweep=("same_realization", "same_cn2", "global", "shuffled"),
    ),
  )
