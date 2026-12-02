"""The ceiling: a CNN conditioned on the *true* turbulence strength.

Not a deployable receiver -- it is handed a quantity a real one would have to estimate from the
signal.  Its purpose is to bound the question the whole study turns on: if FiLM conditioned on
reference beams matches this, then the conditioning network has learned nothing beyond
``log10(Cn2)``, and the interesting claim -- that it inverts the instantaneous channel -- does not
hold.

Run it alongside ``bn_adapt_cnn`` (the parameter-free floor) and ``film_cnn``.  The three together
say far more than any one of them alone.
"""

from _base import base_config

from csc.configs.experiment import ExperimentConfig
from csc.configs.model import ConditioningConfig
from csc.models.backbones.cnn import CNNConfig


def get_config() -> ExperimentConfig:
  """Build the oracle-Cn2 ceiling.

  Returns:
    The experiment, with the house training and evaluation settings applied.
  """
  return base_config(
    "oracle_cn2_cnn",
    CNNConfig(
      dropout=0.5,
      conditioning=ConditioningConfig(mechanism="oracle_cn2", embed_dim=128),
    ),
    tags=("control", "ceiling", "convnet"),
    notes="Upper bound on what Cn2 knowledge alone can buy. Not a deployable model.",
  )
