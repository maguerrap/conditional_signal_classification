"""The conditioned counterpart of :mod:`study_cnn`, on the full study dataset.

Identical in every respect -- same widths, same optimiser, same schedule, same seed, same data --
except that it is given up to four reference measurements drawn from other realizations at the
symbol's own Cn2, injected with FiLM.  The pair is the experiment; neither half means much alone.

``init_scale=0`` makes the two numerically identical at step 0, so the gap that opens is
attributable to the references rather than to the perturbation of adding a second pathway.
"""

import dataclasses

import study_cnn

from csc.configs.experiment import ExperimentConfig
from csc.configs.model import ConditioningConfig


def get_config() -> ExperimentConfig:
  """Build the FiLM-conditioned CNN on the study dataset.

  Returns:
    The experiment, matched cell for cell with :mod:`study_cnn`.
  """
  base = study_cnn.get_config()
  conditioning = ConditioningConfig(
    mechanism="film",
    encoder="cnn_deepsets",
    # Other samples at the same turbulence strength -- already in the shard, which is why the
    # study generates no pilot beams.
    scope="same_cn2",
    embed_dim=128,
    k_max=4,
    k_train="uniform",
    # The encoder runs over B*K images; at the symbol's own 500px its first convolution alone is
    # 4.1 GB at batch 64, which is enough to run a card out of memory before the classifier is
    # built.  The references only have to characterise the channel, and that survives 5:1.
    reference_resolution=100,
    init_scale=0.0,
  )
  return dataclasses.replace(
    base,
    name="study/cnn/cond",
    model=dataclasses.replace(base.model, conditioning=conditioning),
    tags=("study", "conditional", "convnet", "film"),
  )
