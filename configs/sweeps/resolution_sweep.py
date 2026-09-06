"""How much resolution does the receiver actually need?

A practical question rather than an architectural one: sensor pixels cost money, readout time and
photon budget, so "how coarse can the detector be before accuracy falls" is the number an engineer
building this would ask for first.

**Two quantities vary independently and the sweep keeps them apart.**  ``sensor_pool`` is physical
binning -- it destroys information and is part of the dataset's identity -- while
``array_resolution`` is what the network receives.  Conflating them is what let the previous
pipeline feed 500x500 arrays that carried only 100x100 of information, and report the result as a
500px experiment.  Here each cell names both.

The models are resized with the data.  A CNN at 50px with four pooling stages leaves a 3px feature
map, which its own ``validate_for_input`` refuses at config load -- so the stage count comes down
with the resolution rather than the run failing an hour in.
"""

import dataclasses

from _base import base_config, data_config

from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.models.backbones.cnn import CNNConfig

#: ``(array resolution, CNN stage widths)``.  The stage count falls with the resolution so every
#: cell keeps a feature map worth pooling over; a five-stage CNN at 50px leaves 1px, which the
#: model's own validation refuses at config load rather than an hour into the run.
RESOLUTIONS = (
  (500, (20, 40, 80, 160, 160)),
  (250, (20, 40, 80, 160)),
  (100, (20, 40, 80, 160)),
  (50, (20, 40, 80)),
)
SEEDS = (0, 1)


def get_sweep() -> list[ExperimentConfig]:
  """Build the sweep over receiver resolution.

  Returns:
    One experiment per cell, each with a name unique within the sweep.
  """
  base = data_config("study500")
  evaluation = EvalConfig(
    datasets=("lg15/res500_bin1/test/all_cn2",), save_predictions=True, bootstrap=1000
  )

  jobs: list[ExperimentConfig] = []
  for resolution, channels in RESOLUTIONS:
    data = dataclasses.replace(base, array_resolution=resolution)
    for seed in SEEDS:
      # The data is passed in rather than patched afterwards: ExperimentConfig validates
      # the model against the data's resolution on construction, so a five-stage CNN built
      # at the default 100px would be refused before the 500px data could be substituted.
      config = base_config(
        f"resolution/cnn/res{resolution}/seed{seed}",
        CNNConfig(channels=channels, dropout=0.5),
        data=data,
        tags=("resolution", "unconditional", "convnet"),
        eval=evaluation,
      )
      jobs.append(dataclasses.replace(config, train=dataclasses.replace(config.train, seed=seed)))
  return jobs
