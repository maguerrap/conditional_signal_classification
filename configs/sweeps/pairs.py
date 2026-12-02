"""Does conditioning help?  Eight architectures, each run twice.

One cell of the study: sixteen experiments -- eight pairs -- at whichever resolution
``CSC_PAIRS_RESOLUTION`` names.  ``scripts/study_conditioning/*.sh`` set that variable and run this
file once per resolution, so the native and coarsened arms come from the same eight pairs and the
same code.

See :mod:`_pairs` for why a pair is built the way it is.  Run one cell by hand with::

    CSC_PAIRS_RESOLUTION=native CSC_PAIRS_DATA=small256 \\
        csc-sweep --sweep configs/sweeps/pairs.py --manifest data/v2/small/manifest.json --dry-run
"""

from _pairs import from_environment

from csc.configs.experiment import ExperimentConfig


def get_sweep() -> list[ExperimentConfig]:
  """Build one cell of the conditioning study.

  Returns:
    Sixteen experiments per seed: eight backbones, each with and without conditioning.
  """
  return from_environment()
