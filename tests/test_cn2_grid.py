"""The generator, the registry and configs/data must agree about which Cn2 levels exist.

A level named on one side and not the other is not a harmless typo.  A *filter* that matches no
shards raises, so ``cn2_interp_only`` would fail loudly; an *exclusion* that matches no shards
excludes nothing, so ``cn2_interp_holdout`` would quietly become the full training set and the
interpolation study would report a generalisation result about levels the model had seen.
"""

from __future__ import annotations

from pathlib import Path

from csc import cn2
from csc.configs.loader import load_module

CONFIG_ROOT = Path(__file__).resolve().parent.parent / "configs"


def test_the_generator_and_the_registry_read_the_same_grid() -> None:
  """One tuple, imported twice -- not two tuples that happen to match today."""
  from csc.data.registry import CN2_GRID as registry_grid
  from csc.launch.generate import CN2_GRID as generator_grid

  assert generator_grid is cn2.CN2_GRID
  assert registry_grid is cn2.CN2_GRID


def test_every_heldout_level_is_one_the_generator_writes() -> None:
  """The silent failure: excluding a level nothing generated excludes nothing."""
  interpolation, extrapolation = cn2.heldout_sets()
  assert interpolation, "an empty interpolation holdout is a study that trains on everything"
  for level in interpolation + extrapolation:
    assert level in cn2.CN2_GRID, f"{level:g} is held out but never generated"


def test_the_two_holdout_studies_are_disjoint() -> None:
  """Sharing a level would mix interpolation and extrapolation into one number."""
  interpolation, extrapolation = cn2.heldout_sets()
  assert not set(interpolation) & set(extrapolation)


def test_the_coarse_grid_is_a_subset_of_the_study_grid() -> None:
  """So a locally generated dataset is a coarsening of the study, not a different experiment."""
  assert set(cn2.CN2_GRID_COARSE) <= set(cn2.CN2_GRID)


def test_the_local_data_configs_ask_for_levels_the_generator_writes() -> None:
  """``configs/data`` must match what the canonical grid defines."""
  smoke = load_module(CONFIG_ROOT / "data" / "smoke64.py")
  assert tuple(smoke.CN2_GRID) == cn2.CN2_GRID_COARSE
  assert len(smoke.PER_CN2_TEST) == len(cn2.CN2_GRID_COARSE)

  study = load_module(CONFIG_ROOT / "data" / "study50_pilots.py")
  assert len(study.PER_CN2_TEST) == len(cn2.CN2_GRID)


def test_the_paper_generator_reads_the_canonical_grid() -> None:
  """The paper generator reads the grid rather than hardcoding a separate copy."""
  script = (
    Path(__file__).resolve().parent.parent / "scripts" / "paper" / "gen_exact_dataset.py"
  ).read_text()
  assert "CN2_GRID" in script, "the generator must read the canonical grid from csc.cn2"


def test_every_shipped_data_config_names_registered_datasets() -> None:
  """A config asking for a name nothing registers dies at load time with a KeyError."""
  import csc.data.registry  # noqa: F401  (registers the shipped families)
  from csc.registry import DATASETS

  for path in sorted((CONFIG_ROOT / "data").glob("*.py")):
    module = load_module(path)
    config = module.get_config()
    wanted = [config.dataset, *([config.val_dataset] if config.val_dataset else [])]
    wanted += list(getattr(module, "PER_CN2_TEST", ()))
    for name in wanted:
      assert name in DATASETS, f"{path.name} wants unregistered dataset {name!r}"


def test_binning_at_generation_equals_coarsening_in_the_pipeline() -> None:
  """Both compute mean intensity per detector pixel, so only one of them needs to exist.

  A shard binned by ``sensor_pool`` at generation and the native shard box-averaged at load give
  the same intensities.  Coarsening at load is the one to keep: it preserves the phase, and one
  dataset then serves every resolution instead of one dataset per resolution.
  """
  import numpy as np

  from csc.data.transforms import resize_area
  from csc.generate.coarsen import bin_intensity

  rng = np.random.default_rng(0)
  field = (rng.standard_normal((16, 16)) + 1j * rng.standard_normal((16, 16))).astype(np.complex64)

  # What a pool-4 shard stores, read back as intensity.
  binned = np.sqrt(bin_intensity(field, 4)).astype(np.complex64)
  from_shard = np.abs(binned) ** 2
  # What the pipeline produces from the native field.
  from_pipeline = resize_area((np.abs(field) ** 2)[..., None], 4)[..., 0]

  np.testing.assert_allclose(from_shard, from_pipeline, rtol=1e-5)
