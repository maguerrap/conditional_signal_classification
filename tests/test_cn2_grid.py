"""The generator, the registry and configs/data must agree about which Cn2 levels exist.

They did not.  The generator wrote ``1.4e-9`` where the registry expected ``1e-9``, and seven of
thirteen levels had no counterpart on the other side.  Most of that failed loudly -- a filter that
matches no shards raises -- but the held-out datasets are defined by *exclusion*, and excluding a
level that was never generated excludes nothing: ``cn2_interp_holdout`` was a copy of ``all_cn2``,
so the interpolation study would have trained on exactly the levels it was meant to have never
seen, and reported a generalisation result about them.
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


def test_the_local_data_configs_ask_for_levels_the_script_generates() -> None:
  """``configs/data`` must match what ``scripts/generate_dataset.sh`` writes.

  These configs name one evaluation dataset per turbulence level.  A level the generator never
  writes makes the config refuse to resolve; a level it writes but the config omits is silently
  never scored, and the accuracy-vs-Cn2 curve quietly loses a point.
  """
  for name in ("small256", "smoke64"):
    module = load_module(CONFIG_ROOT / "data" / f"{name}.py")
    assert tuple(module.CN2_GRID) == cn2.CN2_GRID_COARSE, name
    assert len(module.PER_CN2_TEST) == len(cn2.CN2_GRID_COARSE), name


def test_the_generation_script_reads_the_canonical_grid() -> None:
  """**Regression test.**

  The script used to hard-code a six-level grid for every preset, so ``study`` generated six of
  the thirteen levels the registry's held-out datasets are defined against.
  """
  script = (Path(__file__).resolve().parent.parent / "scripts" / "generate_dataset.sh").read_text()
  assert "csc.cn2" in script, "the script must read the grid rather than repeat it"
  assert "CN2_GRID_COARSE" in script, "the cheap presets need the six-level subset"
  assert "--sensor-pool" in script, "binning is part of a dataset's identity and must be settable"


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


def test_the_resolution_study_reads_one_dataset() -> None:
  """**Regression test.**

  Each cell used to name its own ``lg15/resR_binP`` family, which meant four generated datasets
  with four different seed blocks: a resolution comparison confounded with a data comparison.
  """
  from csc.configs.loader import load_sweep

  jobs = load_sweep(str(CONFIG_ROOT / "sweeps" / "resolution_sweep.py"))
  assert len({job.data.dataset for job in jobs}) == 1
  assert len({job.data.array_resolution for job in jobs}) > 1


def test_the_generation_script_does_not_bin(tmp_path: Path) -> None:
  """Shards keep the phase; resolution is a loader concern."""
  script = (Path(__file__).resolve().parent.parent / "scripts" / "generate_dataset.sh").read_text()
  assert "SENSOR_POOL" not in script
