"""The three turbulence scenarios are filters on one dataset, not three datasets.

Each trains on a different view of the *same* shards -- all thirteen Cn2 levels, or ten with the
strongest three withheld, or ten with three interior levels withheld -- so a scenario costs a pack
rather than a generation run.

Whatever the scenario, every level is scored separately at test time.  That per-Cn2 curve is the
result: an aggregate over the grid averages away the thing the study is about, and for a holdout
scenario it would mix the levels the model trained on with the ones it never saw.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from csc.cn2 import heldout_sets

ROOT = Path(__file__).resolve().parent.parent
SWEEP = str(ROOT / "configs" / "sweeps" / "pairs.py")
SCENARIOS = ("all", "extrap", "interp")


def sweep(monkeypatch, **environment):
  """Load the paired sweep under a given environment.

  Args:
    monkeypatch: pytest's environment patcher.
    **environment: ``CSC_PAIRS_*`` values.

  Returns:
    The experiments.
  """
  from csc.configs.loader import load_sweep

  defaults = {
    "CSC_PAIRS_RESOLUTION": "native",
    "CSC_PAIRS_DATA": "study500",
    "CSC_PAIRS_BACKBONES": "cnn",
  }
  for key, value in {**defaults, **environment}.items():
    monkeypatch.setenv(key, value)
  for key in ("CSC_PAIRS_PACKS", "CSC_PAIRS_SCOPE", "CSC_PAIRS_SCENARIO"):
    if key not in {**defaults, **environment}:
      monkeypatch.delenv(key, raising=False)
  return load_sweep(SWEEP)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_scenario_reads_the_same_shards(scenario: str, monkeypatch) -> None:
  """Only the view differs, so one generation run serves all three."""
  configs = sweep(monkeypatch, CSC_PAIRS_SCENARIO=scenario)
  family = configs[0].data.dataset.rsplit("/", 2)[0]
  assert family == "lg15/res500_bin1"
  assert configs[0].data.val_dataset.startswith(family)


def test_the_holdout_scenarios_train_on_a_strict_subset(monkeypatch) -> None:
  """A holdout that excluded nothing would be the full training set wearing a different name."""
  import csc.data.registry  # noqa: F401
  from csc.registry import DATASETS

  interpolation, extrapolation = heldout_sets()
  expected = {"extrap": extrapolation, "interp": interpolation}

  for scenario, withheld in expected.items():
    name = sweep(monkeypatch, CSC_PAIRS_SCENARIO=scenario)[0].data.dataset
    spec = DATASETS.get(name)
    assert spec.exclude_cn2, f"{name} excludes nothing"
    assert set(spec.exclude_cn2) == set(withheld)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_level_is_scored_separately(scenario: str, monkeypatch) -> None:
  """The per-Cn2 curve is the result; an aggregate over the grid hides it.

  For a holdout scenario it would also mix levels the model trained on with levels it never saw,
  which is the one comparison the scenario exists to make.
  """
  from csc.cn2 import CN2_GRID

  config = sweep(monkeypatch, CSC_PAIRS_SCENARIO=scenario)[0]
  per_level = [d for d in config.eval.datasets if "/cn2_" in d and "only" not in d]
  assert len(per_level) == len(CN2_GRID), (
    f"{scenario} scores {len(per_level)} levels; every one of {len(CN2_GRID)} must be separate"
  )


@pytest.mark.parametrize("scenario", ["extrap", "interp"])
def test_a_holdout_is_scored_on_exactly_what_it_withheld(scenario: str, monkeypatch) -> None:
  """The scenario's own aggregate covers the withheld levels and nothing else."""
  import csc.data.registry  # noqa: F401
  from csc.registry import DATASETS

  config = sweep(monkeypatch, CSC_PAIRS_SCENARIO=scenario)[0]
  withheld = set(DATASETS.get(config.data.dataset).exclude_cn2)
  aggregate = DATASETS.get(config.eval.datasets[-1])
  assert set(aggregate.only_cn2) == withheld


def test_the_cell_name_records_the_scenario(monkeypatch) -> None:
  """Runs from different scenarios land in different directories and different report sections."""
  names = {s: sweep(monkeypatch, CSC_PAIRS_SCENARIO=s)[0].name for s in SCENARIOS}
  assert len(set(names.values())) == len(SCENARIOS)
  assert names["extrap"].startswith("pairs/extrap-")
  assert names["interp"].startswith("pairs/interp-")


def test_an_unknown_scenario_is_refused(monkeypatch) -> None:
  """Silently falling back to ``all`` would report a different experiment than the one asked for."""
  with pytest.raises(ValueError, match="unknown scenario"):
    sweep(monkeypatch, CSC_PAIRS_SCENARIO="typo")


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_evaluation_is_pointed_at_a_pack_root(scenario: str, monkeypatch) -> None:
  """A run scores fourteen views; naming a directory for each is fourteen chances to err.

  Without this every evaluation reads the full-resolution shards, which for the whole matrix is
  several terabytes of reads for numbers a few hundred megabytes of packs already hold.
  """
  from csc.data.memmap import pack_directory

  config = sweep(monkeypatch, CSC_PAIRS_SCENARIO=scenario, CSC_PAIRS_PACKS="/packs")[0]
  assert config.data.memmap_root == "/packs"

  resolution = config.data.array_resolution
  for dataset in config.eval.datasets:
    derived = config.data.for_eval(dataset).memmap_dir
    assert derived == str(pack_directory("/packs", resolution, dataset))


def test_a_missing_pack_is_an_error_not_a_slow_fallback(tmp_path: Path) -> None:
  """Falling back to the shards would be correct and an order of magnitude slower.

  That is not a difference anyone notices in time, so it is refused with the command to build it.
  """
  from csc.data.memmap import MemmapPack

  with pytest.raises(FileNotFoundError, match=r"pack_memmap\.py"):
    MemmapPack(tmp_path / "absent")


def test_a_pack_of_the_wrong_view_is_refused(tmp_path: Path, v2_dataset: list[Path]) -> None:
  """Two views of one dataset have the same shape and different samples."""
  from csc.data.manifest import build_manifest
  from csc.data.memmap import MemmapPack, pack_dataset
  from csc.data.sources import MemmapShardSource

  manifest = build_manifest(v2_dataset[0].parent.parent)
  pack_dataset(manifest.shards, manifest.root, tmp_path / "pack", dataset="family/test/all_cn2")

  with pytest.raises(ValueError, match="was built from"):
    MemmapShardSource(
      tuple(manifest.shards),
      MemmapPack(tmp_path / "pack"),
      root=manifest.root,
      dataset="family/test/cn2_extrap_only",
    )


def test_the_driver_packs_exactly_what_the_sweep_reads() -> None:
  """The list of views to pack is asked of the sweep, not rebuilt in shell.

  A driver that reconstructed it would be a third place for the train, validation and evaluation
  views to drift apart from each other.
  """
  common = (ROOT / "scripts" / "study_conditioning" / "_common.sh").read_text()
  assert "load_sweep" in common, "pack_cell must ask the sweep which views it needs"
  assert "--pack-root" in common, "packs must land in the layout evaluation derives"
  assert "SCENARIO" in common and os.environ.get("CSC_PAIRS_SCENARIO") is None
