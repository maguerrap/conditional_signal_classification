"""Every config file under ``configs/`` must load and validate.

This is the cheapest guard in the suite against bit-rot, and it is the one that grows for free:
it globs the directory, so a config added in six months is covered the moment it lands, without
anyone remembering to register it here.  A shipped config that no longer imports is a broken
example, and broken examples are how a codebase stops being usable by anyone but its author.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from csc.configs.data import DataConfig
from csc.configs.experiment import ExperimentConfig
from csc.configs.loader import load_config, load_module, load_sweep
from csc.configs.serialize import config_hash, from_dict, to_dict

CONFIG_ROOT = Path(__file__).resolve().parent.parent / "configs"


def _discover(subdir: str) -> list[Path]:
  """Config files in ``configs/<subdir>/``.

  Leading-underscore files are shared helpers -- ``_base.py`` holds the defaults other configs
  derive from -- and expose no entrypoint of their own.
  """
  directory = CONFIG_ROOT / subdir
  if not directory.is_dir():
    return []
  return sorted(p for p in directory.rglob("*.py") if not p.name.startswith("_"))


def _ids(paths: list[Path]) -> list[str]:
  return [str(p.relative_to(CONFIG_ROOT)) for p in paths]


DATA_CONFIGS = _discover("data")
EXPERIMENT_CONFIGS = _discover("experiments")
SWEEP_CONFIGS = _discover("sweeps")
GENERATE_CONFIGS = _discover("generate")

ALL_GET_CONFIG = DATA_CONFIGS + EXPERIMENT_CONFIGS + GENERATE_CONFIGS


def test_config_directories_exist() -> None:
  """Guards against the glob silently matching nothing because a directory was renamed.

  Only directories that actually ship configs are listed.  ``configs/generate/`` arrives with the
  data-generation group; asserting it before it has contents would pass locally on an untracked
  empty directory and fail on a fresh clone, since git does not track empty directories.
  """
  for subdir in ("data", "experiments", "sweeps"):
    assert (CONFIG_ROOT / subdir).is_dir(), f"configs/{subdir}/ is missing"


def test_at_least_one_config_is_shipped() -> None:
  """A vacuously-passing parameterised test is worse than no test."""
  assert ALL_GET_CONFIG, "no config files found; the glob in this module is not covering anything"


@pytest.mark.parametrize("path", ALL_GET_CONFIG, ids=_ids(ALL_GET_CONFIG))
def test_config_loads_and_validates(path: Path) -> None:
  """Loading runs every ``__post_init__``, so this is a full validation pass."""
  config = load_config(path)
  assert dataclasses.is_dataclass(config), f"{path.name}:get_config() must return a config object"


@pytest.mark.parametrize("path", ALL_GET_CONFIG, ids=_ids(ALL_GET_CONFIG))
def test_config_roundtrips(path: Path) -> None:
  """A config that cannot be serialised cannot be recorded in a run directory."""
  config = load_config(path)
  restored = from_dict(to_dict(config))
  assert restored == config
  assert config_hash(restored) == config_hash(config)


@pytest.mark.parametrize("path", ALL_GET_CONFIG, ids=_ids(ALL_GET_CONFIG))
def test_config_has_a_module_docstring(path: Path) -> None:
  """Config files are read by people deciding what to run; say what the experiment is."""
  module = load_module(path)
  assert module.__doc__, f"{path.name} needs a module docstring explaining the experiment"


@pytest.mark.parametrize("path", DATA_CONFIGS, ids=_ids(DATA_CONFIGS))
def test_data_configs_return_a_data_config(path: Path) -> None:
  assert isinstance(load_config(path), DataConfig)


@pytest.mark.parametrize("path", DATA_CONFIGS, ids=_ids(DATA_CONFIGS))
def test_data_configs_pin_a_resolution(path: Path) -> None:
  """Leaving it implicit is exactly how a 25x resolution mismatch goes unnoticed."""
  config = load_config(path)
  assert config.array_resolution is not None, f"{path.name} should state its resolution"


@pytest.mark.parametrize("path", DATA_CONFIGS, ids=_ids(DATA_CONFIGS))
def test_shipped_data_configs_are_physical(path: Path) -> None:
  """No shipped default may enable an augmentation that is unphysical for this problem."""
  config = load_config(path)
  assert not config.augment.uses_nonphysical_augmentation, (
    f"{path.name} enables mixup/cutmix/erasing; intensities do not superpose, so these are "
    "not label-preserving here and must not be a shipped default"
  )


@pytest.mark.parametrize("path", EXPERIMENT_CONFIGS, ids=_ids(EXPERIMENT_CONFIGS))
def test_experiment_configs_return_an_experiment(path: Path) -> None:
  assert isinstance(load_config(path), ExperimentConfig)


@pytest.mark.parametrize("path", EXPERIMENT_CONFIGS, ids=_ids(EXPERIMENT_CONFIGS))
def test_experiment_names_are_unique(path: Path) -> None:
  """Two experiments sharing a name would write into the same run directory."""
  names = [load_config(p).name for p in EXPERIMENT_CONFIGS]
  this = load_config(path).name
  assert names.count(this) == 1, f"experiment name {this!r} is used by more than one config"


@pytest.mark.parametrize("path", SWEEP_CONFIGS, ids=_ids(SWEEP_CONFIGS))
def test_sweeps_expand_to_distinct_runs(path: Path) -> None:
  configs = load_sweep(path)
  hashes = {c.config_hash for c in configs}
  assert len(hashes) == len(configs), (
    f"{path.name} expands to {len(configs)} jobs but only {len(hashes)} distinct configs; "
    "some jobs would be duplicates"
  )


def test_every_config_loads_in_a_fresh_interpreter() -> None:
  """Load every config in one clean process, in reverse order.

  Within a single process the first config to ``import _base`` leaves it in ``sys.modules``, so a
  later file with a broken import path can pass by accident.  Running them in reverse order in a
  fresh interpreter removes that luck -- which is exactly how a sweep that could not reach
  ``configs/_base.py`` on its own slipped through.
  """
  import subprocess
  import sys
  import textwrap

  paths = [str(p) for p in reversed(ALL_GET_CONFIG)]
  sweeps = [str(p) for p in SWEEP_CONFIGS]
  result = subprocess.run(
    [
      sys.executable,
      "-c",
      textwrap.dedent(
        f"""
                from csc.configs.loader import load_config, load_sweep
                for path in {paths!r}:
                    load_config(path)
                for path in {sweeps!r}:
                    load_sweep(path)
                print("ok")
                """
      ),
    ],
    capture_output=True,
    text=True,
    check=False,
  )
  assert result.returncode == 0, result.stderr
  assert result.stdout.strip().endswith("ok")
