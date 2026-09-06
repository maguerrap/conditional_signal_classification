"""The study driver must ask for datasets that exist.

``scripts/study_conditioning/_common.sh`` decides what to pack.  It has to name the *registered*
dataset, which is a property of the data config -- not of the config file's name.  The two coincide
for ``small256`` and ``smoke64`` and do not for ``study500``, whose splits are registered under
``lg15/res500_bin1/``, so a driver that builds the name from the filename works on the cheap
datasets and fails on the only one the study actually runs on.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
COMMON = ROOT / "scripts" / "study_conditioning" / "_common.sh"
CONFIGS = ("study500", "small256", "smoke64")


def shell(function: str, config: str, *args: str) -> str:
  """Call one function from ``_common.sh`` and return its stdout.

  Args:
    function: the shell function to call.
    config: value for ``DATA_CONFIG``.
    *args: arguments to the function.

  Returns:
    Stripped stdout.
  """
  script = f'source "{COMMON}"\n{function} {" ".join(args)}\n'
  result = subprocess.run(
    ["bash", "-c", script],
    capture_output=True,
    text=True,
    cwd=ROOT,
    env={"PATH": "/usr/bin:/bin", "PYTHON": sys.executable, "DATA_CONFIG": config, "HOME": "/tmp"},
  )
  if result.returncode:
    raise AssertionError(f"{function}({config}) failed:\n{result.stderr}")
  return result.stdout.strip()


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("split", ["train", "val"])
def test_the_driver_names_a_registered_dataset(config: str, split: str) -> None:
  """What the packer is told to pack must be resolvable."""
  import csc.data.registry  # noqa: F401
  from csc.configs.loader import load_module
  from csc.registry import DATASETS

  load_module(ROOT / "configs" / "data" / f"{config}.py").get_config()
  name = shell("dataset_name", config, split)
  assert name in DATASETS, f"{config}/{split} -> {name!r}, which nothing registers"


@pytest.mark.parametrize("config", CONFIGS)
def test_the_driver_names_the_split_the_sweep_trains_on(config: str) -> None:
  """A pack of the wrong split would be refused at load, after the packing time was spent."""
  from csc.configs.loader import load_module

  data = load_module(ROOT / "configs" / "data" / f"{config}.py").get_config()
  assert shell("dataset_name", config, "train") == data.dataset
  assert shell("dataset_name", config, "val") == data.val_dataset


@pytest.mark.parametrize("config", CONFIGS)
def test_the_native_cell_packs_where_the_sweep_reads(config: str, monkeypatch) -> None:
  """``native`` is a cell label; a pack directory is named for its resolution and its view.

  The driver and the sweep derive that path independently -- the driver from
  ``pack_directory``, the sweep from the same function -- so this pins that they agree. If they
  did not, the sweep would pack a second copy under the name it expects, silently, after the
  first had already been paid for.
  """
  from csc.configs.loader import load_sweep
  from csc.data.memmap import pack_directory

  native = int(shell("native_resolution", config))
  monkeypatch.setenv("CSC_PAIRS_RESOLUTION", "native")
  monkeypatch.setenv("CSC_PAIRS_DATA", config)
  monkeypatch.setenv("CSC_PAIRS_PACKS", "/packs")
  monkeypatch.setenv("CSC_PAIRS_BACKBONES", "cnn")
  monkeypatch.delenv("CSC_PAIRS_SCENARIO", raising=False)
  built = load_sweep(str(ROOT / "configs" / "sweeps" / "pairs.py"))[0]

  assert built.data.memmap_dir == str(pack_directory("/packs", native, built.data.dataset))
  assert built.data.val_memmap_dir == str(pack_directory("/packs", native, built.data.val_dataset))
  assert built.data.memmap_root == "/packs", "evaluation derives its test packs from the root"
