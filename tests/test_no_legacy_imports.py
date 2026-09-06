"""The rebuilt package must not depend on the code it replaced.

``legacy/`` is kept as a document -- the numerical reference for the ported CNN, the authority on
the original physics, and the evidence behind several regression tests.  It is not a dependency,
and the difference matters: a single import would make the whole superseded pipeline part of the
supported surface again, and would quietly resurrect the defects it was kept to document.

The second half of this file guards the *other* direction of that separation.  Device selection was
hardcoded in six legacy files (bug D1), which made fifteen of sixteen cards unreachable.  It now
belongs to the launcher, and nothing in the library may touch it.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "csc"

#: Modules that may name a device.  Everything else must be able to run inside a process whose
#: devices were chosen for it.
DEVICE_OWNERS = ("csc/launch/", "csc/parallel/", "csc/utils/env.py", "csc/__init__.py")


def python_files(directory: Path) -> list[Path]:
  return sorted(p for p in directory.rglob("*.py") if "__pycache__" not in p.parts)


def imported_modules(path: Path) -> set[str]:
  """Every top-level module name this file imports, including inside functions."""
  tree = ast.parse(path.read_text())
  names: set[str] = set()
  for node in ast.walk(tree):
    if isinstance(node, ast.Import):
      names.update(alias.name.split(".")[0] for alias in node.names)
    elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
      names.add(node.module.split(".")[0])
  return names


# --------------------------------------------------------------------------- the separation


def test_the_package_never_imports_the_legacy_code() -> None:
  """One import would put the superseded pipeline back on the supported surface."""
  offenders = []
  for path in python_files(PACKAGE):
    if {"src", "legacy"} & imported_modules(path):
      offenders.append(str(path.relative_to(ROOT)))
  assert not offenders, f"these modules import the replaced code: {offenders}"


def test_the_tests_never_import_the_legacy_code() -> None:
  """A test that imported it would pin the rebuild to the behaviour it was meant to correct."""
  offenders = [
    str(path.relative_to(ROOT))
    for path in python_files(ROOT / "tests")
    if {"src", "legacy"} & imported_modules(path)
  ]
  assert not offenders, f"these tests import the replaced code: {offenders}"


def test_the_package_imports_cleanly_without_the_legacy_directory(tmp_path: Path) -> None:
  """The strongest form: import the package from a directory where ``legacy/`` is not on the path."""
  result = subprocess.run(
    [sys.executable, "-c", "import csc, csc.models.build, csc.data.pipeline; print('ok')"],
    capture_output=True,
    text=True,
    cwd=tmp_path,
    check=False,
  )
  assert result.returncode == 0, result.stderr
  assert result.stdout.strip() == "ok"


# --------------------------------------------------------------------------- device ownership


def test_only_the_launcher_names_a_device() -> None:
  """**Regression test for bug D1.**

  ``os.environ["CUDA_VISIBLE_DEVICES"] = "1"`` appeared at the top of six legacy files, which
  made fifteen of the node's sixteen cards unreachable and stopped any script from running twice
  concurrently.  Device selection is the launcher's job; a library that reads it cannot be run
  inside a pool.
  """
  offenders = []
  for path in python_files(PACKAGE):
    relative = str(path.relative_to(ROOT))
    if any(relative.startswith(owner) for owner in DEVICE_OWNERS):
      continue
    if "CUDA_VISIBLE_DEVICES" in path.read_text():
      offenders.append(relative)
  assert not offenders, f"these modules name a device outside the launcher: {offenders}"


def test_the_library_does_not_set_device_environment_variables() -> None:
  """Reading one is a smell; *writing* one from inside the library is bug D1 exactly."""
  offenders = []
  for path in python_files(PACKAGE):
    relative = str(path.relative_to(ROOT))
    if any(relative.startswith(owner) for owner in DEVICE_OWNERS):
      continue
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
      # os.environ["..."] = ... anywhere outside the launcher.
      if isinstance(node, ast.Assign):
        for target in node.targets:
          if (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Attribute)
            and target.value.attr == "environ"
          ):
            offenders.append(f"{relative}:{node.lineno}")
  assert not offenders, f"these modules mutate the environment: {offenders}"


# --------------------------------------------------------------------------- the legacy README


def test_the_legacy_directory_explains_itself() -> None:
  """Code kept without a reason becomes code nobody dares delete."""
  readme = ROOT / "legacy" / "README.md"
  assert readme.is_file(), "legacy/ must say why it is still here"
  body = readme.read_text()
  for expected in ("numerical reference", "physics", "regression tests"):
    assert expected in body, f"legacy/README.md does not mention the {expected}"


@pytest.mark.parametrize("path", ["legacy/src", "legacy/pre_processing"])
def test_the_legacy_code_is_still_present(path: str) -> None:
  """It is the evidence behind several bug reports; deleting it would leave those unfalsifiable."""
  assert (ROOT / path).is_dir()
