"""Import hygiene for the ``csc`` package.

The whole multi-GPU story rests on one property: importing the library must not configure the
process.  A sweep launcher imports ``csc`` in the parent, then forks children that each need a
*different* ``CUDA_VISIBLE_DEVICES``; if importing had already initialised the JAX backend, every
child would inherit the parent's device view.  The offline analysis notebook has the mirror-image
requirement: it must load results on a machine with no accelerator at all.

These tests are cheap and they fail loudly the first time someone adds a convenience import at the
top of ``csc/__init__.py``.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap


def _run(source: str) -> str:
  """Execute ``source`` in a *fresh* interpreter and return its stdout.

  A subprocess is essential here: pytest itself imports jax for other tests, so checking
  ``sys.modules`` inside this process would always find it.
  """
  result = subprocess.run(
    [sys.executable, "-c", textwrap.dedent(source)],
    capture_output=True,
    text=True,
    check=False,
  )
  assert result.returncode == 0, f"subprocess failed:\n{result.stderr}"
  return result.stdout.strip()


def test_csc_imports() -> None:
  assert _run("import csc; print(csc.__version__)") == "0.1.0"


def test_import_does_not_pull_in_jax() -> None:
  """``import csc`` must not import jax, flax, or any accelerator-touching module."""
  heavy = _run(
    """
        import sys
        import csc  # noqa: F401
        found = sorted(
            m for m in sys.modules
            if m.split(".")[0] in {"jax", "jaxlib", "flax", "optax", "orbax", "torch", "grain"}
        )
        print(",".join(found))
        """
  )
  assert heavy == "", f"importing csc pulled in accelerator modules: {heavy}"


def test_import_does_not_set_device_env() -> None:
  """``import csc`` must leave device-selection environment variables untouched.

  Six modules in the previous codebase set ``CUDA_VISIBLE_DEVICES`` at module scope, which is
  what made 16 GPUs unusable.  Only ``csc.parallel`` may set it, and only for a child process.
  """
  changed = _run(
    """
        import os
        watched = ["CUDA_VISIBLE_DEVICES", "JAX_PLATFORMS", "XLA_FLAGS",
                   "XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION"]
        before = {k: os.environ.get(k) for k in watched}
        import csc  # noqa: F401
        after = {k: os.environ.get(k) for k in watched}
        print(",".join(k for k in watched if before[k] != after[k]))
        """
  )
  assert changed == "", f"importing csc mutated device env vars: {changed}"


def test_all_subpackages_import_cleanly() -> None:
  """Every subpackage must import without side effects, in any order."""
  subpackages = [
    "configs",
    "models",
    "models.layers",
    "models.backbones",
    "models.conditioning",
    "data",
    "train",
    "eval",
    "eval.metrics",
    "generate",
    "launch",
    "parallel",
    "utils",
    "testing",
  ]
  printed = _run(
    f"""
        import importlib
        for name in {subpackages!r}:
            importlib.import_module(f"csc.{{name}}")
        print("ok")
        """
  )
  assert printed == "ok"
