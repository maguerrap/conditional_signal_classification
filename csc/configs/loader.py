"""Load a Python config file and apply typed command-line overrides.

A config file is a plain module exposing ``get_config() -> ExperimentConfig``.  Being python, it
can import a base config, mutate it with ``dataclasses.replace``, compute derived values, and loop
to build a sweep -- none of which a YAML dialect does without inventing a language.

Overrides are dotted and **typed against the dataclass field they target**::

    csc-train --config configs/experiments/vit.py --cfg.optim.schedule.peak=3e-4

``3e-4`` becomes a ``float`` because the field is annotated ``float``; ``--cfg.train.seed=1.5``
is refused rather than silently truncated; and ``--cfg.optim.lr=...`` is refused too, because
``lr`` is a derived property, not a field.  An unknown path is always an error: a typo that
silently does nothing is the worst possible outcome for a sweep, since every job then runs the
same configuration while appearing to differ.
"""

from __future__ import annotations

import dataclasses
import difflib
import importlib.util
import json
import sys
import types
import typing
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TypeVar

__all__ = [
  "OVERRIDE_PREFIX",
  "apply_override",
  "apply_overrides",
  "load_config",
  "load_module",
  "parse_override_args",
]

#: Command-line prefix identifying a config override.
OVERRIDE_PREFIX = "--cfg."

#: Entrypoint every config file must expose.
CONFIG_ENTRYPOINT = "get_config"

#: Entrypoint a sweep file must expose.
SWEEP_ENTRYPOINT = "get_sweep"

T = TypeVar("T")


# --------------------------------------------------------------------------- module loading


def load_module(path: str | Path) -> types.ModuleType:
  """Import a ``.py`` file as an anonymous module.

  The module is registered in ``sys.modules`` under a name derived from its path, so that
  dataclasses defined inside it can be pickled and so that ``__type__`` round-tripping can
  resolve them.
  """
  path = Path(path).resolve()
  if not path.is_file():
    raise FileNotFoundError(f"config file not found: {path}")
  if path.suffix != ".py":
    raise ValueError(f"config files must be python, got {path.name}")

  module_name = "csc_config_" + path.stem
  spec = importlib.util.spec_from_file_location(module_name, path)
  if spec is None or spec.loader is None:  # pragma: no cover - defensive
    raise ImportError(f"cannot load config module from {path}")

  module = importlib.util.module_from_spec(spec)
  sys.modules[module_name] = module

  # Both the config file's own directory and its parent go on the path, so a file can import a
  # sibling (`import vit_small`) and a shared helper one level up (`import _base`).  Without the
  # parent, a sweep in `configs/sweeps/` could not reach `configs/_base.py` -- and would appear
  # to work anyway whenever an experiment config had already imported it earlier in the same
  # process, which is an order-dependent failure waiting to happen.
  search = [str(path.parent), str(path.parent.parent)]
  added = [entry for entry in search if entry not in sys.path]
  for entry in reversed(added):
    sys.path.insert(0, entry)
  try:
    spec.loader.exec_module(module)
  except Exception:
    sys.modules.pop(module_name, None)
    raise
  finally:
    for entry in added:
      sys.path.remove(entry)
  return module


def _call_entrypoint(path: str | Path, entrypoint: str) -> Any:
  module = load_module(path)
  factory = getattr(module, entrypoint, None)
  if factory is None:
    available = [n for n in vars(module) if not n.startswith("_") and callable(vars(module)[n])]
    raise AttributeError(
      f"{Path(path).name} defines no {entrypoint}(); it must expose "
      f"`def {entrypoint}()`. Found: {', '.join(sorted(available)) or '(nothing callable)'}"
    )
  if not callable(factory):
    raise TypeError(f"{Path(path).name}:{entrypoint} is not callable")
  return factory()


# --------------------------------------------------------------------------- override parsing


def parse_override_args(argv: list[str]) -> tuple[dict[str, str], list[str]]:
  """Split ``--cfg.path=value`` arguments out of an argv list.

  Returns the overrides and the remaining arguments, so a caller can hand the rest to argparse.
  """
  overrides: dict[str, str] = {}
  rest: list[str] = []
  index = 0
  while index < len(argv):
    arg = argv[index]
    if arg.startswith(OVERRIDE_PREFIX):
      body = arg[len(OVERRIDE_PREFIX) :]
      if "=" in body:
        key, _, value = body.partition("=")
      else:
        # `--cfg.a.b value` form.
        key = body
        index += 1
        if index >= len(argv):
          raise ValueError(f"override {arg} has no value")
        value = argv[index]
      if not key:
        raise ValueError(f"override {arg!r} has an empty path")
      if key in overrides:
        raise ValueError(f"override {key!r} given more than once")
      overrides[key] = value
    else:
      rest.append(arg)
    index += 1
  return overrides, rest


# --------------------------------------------------------------------------- value coercion


_TRUE = {"true", "yes", "1", "on"}
_FALSE = {"false", "no", "0", "off"}


def _coerce_scalar(raw: str, annotation: Any, path: str) -> Any:
  """Convert a command-line string to the type its target field declares."""
  origin = typing.get_origin(annotation)

  if origin is typing.Literal:
    allowed = typing.get_args(annotation)
    for option in allowed:
      if raw == str(option):
        return option
    raise ValueError(f"{path}: {raw!r} is not one of {', '.join(map(str, allowed))}")

  if origin in (typing.Union, types.UnionType):
    args = typing.get_args(annotation)
    if raw.lower() in ("none", "null") and type(None) in args:
      return None
    errors = []
    for arg in args:
      if arg is type(None):
        continue
      try:
        return _coerce_scalar(raw, arg, path)
      except ValueError as exc:
        errors.append(str(exc))
    raise ValueError(f"{path}: cannot parse {raw!r} as {annotation} ({'; '.join(errors)})")

  if origin in (tuple, list):
    args = typing.get_args(annotation)
    item_type = args[0] if args else str
    text = raw.strip()
    if text.startswith("[") or text.startswith("("):
      text = text[1:-1]
    items = [part.strip() for part in text.split(",") if part.strip()]
    values = [_coerce_scalar(item, item_type, path) for item in items]
    return tuple(values) if origin is tuple else values

  if annotation is bool:
    if raw.lower() in _TRUE:
      return True
    if raw.lower() in _FALSE:
      return False
    raise ValueError(f"{path}: {raw!r} is not a boolean (try true/false)")

  if annotation is int:
    try:
      return int(raw)
    except ValueError:
      raise ValueError(f"{path}: {raw!r} is not an integer") from None

  if annotation is float:
    try:
      return float(raw)
    except ValueError:
      raise ValueError(f"{path}: {raw!r} is not a number") from None

  if annotation is str:
    return raw

  if isinstance(annotation, type) and dataclasses.is_dataclass(annotation):
    from csc.configs.serialize import from_dict

    try:
      payload = json.loads(raw)
    except json.JSONDecodeError:
      raise ValueError(
        f"{path} is a {annotation.__name__}; override a leaf field instead, or pass JSON"
      ) from None
    return from_dict(payload, annotation)

  # Unannotated or exotic: fall back to JSON, then to the raw string.
  try:
    return json.loads(raw)
  except json.JSONDecodeError:
    return raw


# --------------------------------------------------------------------------- applying


def _field_hints(obj: Any) -> dict[str, Any]:
  try:
    return typing.get_type_hints(type(obj))
  except Exception:  # pragma: no cover - defensive
    return {f.name: f.type for f in dataclasses.fields(obj)}


def apply_override(config: T, dotted: str, raw: str) -> T:
  """Return a copy of ``config`` with the field at ``dotted`` set from ``raw``."""
  head, _, tail = dotted.partition(".")

  if not dataclasses.is_dataclass(config):
    raise ValueError(f"cannot descend into {type(config).__name__} for override {dotted!r}")

  names = {field.name for field in dataclasses.fields(config)}
  if head not in names:
    close = difflib.get_close_matches(head, names, n=3, cutoff=0.4)
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    raise ValueError(
      f"unknown config field {head!r} on {type(config).__name__}.{hint} "
      f"Available: {', '.join(sorted(names))}"
    )

  current = getattr(config, head)
  if tail:
    new_value: Any = apply_override(current, tail, raw)
  else:
    new_value = _coerce_scalar(raw, _field_hints(config).get(head, Any), dotted)

  return dataclasses.replace(config, **{head: new_value})  # type: ignore[type-var]


def apply_overrides(config: T, overrides: dict[str, str]) -> T:
  """Apply every override in turn.

  Applied in sorted order so the result does not depend on command-line ordering, which keeps a
  config hash reproducible for the same set of flags however they were typed.
  """
  for dotted in sorted(overrides):
    config = apply_override(config, dotted, overrides[dotted])
  return config


# --------------------------------------------------------------------------- public API


def load_config(path: str | Path, overrides: dict[str, str] | None = None) -> Any:
  """Load an experiment config from a python file -- or a resolved ``.json`` -- and override it.

  Validation runs twice by construction: once inside the config file's own
  ``ExperimentConfig(...)`` call, and again after each override, because
  ``dataclasses.replace`` re-invokes ``__post_init__``.  An override that produces an invalid
  combination therefore fails here, not during training.

  JSON is accepted because that is what a sweep hands to each of its jobs.  Passing a hundred
  ``--cfg.`` overrides on the command line instead would work, and would also mean the only
  record of what ran is a command line nobody can reconstruct correctly six months later.
  """
  if Path(path).suffix == ".json":
    from csc.configs.serialize import read_json

    config = read_json(path)
  else:
    config = _call_entrypoint(path, CONFIG_ENTRYPOINT)
  if overrides:
    config = apply_overrides(config, overrides)
  return config


def load_sweep(path: str | Path, overrides: dict[str, str] | None = None) -> list[Any]:
  """Load a sweep -- a list of experiment configs -- from a python file.

  Overrides are applied to every config in the sweep, which is how a whole sweep is re-run at a
  different resolution or batch size without editing the file.
  """
  configs = _call_entrypoint(path, SWEEP_ENTRYPOINT)
  if not isinstance(configs, (list, tuple)) or not configs:
    raise TypeError(
      f"{Path(path).name}:{SWEEP_ENTRYPOINT}() must return a non-empty list of configs, "
      f"got {type(configs).__name__}"
    )
  configs = list(configs)
  if overrides:
    configs = [apply_overrides(config, overrides) for config in configs]

  names = [getattr(config, "name", None) for config in configs]
  duplicates = {name for name in names if names.count(name) > 1}
  if duplicates:
    raise ValueError(
      f"sweep contains duplicate run names: {', '.join(sorted(map(str, duplicates)))}. "
      "Runs would overwrite each other's directories."
    )
  return configs


def replay_for_side_effects(paths: Iterable[str | Path]) -> list[str]:
  """Execute config files for what they *register*, ignoring what they return.

  A resolved ``config.json`` carries a configuration's values but not its side effects, and a
  config file may register dataset names of its own -- anything generated locally does, because
  the shipped registry only knows the datasets the project ships.  Those names appear in
  ``data.dataset`` and ``eval.datasets``, so they have to be resolvable in whatever process reads
  the JSON back, or the run dies with a ``KeyError`` naming a dataset it trained on happily.

  Importing is not enough.  Registration usually lives in the *data* config, which is only loaded
  when the experiment's entrypoint runs -- so the entrypoint is called.  Both entrypoints are
  tried, because a sweep file and an experiment file are equally plausible things to be pointed
  at, and either one reaches the registrations behind it.

  Returns a list of human-readable problems; an empty list means everything replayed.
  """
  problems: list[str] = []
  for path in paths:
    path = Path(path)
    if not path.is_file():
      problems.append(f"{path}: not found")
      continue
    errors = []
    for entrypoint in (CONFIG_ENTRYPOINT, SWEEP_ENTRYPOINT):
      try:
        _call_entrypoint(path, entrypoint)
      except Exception as exc:
        errors.append(f"{entrypoint}(): {type(exc).__name__}: {exc}")
      else:
        errors = []
        break
    if errors:
      problems.append(f"{path}: " + "; ".join(errors))
  return problems
