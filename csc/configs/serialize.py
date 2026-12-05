"""Config serialisation, reconstruction and stable hashing.

Every run writes ``config.json``: the fully resolved configuration, human-readable, and sufficient
to rebuild the exact objects that produced the run.  Three requirements shape the design.

**Readability.**  ``config.json`` is the first thing anyone opens when asking "what was this run?".
Tuples are therefore written as plain JSON arrays rather than tagged objects, and the only
machinery visible in the output is a ``__type__`` key on polymorphic nodes.

**Exact reconstruction.**  ``from_dict(to_dict(cfg)) == cfg``, including tuple-vs-list identity --
which matters because configs are hashed and used as dictionary keys, and ``(1, 2) != [1, 2]``.
Polymorphic fields (a ``ScheduleConfig`` that is really a ``CosineSchedule``) carry ``__type__``
so the right subclass is rebuilt.

**Stable hashing.**  :func:`config_hash` is invariant to field declaration order and to dict
insertion order, and changes whenever any value changes.  It becomes part of the run id, so
relaunching an identical config is detectable and a sweep can skip it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import types
import typing
from pathlib import Path
from typing import Any, TypeVar

__all__ = [
  "TYPE_KEY",
  "config_hash",
  "from_dict",
  "from_json",
  "read_json",
  "to_dict",
  "to_json",
  "write_json",
]

#: Key carrying the fully qualified class name of a serialised dataclass.
TYPE_KEY = "__type__"

T = TypeVar("T")

_HASH_LENGTH = 8


# --------------------------------------------------------------------------- writing


def to_dict(obj: Any, *, include_types: bool = True) -> Any:
  """Recursively convert a config into JSON-compatible primitives.

  Args:
      obj: a dataclass instance, or any nested combination of dataclasses, mappings, sequences
          and scalars.
      include_types: emit ``__type__`` on dataclass nodes.  Turn it off for a diff-friendly dump;
          the result is then not reconstructible for polymorphic fields.
  """
  if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
    payload: dict[str, Any] = {}
    if include_types:
      payload[TYPE_KEY] = f"{type(obj).__module__}.{type(obj).__qualname__}"
    for field in dataclasses.fields(obj):
      payload[field.name] = to_dict(getattr(obj, field.name), include_types=include_types)
    return payload
  if isinstance(obj, dict):
    return {str(k): to_dict(v, include_types=include_types) for k, v in obj.items()}
  if isinstance(obj, (list, tuple, set, frozenset)):
    items = sorted(obj, key=repr) if isinstance(obj, (set, frozenset)) else obj
    return [to_dict(v, include_types=include_types) for v in items]
  if isinstance(obj, Path):
    return str(obj)
  if obj is None or isinstance(obj, (str, bool, int, float)):
    return obj
  raise TypeError(
    f"cannot serialise {type(obj).__name__}: configs must contain only dataclasses, "
    "mappings, sequences and scalars"
  )


def to_json(obj: Any, *, indent: int | None = 2) -> str:
  """Serialise a config to JSON text."""
  return json.dumps(to_dict(obj), indent=indent, sort_keys=False)


def write_json(obj: Any, path: str | Path) -> Path:
  """Write ``config.json`` (creating parent directories)."""
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(to_json(obj) + "\n")
  return path


# --------------------------------------------------------------------------- reading


def _resolve(qualname: str) -> type:
  """Import the class named by a ``module.QualName`` string."""
  module_name, _, attr_path = qualname.rpartition(".")
  if not module_name:
    raise ValueError(f"{TYPE_KEY} must be fully qualified, got {qualname!r}")
  try:
    obj: Any = importlib.import_module(module_name)
  except ImportError as exc:
    raise ValueError(f"cannot import module for {qualname!r}: {exc}") from exc
  for part in attr_path.split("."):
    try:
      obj = getattr(obj, part)
    except AttributeError as exc:
      raise ValueError(f"cannot resolve {qualname!r}: {exc}") from exc
  if not isinstance(obj, type):
    raise ValueError(f"{qualname!r} resolves to {obj!r}, which is not a class")
  return obj


def _field_types(cls: type) -> dict[str, Any]:
  """Resolved annotations for a dataclass, tolerating unresolvable forward references."""
  try:
    return typing.get_type_hints(cls)
  except Exception:  # pragma: no cover - defensive; TYPE_CHECKING-only names in a subclass
    return {field.name: field.type for field in dataclasses.fields(cls)}


def _coerce(value: Any, annotation: Any) -> Any:
  """Rebuild ``value`` under ``annotation``, restoring tuples and nested dataclasses.

  JSON has no tuples, but configs must stay hashable, so a list read back into a field declared
  as ``tuple[...]`` is converted.  Without this, a round-tripped config would be unhashable and
  would compare unequal to the original.
  """
  origin = typing.get_origin(annotation)

  if origin in (typing.Union, types.UnionType):
    args = [a for a in typing.get_args(annotation) if a is not type(None)]
    if value is None:
      return None
    # Try each member; the first that round-trips without raising wins.  Config unions are
    # small and unambiguous (``tuple[...] | None``, ``float | None``), so this is not fragile.
    for arg in args:
      try:
        return _coerce(value, arg)
      except (TypeError, ValueError):
        continue
    return value

  if origin is tuple and isinstance(value, (list, tuple)):
    args = typing.get_args(annotation)
    if len(args) == 2 and args[1] is Ellipsis:  # tuple[X, ...]
      return tuple(_coerce(v, args[0]) for v in value)
    if args:  # tuple[X, Y, Z]
      return tuple(_coerce(v, a) for v, a in zip(value, args, strict=False))
    return tuple(value)

  if origin in (list, typing.List) and isinstance(value, list):  # noqa: UP006
    args = typing.get_args(annotation)
    return [_coerce(v, args[0]) for v in value] if args else value

  if isinstance(value, dict) and TYPE_KEY in value:
    return from_dict(value)

  if (
    isinstance(value, dict)
    and isinstance(annotation, type)
    and dataclasses.is_dataclass(annotation)
  ):
    return from_dict(value, annotation)

  return value


#: Legacy optional fields removed during publication cleanup that may still appear in saved
#: ``config.json`` files alongside trained checkpoints. Ignored on load for compatibility.
_LEGACY_IGNORED_FIELDS: dict[str, frozenset[str]] = {
  "ConditioningConfig": frozenset({"lora_rank"}),
  "ViTConfig": frozenset({"resampler_latents", "resampler_depth", "xattn_every"}),
}


def from_dict(data: dict[str, Any], cls: type[T] | None = None) -> T:
  """Rebuild a config from :func:`to_dict` output.

  Args:
      data: the serialised mapping.
      cls: the class to build.  Optional when ``data`` carries ``__type__``; when both are given,
          ``__type__`` wins, because it names the concrete subclass while ``cls`` may be the
          abstract base a field was declared with.
  """
  if not isinstance(data, dict):
    raise TypeError(f"expected a mapping, got {type(data).__name__}")

  target = _resolve(data[TYPE_KEY]) if TYPE_KEY in data else cls
  if target is None:
    raise ValueError(
      f"cannot reconstruct: no {TYPE_KEY} in the payload and no class given (keys: {sorted(data)})"
    )
  if not dataclasses.is_dataclass(target):
    raise TypeError(f"{target.__name__} is not a dataclass")

  known = {field.name for field in dataclasses.fields(target)}
  ignored = _LEGACY_IGNORED_FIELDS.get(target.__name__, frozenset())
  unknown = set(data) - known - ignored - {TYPE_KEY}
  if unknown:
    raise ValueError(
      f"unknown field(s) for {target.__name__}: {', '.join(sorted(unknown))}. "
      f"Known fields: {', '.join(sorted(known))}"
    )

  hints = _field_types(target)
  kwargs = {
    name: _coerce(value, hints.get(name, Any))
    for name, value in data.items()
    if name != TYPE_KEY and name not in ignored
  }
  return target(**kwargs)  # type: ignore[return-value]


def from_json(text: str, cls: type[T] | None = None) -> T:
  """Rebuild a config from JSON text."""
  return from_dict(json.loads(text), cls)


def read_json(path: str | Path, cls: type[T] | None = None) -> T:
  """Rebuild a config from a ``config.json`` file."""
  return from_json(Path(path).read_text(), cls)


# --------------------------------------------------------------------------- hashing


def canonical_json(obj: Any) -> str:
  """A canonical serialisation: sorted keys, no insignificant whitespace.

  Two configs that differ only in field declaration order or dict insertion order produce
  identical text, which is what makes the hash a usable identity.
  """
  return json.dumps(to_dict(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


#: Fields added after runs already existed, with a default that reproduces the old behaviour.
#: When such a field is at its default it is left out of the hash, so adding an opt-in option does
#: not rename every existing run (which made ``csc-sweep --resume`` retrain finished work).
#: Add a field here ONLY if its default value means "behave exactly as before the field existed".
HASH_TRANSPARENT_DEFAULTS: dict[str, Any] = {
  "pilot_subset": None,
  "eval_detector_noise": False,
}


def _drop_transparent_defaults(data: Any) -> Any:
  if isinstance(data, dict):
    return {
      k: _drop_transparent_defaults(v)
      for k, v in data.items()
      if not (k in HASH_TRANSPARENT_DEFAULTS and v == HASH_TRANSPARENT_DEFAULTS[k])
    }
  if isinstance(data, list):
    return [_drop_transparent_defaults(v) for v in data]
  return data


def config_hash(obj: Any, *, length: int = _HASH_LENGTH) -> str:
  """A short, stable, content-addressed identifier for a config.

  Used in run directory names, so an identical relaunch is recognisable and a sweep can skip
  work it has already done.  Fields listed in :data:`HASH_TRANSPARENT_DEFAULTS` are ignored
  while at their default.
  """
  canonical = json.dumps(
    _drop_transparent_defaults(to_dict(obj)),
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=True,
  )
  digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
  return digest[:length]
