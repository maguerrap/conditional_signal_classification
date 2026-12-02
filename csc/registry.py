"""A small typed registry, and the named registries the rest of the package uses.

Registries exist here for one concrete reason: they let the test suite enumerate everything that
exists.  ``tests/test_models_shapes.py`` parameterises over ``MODELS.names()`` rather than a
hand-maintained list, so a backbone added in three months inherits the shape, determinism and
conditioning tests without anyone remembering to wire it up.  The same trick keeps
``test_all_shipped_configs_load`` honest as the config directory grows.

Nothing here imports JAX; registration happens through module-level decorators in
:mod:`csc.configs` and :mod:`csc.data`, which are themselves import-clean.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable, Iterator, Mapping
from typing import Generic, TypeVar

T = TypeVar("T")

__all__ = ["DATASETS", "EVALS", "MODELS", "Registry"]


class Registry(Generic[T]):
  """A name -> object mapping that refuses silent overwrites.

  Registration is what lets the test suite parameterise over every model or dataset in existence
  without a hand-maintained list, and a duplicate name is always a mistake -- two things answering
  to one name means one of them is unreachable.

  Attributes:
    kind: what is being registered, used in error messages ("model", "dataset").
  """

  def __init__(self, kind: str) -> None:
    """Create an empty registry.

    Args:
      kind: what is being registered, used in error messages.
    """
    self._kind = kind
    self._items: dict[str, T] = {}

  def register(self, name: str) -> Callable[[T], T]:
    """Return a decorator registering its argument under ``name``.

    Args:
      name: the key to register under.

    Returns:
      A decorator that registers and returns its argument unchanged.
    """
    if not name or name.strip() != name:
      raise ValueError(f"{self._kind} name must be non-empty and unpadded, got {name!r}")

    def decorator(obj: T) -> T:
      """Register ``obj`` under the captured name.

      Args:
        obj: the object being decorated.

      Returns:
        ``obj`` unchanged, so the decorated name still binds to it.
      """
      self.add(name, obj)
      return obj

    return decorator

  def add(self, name: str, obj: T) -> None:
    """Register ``obj`` under ``name``.

    Args:
      name: the key to register under.
      obj: the object to register.

    Raises:
      KeyError: if the name is already taken.
    """
    if name in self._items:
      raise KeyError(
        f"duplicate {self._kind} {name!r}: already registered as "
        f"{self._items[name]!r}. Names must be unique across the whole package."
      )
    self._items[name] = obj

  def get(self, name: str) -> T:
    """Look up ``name``.

    Args:
      name: the key to look up.

    Returns:
      The registered object.

    Raises:
      KeyError: if unknown, with a did-you-mean hint and the available names.
    """
    try:
      return self._items[name]
    except KeyError:
      close = difflib.get_close_matches(name, self._items, n=3, cutoff=0.4)
      hint = f" Did you mean: {', '.join(close)}?" if close else ""
      available = ", ".join(self.names()) or "(nothing registered yet)"
      raise KeyError(f"unknown {self._kind} {name!r}.{hint} Available: {available}") from None

  def names(self) -> list[str]:
    """Every registered name.

    Returns:
      The names, sorted, so test parameterisation is deterministic.
    """
    return sorted(self._items)

  def items(self) -> Mapping[str, T]:
    """Read-only view of the contents.

    Returns:
      A mapping from name to registered object.
    """
    return dict(self._items)

  def __contains__(self, name: object) -> bool:
    """Whether ``name`` is registered.

    Args:
      name: the key to test.

    Returns:
      True when the name is present.
    """
    return name in self._items

  def __len__(self) -> int:
    """Number of registered objects."""
    return len(self._items)

  def __iter__(self) -> Iterator[str]:
    """Iterate over the registered names, sorted."""
    return iter(self.names())

  def __repr__(self) -> str:
    """Readable summary naming the kind and the count."""
    return f"Registry({self._kind!r}, {len(self._items)} entries)"


#: Model *config* classes, keyed by the short name used in experiment configs ("cnn", "vit", ...).
MODELS: Registry[type] = Registry("model")

#: Named datasets, e.g. "lg15/res100_bin5/train/all_cn2".
DATASETS: Registry[object] = Registry("dataset")

#: Named evaluation protocols, so every run can be scored with the same fixed comparison suite.
EVALS: Registry[object] = Registry("eval")
