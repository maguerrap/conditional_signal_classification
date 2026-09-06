"""Tests for :mod:`csc.registry`."""

from __future__ import annotations

import pytest

from csc.registry import DATASETS, EVALS, MODELS, Registry


@pytest.fixture
def reg() -> Registry[str]:
  return Registry("widget")


def test_register_and_get(reg: Registry[str]) -> None:
  @reg.register("alpha")
  class Alpha:
    pass

  assert reg.get("alpha") is Alpha
  assert "alpha" in reg
  assert len(reg) == 1


def test_decorator_returns_the_object_unchanged(reg: Registry[str]) -> None:
  """The decorator must be transparent, or stacking it with @dataclass breaks."""

  def fn() -> int:
    return 3

  assert reg.register("fn")(fn) is fn


def test_duplicate_registration_raises(reg: Registry[str]) -> None:
  reg.add("alpha", "first")
  with pytest.raises(KeyError, match="duplicate widget 'alpha'"):
    reg.add("alpha", "second")
  assert reg.get("alpha") == "first", "the original entry must survive a failed overwrite"


def test_unknown_name_suggests_close_matches(reg: Registry[str]) -> None:
  reg.add("shufflenet", "a")
  reg.add("resnet18_gn", "b")
  with pytest.raises(KeyError) as excinfo:
    reg.get("shuflenet")
  message = str(excinfo.value)
  assert "unknown widget" in message
  assert "Did you mean" in message
  assert "shufflenet" in message


def test_unknown_name_lists_available_when_nothing_is_close(reg: Registry[str]) -> None:
  reg.add("cnn", "a")
  with pytest.raises(KeyError, match="Available: cnn"):
    reg.get("zzzzzzzz")


def test_empty_registry_error_is_still_useful(reg: Registry[str]) -> None:
  with pytest.raises(KeyError, match=r"nothing registered yet"):
    reg.get("anything")


def test_names_are_sorted(reg: Registry[str]) -> None:
  """Sorted order keeps pytest parameterisation stable across runs and machines."""
  for name in ("vit", "cnn", "swin", "resnet18_gn"):
    reg.add(name, name)
  assert reg.names() == ["cnn", "resnet18_gn", "swin", "vit"]
  assert list(reg) == reg.names()


def test_items_returns_a_copy(reg: Registry[str]) -> None:
  reg.add("cnn", "a")
  snapshot = reg.items()
  snapshot["cnn"] = "mutated"  # type: ignore[index]
  assert reg.get("cnn") == "a"


@pytest.mark.parametrize("bad", ["", " ", "cnn ", " cnn"])
def test_bad_names_rejected(reg: Registry[str], bad: str) -> None:
  with pytest.raises(ValueError, match="non-empty and unpadded"):
    reg.register(bad)


def test_module_level_registries_are_distinct() -> None:
  """MODELS/DATASETS/EVALS must not share state."""
  assert MODELS is not DATASETS is not EVALS
  assert repr(MODELS).startswith("Registry('model'")
  assert repr(DATASETS).startswith("Registry('dataset'")
  assert repr(EVALS).startswith("Registry('eval'")


# --------------------------------------------------------------------------- generalisation splits


def test_the_two_heldout_studies_are_disjoint() -> None:
  """**The property that keeps two claims from being reported as one.**

  "Generalises to unseen turbulence" means something different for a gap in the middle of the
  range than for the strongest levels a receiver will ever meet.  If the two held-out sets shared
  a level, a model scored on both would have its interpolation and extrapolation numbers driven
  partly by the same data, and the comparison between them would be meaningless.
  """
  from csc.data.registry import heldout_sets

  interpolation, extrapolation = heldout_sets()
  assert interpolation and extrapolation
  assert not set(interpolation) & set(extrapolation)


def test_extrapolation_holds_out_the_strongest_levels() -> None:
  """That is what makes it extrapolation rather than another interior gap."""
  from csc.data.registry import CN2_GRID, heldout_sets

  _, extrapolation = heldout_sets()
  assert set(extrapolation) == set(sorted(CN2_GRID)[-len(extrapolation) :])


def test_interpolation_holds_out_interior_levels() -> None:
  """A held-out level at the edge of the range is extrapolation wearing the wrong label."""
  from csc.data.registry import CN2_GRID, heldout_sets

  interpolation, _ = heldout_sets()
  ordered = sorted(CN2_GRID)
  for level in interpolation:
    assert ordered[0] < level < ordered[-1], f"{level:g} is not interior to the grid"


@pytest.mark.parametrize("study", ["interp", "extrap"])
def test_training_and_test_views_of_a_study_never_overlap(study: str) -> None:
  """The held-out levels must be exactly the ones training excludes, or the study leaks."""
  from csc.data.registry import heldout_sets
  from csc.registry import DATASETS

  interpolation, extrapolation = heldout_sets()
  held = interpolation if study == "interp" else extrapolation

  train = DATASETS.get(f"lg15/res100_bin5/train/cn2_{study}_holdout")
  test = DATASETS.get(f"lg15/res100_bin5/test/cn2_{study}_only")

  assert set(train.exclude_cn2) == set(held)
  assert set(test.only_cn2) == set(held)


@pytest.mark.parametrize("study", ["interp", "extrap"])
def test_both_studies_are_registered_for_every_resolution(study: str) -> None:
  from csc.registry import DATASETS

  prefixes = {n.rsplit("/", 2)[0] for n in DATASETS.names() if n.startswith("lg15/")}
  for prefix in prefixes:
    for name in (
      f"{prefix}/train/cn2_{study}_holdout",
      f"{prefix}/val/cn2_{study}_holdout",
      f"{prefix}/test/cn2_{study}_only",
    ):
      assert name in DATASETS, f"{name} is missing"
