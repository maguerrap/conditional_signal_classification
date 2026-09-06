"""Tests for the offline results reader.

The reader is what the analysis notebook imports, so these tests are as much about what it refuses
to pull in as about what it returns.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import h5py
import numpy as np
import pytest

from csc.eval.io import load_results, paired_correctness, pivot, scan, select
from csc.eval.predict import Predictions
from csc.eval.writer import ResultsWriter, write_predictions
from csc.testing.fixtures import fake_predictions


def test_the_offline_reader_never_imports_jax() -> None:
  """**The property the analysis notebook depends on.**

  Plots for a paper get made on a laptop against a synced runs/ directory.  An accidental JAX
  import here would break that quietly -- the module would still work on a machine that happens
  to have it installed.
  Pandas is on the list too, and not only for weight: it links ``pyarrow`` while grain links
  ``array_record``, and on some builds the two Arrow copies conflict badly enough to segfault the
  interpreter once both are loaded.  The reader returns plain arrays and ships its own
  ``select``/``pivot``, so nothing downstream needs a dataframe library either.
  """
  result = subprocess.run(
    [
      sys.executable,
      "-c",
      textwrap.dedent(
        """
                import sys
                import csc.eval.io  # noqa: F401
                heavy = sorted(
                    m for m in sys.modules
                    if m.split(".")[0]
                    in {"jax", "jaxlib", "flax", "optax", "orbax", "grain", "pandas", "pyarrow"}
                )
                print(",".join(heavy))
                """
      ),
    ],
    capture_output=True,
    text=True,
    check=True,
  )
  assert result.stdout.strip() == "", f"csc.eval.io pulled in {result.stdout.strip()}"


def test_scan_finds_runs_and_reports_their_attributes(tmp_path: Path) -> None:
  for name in ("run_a", "run_b"):
    with ResultsWriter(
      tmp_path / name / "eval" / "best" / "results.h5",
      attrs={"run_id": name, "model": "cnn", "conditioning": "film"},
    ) as writer:
      writer.write_scalars("d0", 1e-9, {"accuracy": 0.5})

  table = scan(tmp_path)
  assert table["run_id"].tolist() == ["run_a", "run_b"]
  assert set(table["model"]) == {"cnn"}


def test_many_runs_concatenate_into_one_table(tmp_path: Path) -> None:
  """Comparing thirty runs should be one stack, not thirty traversals of a group hierarchy."""
  paths = []
  for i, name in enumerate(("run_a", "run_b", "run_c")):
    path = tmp_path / name / "results.h5"
    with ResultsWriter(path, attrs={"run_id": name, "seed": i}) as writer:
      writer.write_scalars("d0", 1e-9, {"accuracy": 0.5 + 0.1 * i})
    paths.append(path)

  table = load_results(paths)
  assert len(table["value"]) == 3
  assert sorted(set(table["run_id"])) == ["run_a", "run_b", "run_c"]
  assert table["value"][table["run_id"] == "run_c"][0] == pytest.approx(0.7)


def test_runs_with_different_attributes_still_stack(tmp_path: Path) -> None:
  """A sweep accumulates attributes over time; the reader must not fail on the first mismatch."""
  older = tmp_path / "older.h5"
  with ResultsWriter(older, attrs={"run_id": "older", "model": "cnn"}) as writer:
    writer.write_scalars("d0", 1e-9, {"accuracy": 0.5})
  newer = tmp_path / "newer.h5"
  with ResultsWriter(newer, attrs={"run_id": "newer", "model": "vit", "scope": "same_cn2"}) as w:
    w.write_scalars("d0", 1e-9, {"accuracy": 0.6})

  table = load_results([older, newer])
  assert table["scope"].tolist() == ["", "same_cn2"]
  assert table["model"].tolist() == ["cnn", "vit"]


def test_reader_rejects_a_file_without_a_table(tmp_path: Path) -> None:
  path = tmp_path / "old.h5"
  with h5py.File(path, "w") as handle:
    handle.create_group("scalars")
  with pytest.raises(ValueError, match="no /table"):
    load_results(path)


def test_paired_correctness_refuses_mismatched_evaluation_sets(tmp_path: Path) -> None:
  """A paired test on two different sets would give a confident, meaningless p-value."""
  a = write_predictions(tmp_path / "a.h5", {"d0": fake_predictions(seed=0)})
  b = write_predictions(tmp_path / "b.h5", {"d0": fake_predictions(seed=1)})
  with pytest.raises(ValueError, match="the same evaluation set"):
    paired_correctness(a, b, "d0")


def test_paired_correctness_returns_alignable_arrays(tmp_path: Path) -> None:
  from csc.eval.metrics.bootstrap import mcnemar_test

  base = fake_predictions(seed=0)
  other = Predictions(
    logits=base.logits[:, ::-1].copy(),
    targets=base.targets,
    target_modes=base.target_modes,
    log_cn2=base.log_cn2,
    shard_id=base.shard_id,
    realization_id=base.realization_id,
  )
  a = write_predictions(tmp_path / "a.h5", {"d0": base})
  b = write_predictions(tmp_path / "b.h5", {"d0": other})

  correct_a, correct_b = paired_correctness(a, b, "d0")
  assert correct_a.shape == correct_b.shape
  assert mcnemar_test(correct_a, correct_b).p_value <= 1.0


# --------------------------------------------------------------------------- querying the table


def three_run_table(tmp_path: Path) -> list[Path]:
  paths = []
  for i, run in enumerate(("a", "b")):
    path = tmp_path / f"{run}.h5"
    with ResultsWriter(path, attrs={"run_id": run}) as writer:
      for cn2, accuracy in ((1e-9, 0.9 - 0.1 * i), (1e-8, 0.5 - 0.1 * i)):
        writer.write_scalars(f"d{cn2:.0e}", cn2, {"accuracy": accuracy, "ser": 1 - accuracy})
    paths.append(path)
  return paths


def test_select_filters_by_equality(tmp_path: Path) -> None:
  table = load_results(three_run_table(tmp_path))
  accuracy = select(table, metric="accuracy")
  assert set(accuracy["metric"]) == {"accuracy"}
  assert len(accuracy["value"]) == 4
  assert len(select(table, metric="accuracy", run_id="a")["value"]) == 2


def test_select_accepts_several_values(tmp_path: Path) -> None:
  table = load_results(three_run_table(tmp_path))
  assert set(select(table, metric=["accuracy", "ser"])["metric"]) == {"accuracy", "ser"}


def test_select_rejects_an_unknown_column(tmp_path: Path) -> None:
  """A typo should name the available columns, not silently return everything."""
  table = load_results(three_run_table(tmp_path))
  with pytest.raises(KeyError, match="no column 'metrics'"):
    select(table, metrics="accuracy")


def test_pivot_lays_runs_against_turbulence(tmp_path: Path) -> None:
  table = select(load_results(three_run_table(tmp_path)), metric="accuracy")
  cn2, runs, matrix = pivot(table)

  assert runs.tolist() == ["a", "b"]
  np.testing.assert_allclose(cn2, [1e-9, 1e-8])
  np.testing.assert_allclose(matrix, [[0.9, 0.8], [0.5, 0.4]])


def test_pivot_leaves_missing_combinations_as_nan(tmp_path: Path) -> None:
  """A sweep in progress genuinely has holes; a half-finished figure beats an exception."""
  paths = three_run_table(tmp_path)
  extra = tmp_path / "c.h5"
  with ResultsWriter(extra, attrs={"run_id": "c"}) as writer:
    writer.write_scalars("d1e-09", 1e-9, {"accuracy": 0.7})

  table = select(load_results([*paths, extra]), metric="accuracy")
  _, runs, matrix = pivot(table)
  assert runs.tolist() == ["a", "b", "c"]
  assert np.isnan(matrix[:, 2]).sum() == 1


def test_pivot_groups_turbulence_levels_that_agree_to_rounding(tmp_path: Path) -> None:
  """**Regression test.**

  Cn2 reaches this table through several code paths -- stored in a shard, averaged over samples,
  written, read back -- and one of them used to pass through float32, moving 4.4e-10 to
  4.39999980894612e-10.  Two runs that arrived by different routes then disagreed in the seventh
  digit, and pivoting produced two half-empty rows per level, which reads as missing data rather
  than as a rounding difference.
  """
  drifted = float(np.float32(4.4e-10))
  assert drifted != 4.4e-10, "the premise of this test is that these differ in the last digits"

  paths = []
  for run, cn2 in (("a", 4.4e-10), ("b", drifted)):
    path = tmp_path / f"{run}.h5"
    with ResultsWriter(path, attrs={"run_id": run}) as writer:
      writer.write_scalars("d0", cn2, {"accuracy": 0.5})
    paths.append(path)

  table = select(load_results(paths), metric="accuracy")
  levels, runs_out, matrix = pivot(table)

  assert len(levels) == 1, f"one physical level split into {len(levels)} rows"
  assert runs_out.tolist() == ["a", "b"]
  assert np.isfinite(matrix).all(), "both runs must land in the same row"


def test_pivot_still_separates_genuinely_different_levels(tmp_path: Path) -> None:
  """The tolerance must not collapse the turbulence grid itself."""
  path = tmp_path / "r.h5"
  with ResultsWriter(path, attrs={"run_id": "r"}) as writer:
    for cn2 in (4.4e-10, 4.4e-9, 4.4e-8):
      writer.write_scalars(f"d{cn2:.0e}", cn2, {"accuracy": 0.5})

  levels, _, _ = pivot(select(load_results(path), metric="accuracy"))
  assert len(levels) == 3


def test_pivot_absorbs_a_float32_round_trip(tmp_path: Path) -> None:
  """**Regression test.**

  The tolerance is set by how close two physically distinct turbulence levels can be -- adjacent
  grid points differ by a factor of about 1.4 -- not by float precision.  A 1e-6 tolerance was
  tight enough to split one level in two whenever results written before and after the float32
  fix were compared in the same table: the round trip through a log and back moves a value by
  about 2e-6, just over the line.
  """
  # The two values a real runs/ directory actually contained, read out of the files: the first
  # from an evaluation written before the float32 fix, the second after.  Reconstructing the
  # arithmetic here would pin the wrong thing -- the error compounds through a float32 mean over
  # every sample in the dataset, not through one conversion.
  degraded = 4.4000092458418294e-10
  exact = 4.4000000000000024e-10
  relative = abs(degraded - exact) / exact
  assert 1e-6 < relative < 1e-4, f"the premise: these differ by {relative:.1e}"

  paths = []
  for run, cn2 in (("old", degraded), ("new", exact)):
    path = tmp_path / f"{run}.h5"
    with ResultsWriter(path, attrs={"run_id": run}) as writer:
      writer.write_scalars("d0", cn2, {"accuracy": 0.5})
    paths.append(path)

  levels, runs_out, matrix = pivot(select(load_results(paths), metric="accuracy"))
  assert len(levels) == 1, f"a float32 round trip split one level into {len(levels)}"
  assert runs_out.tolist() == ["old", "new"] or runs_out.tolist() == ["new", "old"]
  assert np.isfinite(matrix).all()


def test_pivot_still_separates_adjacent_grid_levels(tmp_path: Path) -> None:
  """The other side: the loosened tolerance must not merge two real turbulence levels."""
  path = tmp_path / "r.h5"
  with ResultsWriter(path, attrs={"run_id": "r"}) as writer:
    for cn2 in (4.4e-9, 6.0e-9, 8.0e-9):
      writer.write_scalars(f"d{cn2:.1e}", cn2, {"accuracy": 0.5})

  levels, _, _ = pivot(select(load_results(path), metric="accuracy"))
  assert len(levels) == 3
