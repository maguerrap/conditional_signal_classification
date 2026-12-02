"""Tests for the output heads and the symbol/mode-bit codec."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from csc.alphabet import class_bit_table, class_labels, num_classes_for
from csc.models.heads import symbol_to_modes
from csc.testing.fixtures import CLASS_BITS, MODES, NUM_CLASSES

# --------------------------------------------------------------------------- heads and codec


def test_class_table_matches_the_dataset_convention() -> None:
  """A permuted table would silently relabel every confusion matrix ever produced."""
  np.testing.assert_array_equal(class_bit_table(len(MODES)), CLASS_BITS)
  assert len(class_labels(len(MODES))) == NUM_CLASSES
  # Rendered in *mode order*, matching the companion note's Appendix B.2: it writes
  # ``U(0,1) => 1000``, and (0,1) is the first mode of the basis, so class 0 reads "1000".
  # The bit table was always in mode order; only this rendering used to write it backwards.
  assert class_labels(len(MODES))[0] == "1000"
  assert class_labels(len(MODES))[-1] == "1111"


def test_labels_read_in_mode_order() -> None:
  """The label strings are confusion-matrix axis labels, so they have to mean what the paper means.

  Character ``i`` of the label is mode ``i`` of the basis.  A figure in the note and a figure from
  this code must agree about what "0110" denotes, or the two cannot be compared at all.
  """
  labels = class_labels(len(MODES))
  for index, label in enumerate(labels):
    assert label == "".join(str(int(b)) for b in CLASS_BITS[index])


def test_symbol_to_modes_roundtrips() -> None:
  np.testing.assert_array_equal(
    np.asarray(symbol_to_modes(jnp.arange(NUM_CLASSES), len(MODES))), CLASS_BITS
  )


@pytest.mark.parametrize("num_modes", [1, 2, 3, 4, 6])
def test_the_alphabet_is_derived_from_the_mode_count(num_modes: int) -> None:
  """Nothing hardcodes 15.  The alphabet is the non-empty subsets of however many modes there are."""
  table = class_bit_table(num_modes)
  assert num_classes_for(num_modes) == 2**num_modes - 1
  assert table.shape == (2**num_modes - 1, num_modes)
  assert not (table.sum(axis=1) == 0).any(), "the all-zero word is not a transmittable symbol"
  assert len({tuple(row) for row in table}) == len(table), "symbols must be distinct"


def test_a_mode_count_below_one_is_rejected() -> None:
  with pytest.raises(ValueError, match="num_modes"):
    class_bit_table(0)
