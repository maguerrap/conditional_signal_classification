"""The symbol alphabet: what a class *is*.

Two constructions, chosen by a flag:

``subsets``
    A symbol is a non-empty subset of the ``M`` modes, so the alphabet is a ``2**M - 1`` code and a
    label is a bit pattern.  Bit error rate is defined, and the receiver does joint detection of
    overlapping beams.  This is what the companion note describes.

``dictionary``
    A symbol is one entry from a prescribed list.  One mode per character is classical OAM
    demultiplexing; arbitrary coefficient vectors cover constellations that are not a power set.

Nothing downstream assumes a power set, so both go through the same generator, loader and metrics.
Row order must match the generation loop or every confusion matrix is silently permuted -- hence
one definition here, shared by all of them.  Pure numpy, so the analysis path needs no JAX.
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np

__all__ = [
  "Alphabet",
  "AlphabetSpec",
  "class_bit_table",
  "class_labels",
  "dictionary_alphabet",
  "num_classes_for",
  "single_mode_alphabet",
  "subset_alphabet",
]

#: The four transmitted modes as ``(p, l)`` pairs, in the order the class bits index them.  Kept
#: here rather than in the generator so that decoding a label needs no solver installed.
DEFAULT_MODES: tuple[tuple[int, int], ...] = ((0, 1), (1, 4), (0, -6), (1, 9))

ALPHABET_KINDS = ("subsets", "dictionary")


def num_classes_for(num_modes: int) -> int:
  """Alphabet size of the subset code.

  Args:
    num_modes: how many modes the transmitter can switch on.

  Returns:
    ``2**num_modes - 1``, the non-empty subsets.

  Raises:
    ValueError: if ``num_modes`` is below one.
  """
  if num_modes < 1:
    raise ValueError(f"num_modes must be >= 1, got {num_modes}")
  return 2**num_modes - 1


def class_bit_table(num_modes: int) -> np.ndarray:
  """Mode-presence bits, one row per symbol.

  Row order reproduces the generation loop exactly -- ``itertools.product(range(2), repeat=M)``
  over ``(a_M, ..., a_1)``, skipping all-zero -- so a label stored on disk means the same thing
  everywhere it is read back.

  Args:
    num_modes: how many modes the transmitter can switch on.

  Returns:
    ``(2**M - 1, M)`` int8 array; column ``i`` is mode ``i`` of the basis.
  """
  num_classes_for(num_modes)  # validates
  rows = [bits[::-1] for bits in itertools.product(range(2), repeat=num_modes) if any(bits)]
  return np.array(rows, dtype=np.int8)


def class_labels(num_modes: int) -> list[str]:
  """Symbol names, one character per mode, in mode order.

  The leftmost character is the first mode, matching Appendix B.2 of the companion note
  (``U(0,1) => 1000``).  These are confusion-matrix axis labels, so a figure in the paper and one
  from this code must agree about what "0110" denotes.

  Args:
    num_modes: how many modes the transmitter can switch on.

  Returns:
    One label per symbol, in class-index order.
  """
  return ["".join(str(int(b)) for b in row) for row in class_bit_table(num_modes)]


@dataclasses.dataclass(frozen=True)
class Alphabet:
  """What the transmitter can send, and what a class label means.

  ``coefficients`` is the whole definition: row ``c`` is the complex weight of each mode in symbol
  ``c``, so the transmitted field is ``sum_i coefficients[c, i] * LG_i``.  Everything else follows.

  Attributes:
    kind: ``"subsets"`` or ``"dictionary"``.
    modes: the ``(p, l)`` pairs the coefficients index.
    coefficients: ``(C, M)`` complex weights, derived for a subset code and given for a dictionary.
    names: one name per class, for confusion axes and result files.
  """

  kind: str
  modes: tuple[tuple[int, int], ...]
  #: ``(C, M)`` complex weights.  Derived for ``subsets``; given outright for ``dictionary``.
  coefficients: np.ndarray
  #: Human-readable name per class, for confusion-matrix axes and result files.
  names: tuple[str, ...]

  def __post_init__(self) -> None:
    """Check the coefficient table against the modes and names.

    Raises:
      ValueError: if the kind is unknown, or the shapes disagree.
    """
    if self.kind not in ALPHABET_KINDS:
      raise ValueError(f"unknown alphabet kind {self.kind!r}; expected one of {ALPHABET_KINDS}")
    if self.coefficients.ndim != 2:
      raise ValueError(f"coefficients must be (C, M), got shape {self.coefficients.shape}")
    if self.coefficients.shape[1] != len(self.modes):
      raise ValueError(
        f"coefficients describe {self.coefficients.shape[1]} modes but {len(self.modes)} were given"
      )
    if len(self.names) != self.coefficients.shape[0]:
      raise ValueError(f"{len(self.names)} names for {self.coefficients.shape[0]} classes")
    if self.num_classes < 2:
      raise ValueError(
        f"an alphabet needs at least two symbols to classify between, got {self.num_classes}"
      )
    if np.isclose(np.abs(self.coefficients).sum(axis=1), 0).any():
      raise ValueError("a symbol with no energy in any mode cannot be transmitted")
    # Two identical rows are two labels for one physical beam: the classifier is then being
    # asked to distinguish something that carries no distinguishing information, and its
    # accuracy is capped below 1 for a reason nobody would look for.
    unique = {tuple(np.round(row, 12)) for row in self.coefficients}
    if len(unique) != self.num_classes:
      raise ValueError(
        "two symbols have identical coefficients, so they are the same beam under two "
        "labels; the classifier could not separate them even in vacuum"
      )

  @property
  def num_classes(self) -> int:
    """Number of transmittable symbols."""
    return int(self.coefficients.shape[0])

  @property
  def num_modes(self) -> int:
    """Number of modes the coefficients index."""
    return len(self.modes)

  @property
  def is_binary(self) -> bool:
    """Whether every coefficient is 0 or 1, so a symbol is a subset of modes.

    This decides whether *bit* error rate means anything.  A subset code has bits by construction
    and a single-mode dictionary has them one-hot; a constellation with complex amplitudes does
    not, and reporting a BER for it would invent a code the transmitter is not using.
    """
    values = self.coefficients
    return bool(np.all(np.isreal(values)) and np.all(np.isin(values.real, (0.0, 1.0))))

  def bits(self) -> np.ndarray | None:
    """Presence bits per symbol.

    Returns:
      ``(C, M)`` int8 array, or ``None`` when the alphabet is not a binary code.
    """
    if not self.is_binary:
      return None
    return self.coefficients.real.astype(np.int8)

  def labels(self) -> list[str]:
    """Class names as a list.

    Returns:
      One name per class, in class-index order.
    """
    return list(self.names)


def subset_alphabet(modes: tuple[tuple[int, int], ...] = DEFAULT_MODES) -> Alphabet:
  """Every non-empty subset of the modes.

  Args:
    modes: the ``(p, l)`` pairs the transmitter can switch on.

  Returns:
    A ``2**M - 1`` symbol alphabet whose labels are bit patterns.
  """
  table = class_bit_table(len(modes))
  return Alphabet(
    kind="subsets",
    modes=tuple(modes),
    coefficients=table.astype(np.complex64),
    names=tuple(class_labels(len(modes))),
  )


def dictionary_alphabet(
  modes: tuple[tuple[int, int], ...],
  entries: "list[tuple[complex, ...]] | np.ndarray",
  names: "tuple[str, ...] | None" = None,
) -> Alphabet:
  """A prescribed list of symbols: one character per entry.

  Use this for a constellation that is not a power set -- one mode per character, a hand-chosen
  subset of the superpositions, or complex amplitudes with a designed phase relationship.

  Args:
    modes: the ``(p, l)`` pairs the coefficients index.
    entries: one coefficient vector per character, ``(C, M)``.
    names: display names; derived from the coefficients when omitted.

  Returns:
    A dictionary alphabet with one class per entry.

  Raises:
    ValueError: if ``entries`` is not a 2-D list of coefficient vectors.
  """
  coefficients = np.asarray(entries, dtype=np.complex64)
  if coefficients.ndim != 2:
    raise ValueError(
      f"entries must be a list of coefficient vectors, got shape {coefficients.shape}"
    )
  if names is None:
    names = tuple(_describe(row, modes) for row in coefficients)
  return Alphabet(
    kind="dictionary", modes=tuple(modes), coefficients=coefficients, names=tuple(names)
  )


def single_mode_alphabet(modes: tuple[tuple[int, int], ...] = DEFAULT_MODES) -> Alphabet:
  """One character per mode -- the classical OAM demultiplexing task.

  The natural easy control for the superposition study: same beams, same channel, same network,
  one mode on at a time.  The gap to the subset code is the cost of separating overlapping modes
  rather than recognising one.

  Args:
    modes: the ``(p, l)`` pairs, one per character.

  Returns:
    A dictionary alphabet with ``M`` one-hot symbols.
  """
  return dictionary_alphabet(
    modes,
    np.eye(len(modes), dtype=np.complex64),
    names=tuple(f"LG({p},{l})" for p, l in modes),
  )


def _describe(row: np.ndarray, modes: tuple[tuple[int, int], ...]) -> str:
  """Short label for one dictionary entry.

  Args:
    row: coefficient vector for a single symbol.
    modes: the ``(p, l)`` pairs the row indexes.

  Returns:
    The modes it uses, with non-unit weights shown.
  """
  parts = []
  for (p, l), weight in zip(modes, row, strict=True):
    if abs(weight) == 0:
      continue
    if np.isclose(weight, 1.0):
      parts.append(f"({p},{l})")
    else:
      parts.append(f"{weight:.2g}*({p},{l})")
  return "+".join(parts) if parts else "0"


@dataclasses.dataclass(frozen=True)
class AlphabetSpec:
  """The alphabet as a config field: plain types only, so it serialises and round-trips.

  :class:`Alphabet` holds a numpy array, which a config cannot -- the serialiser refuses anything
  that is not a dataclass, mapping, sequence or scalar, so every ``config.json`` stays
  reconstructable.  This is the spec that builds one, and the form a shard records and a model
  declares -- so "was this model trained on this dataset's alphabet?" is a comparison rather than
  an assumption.

  Attributes:
    kind: ``"subsets"`` or ``"dictionary"``.
    modes: the ``(p, l)`` pairs the coefficients index.
    entries: dictionary only -- one ``(real, imag)`` pair per mode, per symbol.  ``None`` for a
      subset code, whose coefficients follow from the mode count.
    names: display names, or ``None`` to derive them.
  """

  kind: str = "subsets"
  modes: tuple[tuple[int, int], ...] = DEFAULT_MODES
  #: Dictionary only: one ``(real, imag)`` pair per mode, per symbol.  ``None`` for a subset code,
  #: whose coefficients are implied by the mode count.
  entries: tuple[tuple[tuple[float, float], ...], ...] | None = None
  names: tuple[str, ...] | None = None

  def __post_init__(self) -> None:
    """Check that the fields describe one alphabet, not two.

    Raises:
      ValueError: if the kind is unknown, or entries are missing, redundant or ragged.
    """
    if self.kind not in ALPHABET_KINDS:
      raise ValueError(f"unknown alphabet kind {self.kind!r}; expected one of {ALPHABET_KINDS}")
    if self.kind == "dictionary" and not self.entries:
      raise ValueError("a dictionary alphabet needs its entries; none were given")
    if self.kind == "subsets" and self.entries is not None:
      raise ValueError(
        "a subset alphabet's coefficients follow from the mode count; passing entries as "
        "well leaves two sources of truth that can disagree"
      )

  @property
  def num_modes(self) -> int:
    """Number of modes the alphabet spans."""
    return len(self.modes)

  @property
  def num_classes(self) -> int:
    """Number of symbols, computed without building the coefficient table."""
    if self.kind == "subsets":
      return num_classes_for(len(self.modes))
    return len(self.entries or ())

  def build(self) -> Alphabet:
    """Materialise the alphabet.

    Returns:
      The :class:`Alphabet` this spec describes.
    """
    if self.kind == "subsets":
      return subset_alphabet(self.modes)
    coefficients = np.array(
      [[complex(re, im) for re, im in row] for row in (self.entries or ())],
      dtype=np.complex64,
    )
    return dictionary_alphabet(self.modes, coefficients, self.names)

  @classmethod
  def of(cls, alphabet: Alphabet) -> AlphabetSpec:
    """Spec that would rebuild ``alphabet``.

    Args:
      alphabet: the alphabet to describe.

    Returns:
      A spec that serialises and rebuilds to an equal alphabet.
    """
    if alphabet.kind == "subsets":
      return cls(kind="subsets", modes=tuple(alphabet.modes))
    entries = tuple(
      tuple((float(value.real), float(value.imag)) for value in row)
      for row in alphabet.coefficients
    )
    return cls(
      kind="dictionary",
      modes=tuple(alphabet.modes),
      entries=entries,
      names=tuple(alphabet.names),
    )

  def matches(self, other: AlphabetSpec) -> bool:
    """Whether two alphabets mean the same thing by every label.

    Compared on coefficients, not names: two specs that transmit identical fields under different
    display names describe the same dataset, while two that share a name and differ in a phase do
    not.

    Args:
      other: the alphabet to compare against.

    Returns:
      True when both transmit the same field for every class index.
    """
    if self.num_classes != other.num_classes or self.modes != other.modes:
      return False
    return bool(np.allclose(self.build().coefficients, other.build().coefficients, atol=1e-6))

  def describe(self) -> str:
    """One-line summary for error messages.

    Returns:
      Something like ``"subsets[15 symbols over 4 modes]"``.
    """
    return f"{self.kind}[{self.num_classes} symbols over {self.num_modes} modes]"
