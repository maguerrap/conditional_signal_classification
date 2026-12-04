"""What a class *is*, and what changes when that changes.

The alphabet is the one place the label semantics are decided.  Everything downstream -- the
generator's transmitted field, the shard's recorded labels, the confusion-matrix axes, whether bit
error rate is even defined -- follows from it, so these tests are about the *consequences* of the
choice rather than about the table itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from csc.alphabet import (
  DEFAULT_MODES,
  Alphabet,
  class_bit_table,
  class_labels,
  dictionary_alphabet,
  single_mode_alphabet,
  subset_alphabet,
)

NUM_MODES = 4


# --------------------------------------------------------------------------- the two constructions


def test_the_subset_code_is_the_default_and_matches_the_note() -> None:
  """Appendix B.2: ``U(0,1) => 1000``, and 15 non-trivial superpositions of four modes."""
  alphabet = subset_alphabet()
  assert alphabet.kind == "subsets"
  assert alphabet.num_classes == 15
  assert alphabet.names[0] == "1000"
  assert alphabet.names[-1] == "1111"


def test_a_dictionary_has_one_class_per_entry() -> None:
  alphabet = single_mode_alphabet()
  assert alphabet.kind == "dictionary"
  assert alphabet.num_classes == NUM_MODES
  assert alphabet.names == ("LG(0,1)", "LG(1,4)", "LG(0,-6)", "LG(1,9)")


def test_the_subset_coefficients_are_the_bit_table() -> None:
  """The code and the transmitted amplitudes are the same object, not two that must agree."""
  np.testing.assert_allclose(
    subset_alphabet().coefficients.real, class_bit_table(NUM_MODES).astype(float)
  )


def test_a_single_mode_dictionary_is_one_hot() -> None:
  np.testing.assert_allclose(single_mode_alphabet().coefficients.real, np.eye(NUM_MODES))


# --------------------------------------------------------------------------- what it decides


def test_binary_alphabets_have_bits_and_others_do_not() -> None:
  """**What decides whether bit error rate means anything.**

  A subset code has bits by construction, and a dictionary of single modes has them too (one-hot).
  A constellation with complex amplitudes does not, and reporting a BER for it would be inventing
  a code the transmitter is not using.
  """
  assert subset_alphabet().is_binary and subset_alphabet().bits() is not None
  assert single_mode_alphabet().is_binary

  phased = dictionary_alphabet(DEFAULT_MODES, [[1, 0, 0, 0], [1, 1j, 0, 0], [0, 0, 1, 1]])
  assert not phased.is_binary
  assert phased.bits() is None, "a phase-carrying constellation has no bit interpretation"


def test_labels_read_in_mode_order() -> None:
  """These are confusion-matrix axis labels; a paper figure and a code figure must agree."""
  for index, label in enumerate(class_labels(NUM_MODES)):
    assert label == "".join(str(int(b)) for b in class_bit_table(NUM_MODES)[index])


# --------------------------------------------------------------------------- refusals


def test_two_symbols_with_the_same_coefficients_are_refused() -> None:
  """Two labels for one beam: the classifier could not separate them even in vacuum."""
  with pytest.raises(ValueError, match="same beam under two"):
    dictionary_alphabet(DEFAULT_MODES, [[1, 0, 0, 0], [1, 0, 0, 0]])


def test_a_symbol_with_no_energy_is_refused() -> None:
  with pytest.raises(ValueError, match="no energy"):
    dictionary_alphabet(DEFAULT_MODES, [[1, 0, 0, 0], [0, 0, 0, 0]])


def test_a_one_symbol_alphabet_is_refused() -> None:
  with pytest.raises(ValueError, match="at least two symbols"):
    dictionary_alphabet(DEFAULT_MODES, [[1, 0, 0, 0]])


def test_coefficients_must_index_the_modes() -> None:
  with pytest.raises(ValueError, match="modes"):
    Alphabet(
      kind="dictionary",
      modes=DEFAULT_MODES,
      coefficients=np.ones((3, 2), np.complex64),
      names=("a", "b", "c"),
    )


def test_an_unknown_kind_is_refused() -> None:
  with pytest.raises(ValueError, match="unknown alphabet kind"):
    Alphabet(
      kind="lattice",
      modes=DEFAULT_MODES,
      coefficients=np.eye(4, dtype=np.complex64),
      names=tuple("abcd"),
    )


# --------------------------------------------------------------------------- through generation


def test_the_generate_config_defaults_to_the_subset_code() -> None:
  from csc.generate.config import PRESETS

  assert PRESETS["smoke"].symbols.kind == "subsets"
  assert PRESETS["smoke"].num_classes == 15


def test_a_dictionary_alphabet_changes_the_class_count() -> None:
  """**The consequence that makes the flag real.**

  A shard generated with a dictionary alphabet has one image per character, not one per subset,
  so the choice is visible in the data rather than only in a config field.
  """
  from csc.generate.config import GenerateConfig

  config = GenerateConfig(
    resolution=64, dx=8e-4, nz=8, pml_width=6, alphabet=single_mode_alphabet(DEFAULT_MODES)
  )
  assert config.num_classes == 4
  assert config.symbols.kind == "dictionary"


def test_an_alphabet_over_different_modes_is_refused() -> None:
  """The coefficients index the beams being propagated; a mismatch is a silent wrong dataset."""
  from csc.generate.config import GenerateConfig

  other = single_mode_alphabet(((0, 1), (1, 4)))
  with pytest.raises(ValueError, match="have to index the beams"):
    GenerateConfig(resolution=64, dx=8e-4, nz=8, pml_width=6, alphabet=other)


def test_jitter_multiplies_the_alphabet_entry() -> None:
  """A mode a symbol does not use stays off however large the jitter: the transmitter is noisy,
  the label is not."""
  from csc.generate.simulate import transmit_coefficients

  nominal = single_mode_alphabet().coefficients[2]
  drawn = transmit_coefficients(nominal, 0.3, 0.5, np.random.default_rng(0))
  assert np.abs(drawn[2]) > 0
  assert np.all(np.abs(drawn[[0, 1, 3]]) == 0)


def test_complex_alphabet_entries_survive_generation() -> None:
  """The bit table cannot express a phase; the coefficient vector can, and must reach the field."""
  from csc.generate.simulate import transmit_coefficients

  alphabet = dictionary_alphabet(DEFAULT_MODES, [[1, 1j, 0, 0], [1, -1j, 0, 0]])
  clean = transmit_coefficients(alphabet.coefficients[0], 0.0, 0.0, np.random.default_rng(0))
  np.testing.assert_allclose(clean, alphabet.coefficients[0], atol=1e-6)
  assert clean[1].imag != 0, "the phase was dropped"


@pytest.mark.slow
def test_a_generated_dictionary_shard_is_self_describing(tmp_path) -> None:
  """A shard has to say what its labels mean, or a dictionary dataset is indistinguishable from
  a subset one with a coincidentally equal class count."""
  import h5py

  from csc.generate.config import GenerateConfig
  from csc.generate.run import generate_shard
  from csc.utils.hdf5 import read_attrs

  config = GenerateConfig(
    resolution=32,
    dx=8e-4,
    nz=4,
    pml_width=4,
    n_pilots=2,
    alphabet=single_mode_alphabet(DEFAULT_MODES),
  )
  path = generate_shard(
    tmp_path / "d.h5", config, split="train", cn2=4.4e-9, n_realizations=2, seed_start=0
  )

  with h5py.File(path) as handle:
    attrs = read_attrs(handle)
    assert handle["psi_symbol"].shape[1] == 4, "one image per character, not per subset"
    assert attrs["alphabet_kind"] == "dictionary"
    assert attrs["class_labels"][0] == "LG(0,1)"
    assert attrs["num_classes"] == 4


@pytest.mark.slow
def test_the_two_alphabets_transmit_different_fields(tmp_path) -> None:
  """The alphabet is not a relabelling: it changes what goes into the solver."""
  import h5py

  from csc.generate.config import GenerateConfig
  from csc.generate.run import generate_shard

  common = dict(resolution=32, dx=8e-4, nz=4, pml_width=4, n_pilots=2)
  subset = GenerateConfig(**common)
  single = GenerateConfig(**common, alphabet=single_mode_alphabet(DEFAULT_MODES))

  fields = []
  for name, config in (("s", subset), ("d", single)):
    path = generate_shard(
      tmp_path / f"{name}.h5",
      config,
      split="train",
      cn2=4.4e-9,
      n_realizations=1,
      seed_start=0,
    )
    with h5py.File(path) as handle:
      fields.append(np.asarray(handle["coeffs"][0]))

  # Class 0 of the subset code is mode 0 alone, which is also character 0 of the single-mode
  # dictionary -- so those agree.  Class 1 differs: 0100 against LG(1,4) alone is the same beam,
  # but class 2 of the subset code is 1100, a superposition no dictionary character contains.
  np.testing.assert_allclose(fields[0][0], fields[1][0], atol=1e-6)
  assert np.abs(fields[0][2]).sum() > np.abs(fields[1][2]).sum()


# --------------------------------------------------------------------------- shard -> config -> head


def test_the_spec_round_trips_through_a_config_file() -> None:
  """The alphabet has to survive ``config.json``, or a sweep's jobs lose it.

  :class:`Alphabet` holds a numpy array, which the serialiser refuses on purpose so that every
  config is reconstructable.  :class:`AlphabetSpec` is the plain-types form that survives.
  """
  from csc.alphabet import AlphabetSpec
  from csc.configs.serialize import from_dict, to_dict

  for spec in (AlphabetSpec(), AlphabetSpec.of(single_mode_alphabet())):
    assert from_dict(to_dict(spec)) == spec


def test_the_model_derives_its_counts_from_the_alphabet() -> None:
  from csc.alphabet import AlphabetSpec
  from csc.models.build import config_class

  subsets = config_class("cnn")()
  assert (subsets.num_classes, subsets.num_modes) == (15, 4)

  single = config_class("cnn")(alphabet=AlphabetSpec.of(single_mode_alphabet()))
  assert (single.num_classes, single.num_modes) == (4, 4)


def test_the_head_is_built_for_the_declared_alphabet() -> None:
  """The head's output width and its decoding table both come from the alphabet."""
  import jax.numpy as jnp
  from flax import nnx

  from csc.alphabet import AlphabetSpec
  from csc.configs.model import HeadConfig
  from csc.models.build import build_model, config_class

  config = config_class("cnn")(
    channels=(8, 16, 32, 64),
    alphabet=AlphabetSpec.of(single_mode_alphabet()),
    head=HeadConfig(task="multilabel"),
  )
  model = build_model(config, rngs=nnx.Rngs(0))
  model.eval()

  output = model(jnp.ones((2, 64, 64, 1)))
  assert output.logits.shape == (2, 4), "the head must emit one logit per character"
  assert output.mode_logits.shape == (2, 4)


def test_a_shard_records_the_alphabet_it_was_generated_with(tmp_path) -> None:
  from csc.data.format import read_shard_info
  from csc.testing.fixtures import SyntheticSpec, make_v2_shard

  path = make_v2_shard(tmp_path / "s.h5", SyntheticSpec(n_realizations=2, resolution=16))
  info = read_shard_info(path)
  assert info.alphabet is not None
  assert info.alphabet.kind == "subsets"
  assert info.alphabet.num_classes == info.num_classes


def test_the_manifest_carries_the_alphabet(tmp_path, v2_dataset) -> None:
  """It has to survive to the trainer, which is where the model is checked against it."""
  from csc.data.manifest import DatasetManifest, build_manifest

  root = v2_dataset[0].parent.parent
  build_manifest(root).save(root / "manifest.json")
  shard = DatasetManifest.load(root / "manifest.json").shards[0]
  assert shard.alphabet is not None and shard.alphabet.kind == "subsets"


def test_training_a_mismatched_model_is_refused() -> None:
  """**The gate the whole thread exists for.**

  A matching class count is not enough.  If the dataset's labels index different transmitted
  fields than the model assumes, training converges perfectly happily on a mapping that means
  nothing -- and no metric would show it.
  """
  from csc.alphabet import AlphabetSpec, dictionary_alphabet
  from csc.configs.loader import load_config

  config = load_config("configs/experiments/resnet_plain.py")

  # Same class count, different fields: fifteen characters whose coefficients are not the code.
  impostor = AlphabetSpec.of(
    dictionary_alphabet(
      DEFAULT_MODES,
      [[(i + 1) / 15, 0, 0, 0] for i in range(15)],
    )
  )
  with pytest.raises(ValueError, match="index different transmitted fields"):
    config.validate_against_dataset(
      resolution=50, num_classes=15, has_pilots=True, alphabet=impostor
    )


def test_a_matching_alphabet_is_accepted() -> None:
  from csc.alphabet import AlphabetSpec
  from csc.configs.loader import load_config

  load_config("configs/experiments/resnet_plain.py").validate_against_dataset(
    resolution=50, num_classes=15, has_pilots=True, alphabet=AlphabetSpec()
  )


def test_a_legacy_shard_without_an_alphabet_is_not_blocked() -> None:
  """A v1 shard records none; skipping the check beats inventing one it cannot support."""
  from csc.configs.loader import load_config

  load_config("configs/experiments/resnet_plain.py").validate_against_dataset(
    resolution=50, num_classes=15, has_pilots=True, alphabet=None
  )


def test_the_multilabel_task_refuses_a_non_binary_alphabet() -> None:
  """Bits are what it predicts; a phase-carrying constellation has none."""
  from csc.alphabet import AlphabetSpec
  from csc.configs.model import HeadConfig
  from csc.models.build import config_class

  phased = AlphabetSpec.of(dictionary_alphabet(DEFAULT_MODES, [[1, 1j, 0, 0], [1, -1j, 0, 0]]))
  with pytest.raises(ValueError, match="not a binary code"):
    config_class("cnn")(alphabet=phased, head=HeadConfig(task="multilabel"))
