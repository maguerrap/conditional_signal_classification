"""Tests for :mod:`csc.utils.hdf5`."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from csc.utils.hdf5 import (
  append_to_dataset,
  create_growable,
  decode,
  flatten,
  open_read,
  read_attrs,
  unflatten,
  write_attrs,
)


def test_flatten_unflatten_roundtrip() -> None:
  nested = {"a": 1, "b": {"c": 2, "d": {"e": 3}}}
  flat = flatten(nested)
  assert flat == {"a": 1, "b/c": 2, "b/d/e": 3}
  assert unflatten(flat) == nested


def test_flatten_rejects_separator_in_keys() -> None:
  with pytest.raises(ValueError, match="may not contain"):
    flatten({"a/b": 1})


ATTR_CASES = [
  pytest.param({"cn2": 4.4e-10}, id="float"),
  pytest.param({"nx": 500}, id="int"),
  pytest.param({"split": "train"}, id="str"),
  pytest.param({"dirty": True}, id="bool"),
  pytest.param({"branch": None}, id="none"),
  pytest.param({"labels": ["0001", "0010"]}, id="str-list"),
  pytest.param({"cn2_grid": [4.4e-10, 6e-10, 8e-10]}, id="float-list"),
  pytest.param({"modes": [[0, 1], [1, 4], [0, -6], [1, 9]]}, id="nested-list"),
  pytest.param({"sim": {"nx": 500, "dz": 0.025}}, id="nested-dict"),
  pytest.param({"mixed": [1, "two", None]}, id="ragged-list"),
  pytest.param({"empty": []}, id="empty-list"),
]


@pytest.mark.parametrize("payload", ATTR_CASES)
def test_attr_roundtrip(tmp_path: Path, payload: dict) -> None:
  path = tmp_path / "attrs.h5"
  with h5py.File(path, "w") as f:
    write_attrs(f, payload)
  with h5py.File(path, "r") as f:
    assert read_attrs(f) == payload


def test_full_shard_metadata_roundtrip(tmp_path: Path) -> None:
  """The realistic case: a whole shard header in one go."""
  meta = {
    "schema_version": 2,
    "cn2": 4.4e-10,
    "split": "train",
    "resolution": 100,
    "sensor_pool": 5,
    "seed_start": 0,
    "seed_end": 999,
    "modes": [[0, 1], [1, 4], [0, -6], [1, 9]],
    "sim": {"nx": 500, "ny": 500, "dx": 1e-4, "dz": 0.025, "nz": 100, "n0": 1.33},
    "git": {"sha": "abc123", "dirty": False, "branch": None},
  }
  path = tmp_path / "shard.h5"
  with h5py.File(path, "w") as f:
    write_attrs(f, meta)
  with h5py.File(path, "r") as f:
    assert read_attrs(f) == meta


def test_decode_turns_bytes_into_str() -> None:
  assert decode(b"train") == "train"
  assert decode([b"a", b"b"]) == ["a", "b"]
  assert decode(3) == 3


def test_string_arrays_come_back_as_str_not_bytes(tmp_path: Path) -> None:
  """The classic h5py trap: `labels[0] == "0001"` must be True, not silently False."""
  path = tmp_path / "labels.h5"
  labels = ["0001", "0010", "0011"]
  with h5py.File(path, "w") as f:
    write_attrs(f, {"class_labels": labels})
  with h5py.File(path, "r") as f:
    restored = read_attrs(f)["class_labels"]
  assert restored[0] == "0001"
  assert all(isinstance(v, str) for v in restored)


def test_write_attrs_on_a_dataset(tmp_path: Path) -> None:
  path = tmp_path / "ds.h5"
  with h5py.File(path, "w") as f:
    ds = f.create_dataset("x", data=np.zeros(4))
    write_attrs(ds, {"units": "W", "scale": {"factor": 2.0}})
  with h5py.File(path, "r") as f:
    assert read_attrs(f["x"]) == {"units": "W", "scale": {"factor": 2.0}}


def test_growable_dataset_append(tmp_path: Path) -> None:
  path = tmp_path / "grow.h5"
  with h5py.File(path, "w") as f:
    ds = create_growable(f, "psi", shape=(4, 8, 8), dtype=np.complex64)
    assert ds.shape == (0, 4, 8, 8)
    append_to_dataset(ds, np.ones((4, 8, 8), np.complex64))  # a single record
    append_to_dataset(ds, np.zeros((3, 4, 8, 8), np.complex64))  # a batch
    assert ds.shape == (4, 4, 8, 8)
    assert ds[0, 0, 0, 0] == 1
    assert ds[1, 0, 0, 0] == 0


def test_growable_scalar_series(tmp_path: Path) -> None:
  """The shape training curves use: a growing 1-D series."""
  path = tmp_path / "curve.h5"
  with h5py.File(path, "w") as f:
    ds = create_growable(f, "loss", shape=(), dtype=np.float32)
    for value in (3.0, 2.0, 1.0):
      append_to_dataset(ds, np.float32(value))
    assert ds.shape == (3,)
    np.testing.assert_allclose(ds[:], [3.0, 2.0, 1.0])


def test_open_read_falls_back_when_swmr_unavailable(tmp_path: Path) -> None:
  """Files written without SWMR must still open; a hard failure would break every old run."""
  path = tmp_path / "plain.h5"
  with h5py.File(path, "w") as f:  # default libver, SWMR not enabled
    f.create_dataset("x", data=np.arange(3))
  with open_read(path) as f:
    np.testing.assert_array_equal(f["x"][:], [0, 1, 2])


def test_open_read_sees_data_while_a_writer_holds_the_file(tmp_path: Path) -> None:
  """Training curves must be readable mid-run -- this is the whole point of SWMR."""
  path = tmp_path / "live.h5"
  writer = h5py.File(path, "w", libver="latest")
  ds = create_growable(writer, "loss", shape=(), dtype=np.float32)
  writer.swmr_mode = True
  append_to_dataset(ds, np.float32(2.5))
  ds.flush()

  with open_read(path) as reader:
    assert reader["loss"].shape == (1,)
    assert reader["loss"][0] == pytest.approx(2.5)

  append_to_dataset(ds, np.float32(1.5))
  ds.flush()
  with open_read(path) as reader:
    assert reader["loss"].shape == (2,), "a second read must see the newly appended value"
  writer.close()
