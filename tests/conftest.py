"""Shared fixtures.

Everything here is synthetic and tiny; no test in the default suite touches real data.  Tests that
do need the real shards must be marked ``@pytest.mark.data`` and are excluded from CI.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from csc.testing.fixtures import SyntheticSpec, make_v1_shard, make_v2_shard

#: A grid of turbulence strengths spanning the real range, small enough to build in a test.
CN2_GRID = (4.4e-10, 4.4e-9, 4.4e-8)


@pytest.fixture
def spec() -> SyntheticSpec:
  return SyntheticSpec()


@pytest.fixture
def v1_shard(tmp_path: Path, spec: SyntheticSpec) -> Path:
  return make_v1_shard(tmp_path / "legacy_easy.h5", spec)


@pytest.fixture
def v2_shard(tmp_path: Path, spec: SyntheticSpec) -> Path:
  return make_v2_shard(tmp_path / "csc-v2_cn2-4.4e-10_train.h5", spec)


@pytest.fixture
def v2_dataset(tmp_path: Path) -> list[Path]:
  """Several shards across Cn2 and splits, with disjoint seed ranges.

  This is the shape the mixing, manifest and registry code actually has to handle: separate
  files per turbulence level, combined by the loader.
  """
  root = tmp_path / "v2" / "res016_bin1"
  paths: list[Path] = []
  seed = 0
  for split, n in (("train", 8), ("val", 4), ("test", 4)):
    for cn2 in CN2_GRID:
      shard_spec = SyntheticSpec(
        n_realizations=n, cn2=cn2, split=split, seed_start=seed, resolution=16
      )
      paths.append(make_v2_shard(root / split / f"csc-v2_cn2-{cn2:.1e}_{split}.h5", shard_spec))
      seed = shard_spec.seed_end
  return paths
