"""Tests for expanding a sweep file into jobs.

The property that matters is **stable identity**.  A sweep resumes by job name, so a name derived
from position in the list would mean that inserting one cell at the top renames every cell below it
and re-runs a sweep that was three days in.  Naming by config hash makes the right thing happen in
both directions: reordering changes nothing, and editing a cell re-runs that cell alone.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from csc.configs.base import ConstantSchedule, OptimConfig, TrainConfig
from csc.configs.data import AugmentConfig, DataConfig, NormaliseConfig
from csc.configs.experiment import EvalConfig, ExperimentConfig
from csc.launch.sweep import parse_devices
from csc.models.backbones.cnn import CNNConfig
from csc.parallel.sweep import build_jobs, job_name


def make_config(name: str, *, seed: int = 0, dropout: float = 0.5) -> ExperimentConfig:
  return ExperimentConfig(
    name=name,
    model=CNNConfig(channels=(8, 16), mlp_hidden=(16,), dropout=dropout),
    data=DataConfig(
      dataset="unit/train",
      val_dataset=None,
      array_resolution=32,
      workers=0,
      augment=AugmentConfig.none(),
      normalise=NormaliseConfig(kind="dataset_zscore", mean=0.0, std=1.0),
    ),
    train=TrainConfig(
      num_epochs=None,
      num_steps=1,
      batch_size=4,
      seed=seed,
      best_metric="train/loss",
      best_metric_mode="min",
    ),
    optim=OptimConfig(schedule=ConstantSchedule(peak=1e-3)),
    eval=EvalConfig(datasets=("unit/test",), bootstrap=0),
  )


def sweep(n: int = 3) -> list[ExperimentConfig]:
  return [make_config(f"cell{i}", seed=i) for i in range(n)]


# --------------------------------------------------------------------------- naming


def test_a_job_name_carries_the_experiment_and_the_hash() -> None:
  config = make_config("cond/cnn/film")
  name = job_name(config)
  assert name.startswith("cond_cnn_film-")
  assert name.endswith(config.config_hash)


def test_names_are_stable_under_reordering() -> None:
  """**The property that makes --resume trustworthy.**

  Naming by position would rename every cell below an insertion, and a sweep three days in would
  start over.
  """
  configs = sweep(4)
  forward = [job_name(c) for c in configs]
  backward = [job_name(c) for c in reversed(configs)]
  assert set(forward) == set(backward)


def test_editing_a_cell_changes_only_that_name() -> None:
  """The other half: a changed configuration must not be mistaken for a finished one."""
  before = job_name(make_config("cell", dropout=0.5))
  after = job_name(make_config("cell", dropout=0.3))
  assert before != after


def test_seeds_are_distinct_cells() -> None:
  assert len({job_name(c) for c in sweep(3)}) == 3


# --------------------------------------------------------------------------- building jobs


def test_every_config_becomes_one_job(tmp_path: Path) -> None:
  jobs = build_jobs(sweep(5), workdir=tmp_path, manifest=tmp_path / "m.json")
  assert len(jobs) == 5
  assert len({j.name for j in jobs}) == 5


def test_each_job_gets_a_resolved_config_on_disk(tmp_path: Path) -> None:
  """The config is passed by path, so what ran is recoverable without re-parsing a command line."""
  jobs = build_jobs(sweep(2), workdir=tmp_path, manifest=tmp_path / "m.json")

  for job in jobs:
    config_path = Path(job.command[job.command.index("--config") + 1])
    assert config_path.is_file()
    payload = json.loads(config_path.read_text())
    assert payload["__type__"].endswith("ExperimentConfig")


def test_the_command_is_a_complete_csc_train_invocation(tmp_path: Path) -> None:
  job = build_jobs(sweep(1), workdir=tmp_path, manifest=tmp_path / "m.json")[0]
  assert job.command[1:3] == ["-m", "csc.launch.train"]
  for flag in ("--config", "--manifest", "--workdir"):
    assert flag in job.command


def test_extra_arguments_reach_every_job(tmp_path: Path) -> None:
  jobs = build_jobs(
    sweep(2), workdir=tmp_path, manifest=tmp_path / "m.json", extra_args=["--quiet"]
  )
  assert all(job.command[-1] == "--quiet" for job in jobs)


def test_metadata_describes_the_cell(tmp_path: Path) -> None:
  """A status table should be readable without opening every config file."""
  job = build_jobs(sweep(1), workdir=tmp_path, manifest=tmp_path / "m.json")[0]
  assert job.metadata["model"] == "cnn"
  assert job.metadata["conditioning"] == "none"
  assert job.metadata["seed"] == 0


def test_two_cells_that_collide_on_a_job_name_are_reported(tmp_path: Path) -> None:
  """Same experiment name *and* same resolved config: the second would silently not run.

  This is what a sweep loop over a parameter the config ignores looks like from the outside --
  two cells, one config file, one job.  Deduplicating quietly would turn a bug in the sweep file
  into a smaller sweep than the author asked for.
  """
  duplicated = [make_config("same", seed=0), make_config("same", seed=0)]
  with pytest.raises(ValueError, match="both produce the job name"):
    build_jobs(duplicated, workdir=tmp_path, manifest=tmp_path / "m.json")


def test_the_same_config_under_two_names_is_allowed(tmp_path: Path) -> None:
  """Distinct names are distinct cells; only a genuine name collision is an error."""
  jobs = build_jobs(
    [make_config("a", seed=0), make_config("b", seed=0)],
    workdir=tmp_path,
    manifest=tmp_path / "m.json",
  )
  assert len({j.name for j in jobs}) == 2


def test_the_written_config_round_trips(tmp_path: Path) -> None:
  """csc-train loads this file; if it cannot, the whole sweep fails one job at a time."""
  from csc.configs.loader import load_config

  original = make_config("round/trip", seed=7)
  job = build_jobs([original], workdir=tmp_path, manifest=tmp_path / "m.json")[0]
  restored = load_config(job.command[job.command.index("--config") + 1])

  assert restored.name == original.name
  assert restored.config_hash == original.config_hash
  assert restored.train.seed == 7


def test_overrides_still_apply_to_a_json_config(tmp_path: Path) -> None:
  from csc.configs.loader import load_config

  job = build_jobs([make_config("x")], workdir=tmp_path, manifest=tmp_path / "m.json")[0]
  path = job.command[job.command.index("--config") + 1]
  assert load_config(path, {"train.seed": "11"}).train.seed == 11


# --------------------------------------------------------------------------- device parsing


@pytest.mark.parametrize(
  ("text", "expected"),
  [
    ("0", [0]),
    ("0,1,2", [0, 1, 2]),
    ("0-15", list(range(16))),
    ("0-3,8-11", [0, 1, 2, 3, 8, 9, 10, 11]),
    ("0-1, 4", [0, 1, 4]),
  ],
)
def test_device_specs_people_actually_type(text: str, expected: list[int]) -> None:
  assert parse_devices(text) == expected


def test_a_repeated_device_is_refused() -> None:
  """It would be handed out twice and silently over-booked."""
  with pytest.raises(ValueError, match="repeats a device"):
    parse_devices("0-3,2")


def test_a_backwards_range_is_refused() -> None:
  with pytest.raises(ValueError, match="backwards"):
    parse_devices("7-3")


def test_an_empty_device_list_is_refused() -> None:
  with pytest.raises(ValueError, match="no devices"):
    parse_devices(",")


# --------------------------------------------------------------------------- the shipped sweep


def test_the_shipped_ablation_sweep_expands(tmp_path: Path) -> None:
  """Every cell of the real study, checked for unique identity and a loadable config."""
  from csc.configs.loader import load_sweep

  configs = load_sweep(Path("configs/sweeps/conditioning_ablation.py"))
  assert len(configs) == 30, f"expected 30 cells, got {len(configs)}"

  jobs = build_jobs(configs, workdir=tmp_path, manifest=tmp_path / "m.json")
  assert len({j.name for j in jobs}) == len(jobs)
  assert {j.metadata["model"] for j in jobs} == {"cnn", "vit"}
  assert {j.metadata["seed"] for j in jobs} == {0, 1, 2}


# --------------------------------------------------------------------------- side-effect replay


def write_registering_config(root: Path) -> Path:
  """A config file that registers a dataset name at import, the way a local dataset config does."""
  root.mkdir(parents=True, exist_ok=True)
  path = root / "local_thing.py"
  path.write_text(
    "from csc.data.registry import DatasetSpec, register_dataset\n"
    "from csc.registry import DATASETS\n"
    "NAME = 'replayed/train/all_cn2'\n"
    "if NAME not in DATASETS:\n"
    "    register_dataset(DatasetSpec(name=NAME, split='train', resolution=16))\n"
    "def get_config():\n"
    "    return None\n"
  )
  return path


def test_replay_registers_what_a_json_config_cannot(tmp_path: Path) -> None:
  """**Regression test.**

  A resolved ``config.json`` carries values but not side effects.  Every job of a sweep on a
  locally generated dataset died on a ``KeyError`` naming the dataset it was written to train on,
  because the name is registered by the *source* file and nothing re-ran it.
  """
  from csc.configs.loader import replay_for_side_effects
  from csc.registry import DATASETS

  path = write_registering_config(tmp_path / "cfg")
  assert "replayed/train/all_cn2" not in DATASETS

  assert replay_for_side_effects([path]) == []
  assert "replayed/train/all_cn2" in DATASETS


def test_replay_reports_a_broken_file_without_raising(tmp_path: Path) -> None:
  """One broken config should not take the sweep down with it."""
  from csc.configs.loader import replay_for_side_effects

  broken = tmp_path / "broken.py"
  broken.write_text("raise RuntimeError('boom')\n")

  problems = replay_for_side_effects([broken])
  assert len(problems) == 1
  assert "RuntimeError: boom" in problems[0]


def test_replay_reports_a_missing_file(tmp_path: Path) -> None:
  from csc.configs.loader import replay_for_side_effects

  assert replay_for_side_effects([tmp_path / "gone.py"]) == [f"{tmp_path / 'gone.py'}: not found"]


def test_replay_accepts_a_sweep_file_too(tmp_path: Path) -> None:
  """A sweep file and an experiment file are equally plausible things to be pointed at."""
  from csc.configs.loader import replay_for_side_effects

  path = tmp_path / "sw.py"
  path.write_text(
    "from csc.data.registry import DatasetSpec, register_dataset\n"
    "from csc.registry import DATASETS\n"
    "if 'swept/train/all_cn2' not in DATASETS:\n"
    "    register_dataset(DatasetSpec(name='swept/train/all_cn2', split='train'))\n"
    "def get_sweep():\n"
    "    return [1]\n"
  )
  from csc.registry import DATASETS

  assert replay_for_side_effects([path]) == []
  assert "swept/train/all_cn2" in DATASETS


def test_jobs_forward_the_sweep_file_for_replay(tmp_path: Path) -> None:
  sweep_file = tmp_path / "my_sweep.py"
  jobs = build_jobs(sweep(2), workdir=tmp_path, manifest=tmp_path / "m.json", register=sweep_file)
  for job in jobs:
    assert "--register" in job.command
    assert job.command[job.command.index("--register") + 1] == str(sweep_file)


def test_no_register_flag_when_none_is_given(tmp_path: Path) -> None:
  job = build_jobs(sweep(1), workdir=tmp_path, manifest=tmp_path / "m.json")[0]
  assert "--register" not in job.command


# --------------------------------------------------------------------------- the shipped study


SHIPPED_SWEEPS = (
  ("conditioning_ablation", 30),
  ("k_sweep", 12),
  ("scope_study", 12),
  ("resolution_sweep", 8),
  ("seed_replicates", 15),
)


@pytest.mark.parametrize(("name", "expected"), SHIPPED_SWEEPS)
def test_each_shipped_sweep_expands_to_unique_cells(
  name: str, expected: int, tmp_path: Path
) -> None:
  """Every cell of the real study, checked for a loadable config and a distinct identity."""
  from csc.configs.loader import load_sweep

  configs = load_sweep(Path("configs/sweeps") / f"{name}.py")
  assert len(configs) == expected, f"{name} produced {len(configs)} cells, expected {expected}"

  jobs = build_jobs(configs, workdir=tmp_path / name, manifest=tmp_path / "m.json")
  assert len({j.name for j in jobs}) == len(jobs)


def test_the_k_sweep_varies_only_k() -> None:
  """A sweep that changes two things at once cannot attribute the difference to either."""
  from csc.configs.loader import load_sweep

  configs = load_sweep(Path("configs/sweeps/k_sweep.py"))
  by_seed = [c for c in configs if c.train.seed == 0]

  assert {c.model.conditioning.k_max for c in by_seed} == {1, 2, 4, 8}
  assert len({c.model.conditioning.mechanism for c in by_seed}) == 1
  assert len({c.model.conditioning.scope for c in by_seed}) == 1


def test_the_scope_study_covers_every_trained_scope() -> None:
  from csc.configs.loader import load_sweep

  configs = load_sweep(Path("configs/sweeps/scope_study.py"))
  assert {c.model.conditioning.scope for c in configs} == {
    "same_realization",
    "same_cn2",
    "global",
  }


def test_the_scope_study_always_scores_against_the_null() -> None:
  """``shuffled`` is the check that the model was using the references at all.

  It costs no training run -- it permutes an already-built batch at evaluation -- so there is no
  reason for any cell to omit it, and a cell that did would report an unfalsifiable improvement.
  """
  from csc.configs.loader import load_sweep

  for config in load_sweep(Path("configs/sweeps/scope_study.py")):
    assert "shuffled" in config.eval.scope_sweep, f"{config.name} omits the null test"


def test_the_resolution_sweep_keeps_pooling_and_array_size_apart() -> None:
  """**The distinction the previous pipeline lost.**

  ``sensor_pool`` is physical binning that destroys information; ``array_resolution`` is what the
  network receives.  Conflating them is what let 500x500 arrays carrying 100x100 of information
  be reported as a 500px experiment.
  """
  from csc.configs.loader import load_sweep

  configs = load_sweep(Path("configs/sweeps/resolution_sweep.py"))
  resolutions = {c.data.array_resolution for c in configs}
  assert resolutions == {500, 250, 100, 50}

  for config in configs:
    # The dataset name records the binning; the config records what the network sees.  They
    # must agree about which experiment this is.
    assert f"res{config.data.array_resolution}_" in config.data.dataset


def test_the_replicates_sweep_has_enough_seeds_to_estimate_a_spread() -> None:
  """Three samples estimate a standard deviation badly, and the study's claim is a difference."""
  from csc.configs.loader import load_sweep

  configs = load_sweep(Path("configs/sweeps/seed_replicates.py"))
  for mechanism in ("none", "film", "bn_adapt"):
    seeds = {c.train.seed for c in configs if f"/{mechanism}/" in c.name}
    assert len(seeds) >= 5, f"{mechanism} has only {len(seeds)} replicates"


def test_every_sweep_cell_is_reproducible_from_its_name() -> None:
  """The name carries the seed, so a result can be traced back without opening the config."""
  from csc.configs.loader import load_sweep

  for name, _ in SHIPPED_SWEEPS:
    for config in load_sweep(Path("configs/sweeps") / f"{name}.py"):
      assert f"seed{config.train.seed}" in config.name, config.name
