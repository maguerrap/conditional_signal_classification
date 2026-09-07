"""Turning a sweep config into jobs.

A sweep file exposes ``get_sweep() -> list[ExperimentConfig]``, and this module turns that list
into commands the scheduler can run.  The only subtlety is naming.

**A job is named after its config hash, not its position in the list.**  The name is the key the
sweep state resumes on, so naming by enumeration order would mean that inserting one cell at the
top renames every cell below it and re-runs the entire sweep.  Hashing the resolved config also
makes the *right* thing happen when a cell is edited: its hash changes, so it alone re-runs, and
everything else is skipped.

Two cells that resolve to byte-identical configs are the same job.  That is usually a mistake in
the sweep file -- a loop variable that is not actually used -- and collapsing them silently would
hide it, so it is reported.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

from csc.configs.serialize import config_hash, write_json
from csc.parallel.scheduler import Job

__all__ = ["build_jobs", "job_name"]


def job_name(config) -> str:
  """``<experiment name>-<config hash>``.

  The name carries both because each half is needed for a different job: the experiment name is
  what a human scans a status table for, and the hash is what makes the identity stable under
  reordering and sensitive to an actual change in the configuration.
  """
  return f"{config.name.replace('/', '_')}-{config.config_hash}"


def build_jobs(
  configs: Sequence,
  *,
  workdir: Path,
  manifest: Path,
  python: str | None = None,
  register: str | Path | None = None,
  extra_args: Sequence[str] = (),
) -> list[Job]:
  """One job per config, each a fully resolved ``csc-train`` command.

  The config is written out as JSON next to the sweep state and passed by path.  Passing a
  hundred overrides on a command line instead would work, and would also mean the thing that ran
  is reconstructable only by re-parsing that command line correctly.

  ``register`` is the sweep file itself, forwarded to each job as ``--register``.  JSON carries a
  configuration's values but not the dataset names its source file registered, and a locally
  generated dataset exists only in that source file -- so without this every job dies on a
  ``KeyError`` naming the dataset the sweep was written to train on.
  """
  workdir = Path(workdir)
  config_dir = workdir / "configs"
  config_dir.mkdir(parents=True, exist_ok=True)

  seen: dict[str, str] = {}
  jobs: list[Job] = []
  for index, config in enumerate(configs):
    name = job_name(config)
    digest = config_hash(config)
    if name in seen:
      raise ValueError(
        f"cells {seen[name]} and {index} of the sweep both produce the job name {name!r}, "
        "so they have the same experiment name *and* the same resolved configuration. "
        "A sweep loop is probably varying something the config ignores; as written the "
        "second cell would overwrite the first's config file and silently not run."
      )
    seen[name] = str(index)

    config_path = config_dir / f"{name}.json"
    write_json(config, config_path)

    command = [
      python or sys.executable,
      "-m",
      "csc.launch.train",
      "--config",
      str(config_path),
      "--manifest",
      str(manifest),
      "--workdir",
      str(workdir),
      "--run-id",
      name,
      "--resume",
      *(["--register", str(register)] if register else []),
      *extra_args,
    ]
    jobs.append(
      Job(
        name=name,
        command=command,
        metadata={
          "experiment": config.name,
          "config_hash": digest,
          "model": config.model.name,
          "conditioning": config.model.conditioning.mechanism,
          "seed": config.train.seed,
        },
      )
    )
  return jobs
