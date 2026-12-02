"""The run directory: everything needed to understand, reproduce or resume a run.

Provenance is written **before** training starts, not after it succeeds.  A run that crashes in its
first epoch is exactly the one you need to diagnose, and a directory containing only a stack trace
is not enough.

The config file is copied *verbatim* alongside the resolved JSON.  The JSON is what the code reads
back; the original file is what a person reads, comments and all, and it answers "what did I
actually run?" without reconstructing a dataclass tree in their head.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from csc.configs.serialize import config_hash, write_json
from csc.utils.env import env_info, utc_now_iso
from csc.utils.git import git_info

__all__ = ["RunDirectory", "create_run_directory"]

#: Written when a run completes successfully.  The sweep scheduler reads it to decide what to skip
#: on a resume, so it must appear only after everything else has been flushed.
DONE_SENTINEL = "DONE"
STATUS_FILE = "STATUS"


@dataclasses.dataclass(frozen=True)
class RunDirectory:
  """Paths within one run, and the small amount of state the trainer writes to them."""

  root: Path

  @property
  def logs(self) -> Path:
    return self.root / "logs"

  @property
  def checkpoints(self) -> Path:
    return self.root / "checkpoints"

  @property
  def artifacts(self) -> Path:
    return self.root / "artifacts"

  @property
  def evaluations(self) -> Path:
    return self.root / "eval"

  @property
  def config_json(self) -> Path:
    return self.root / "config.json"

  @property
  def curves(self) -> Path:
    return self.logs / "curves.h5"

  @property
  def train_metrics(self) -> Path:
    return self.logs / "train_metrics.jsonl"

  @property
  def eval_metrics(self) -> Path:
    return self.logs / "eval_metrics.jsonl"

  @property
  def is_complete(self) -> bool:
    """Whether a previous run of this directory finished.

    The sweep scheduler uses this to skip finished work on a resume, so it deliberately checks
    for the sentinel rather than for the presence of a checkpoint -- a checkpoint exists
    halfway through too.
    """
    return (self.root / DONE_SENTINEL).exists()

  def set_status(self, status: str, **extra: Any) -> None:
    (self.root / STATUS_FILE).write_text(
      json.dumps({"status": status, "time": utc_now_iso(), **extra}) + "\n"
    )

  def mark_done(self, summary: dict[str, Any] | None = None) -> None:
    if summary is not None:
      (self.root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    self.set_status("DONE")
    (self.root / DONE_SENTINEL).touch()

  def mark_failed(self, reason: str) -> None:
    self.set_status("FAILED", reason=reason)


def _pip_freeze() -> str:
  try:
    result = subprocess.run(
      [sys.executable, "-m", "pip", "freeze"],
      capture_output=True,
      text=True,
      timeout=120,
      check=False,
    )
    return result.stdout if result.returncode == 0 else ""
  except (OSError, subprocess.SubprocessError):  # pragma: no cover - environment dependent
    return ""


def create_run_directory(
  config: Any,
  *,
  workdir_root: str | Path = "runs",
  config_source: str | Path | None = None,
  overrides: dict[str, str] | None = None,
  run_id: str | None = None,
  resume: bool = False,
  probe_gpus: bool = True,
  freeze_requirements: bool = True,
) -> RunDirectory:
  """Create (or reopen) a run directory and write its provenance.

  Args:
      config: the resolved :class:`~csc.configs.experiment.ExperimentConfig`.
      workdir_root: where runs live.
      config_source: the ``.py`` file the config came from, copied verbatim.
      overrides: the command-line overrides applied, recorded separately from the resolved config
          so "what did I change?" is answerable without diffing against a baseline.
      run_id: directory name.  Defaults to a timestamp plus the config hash, so two runs of the
          same config are distinguishable while an identical relaunch is recognisable.
      resume: reopen an existing directory instead of refusing it.
      probe_gpus: record ``nvidia-smi`` output.  Off in tests; it costs ~100 ms.
      freeze_requirements: record ``pip freeze``.  Off in tests; it is slow.
  """
  digest = config_hash(config)
  if run_id is None:
    stamp = utc_now_iso().replace("-", "").replace(":", "").replace("Z", "")
    run_id = f"{stamp.replace('T', '-')}-{digest}"

  root = Path(workdir_root) / getattr(config, "name", "run") / run_id
  if root.exists() and not resume and any(root.iterdir()):
    raise FileExistsError(
      f"run directory {root} already exists and is not empty. Pass resume=True to continue "
      "it, or choose a different run_id -- overwriting would destroy the checkpoint and the "
      "provenance of whatever ran there before."
    )

  for directory in (root, root / "logs", root / "checkpoints", root / "artifacts", root / "eval"):
    directory.mkdir(parents=True, exist_ok=True)

  run = RunDirectory(root=root)
  run.set_status("RUNNING")

  write_json(config, run.config_json)
  (root / "config_hash.txt").write_text(digest + "\n")
  if overrides:
    (root / "overrides.json").write_text(json.dumps(overrides, indent=2, sort_keys=True) + "\n")

  if config_source is not None:
    source = Path(config_source)
    if source.is_file():
      shutil.copy(source, root / "config.py")
      # A config that imports a sibling helper is only reproducible with that helper too.
      for sibling in source.parent.glob("_*.py"):
        shutil.copy(sibling, root / sibling.name)
      for sibling in source.parent.parent.glob("_*.py"):
        shutil.copy(sibling, root / sibling.name)

  git = git_info()
  metadata = {
    "run_id": run_id,
    "config_hash": digest,
    "experiment": getattr(config, "name", None),
    "tags": list(getattr(config, "tags", ())),
    "git": git.to_dict(),
    "env": env_info(probe_gpus=probe_gpus).to_dict(),
    "config_source": str(config_source) if config_source else None,
  }
  (root / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")

  # A dirty tree is not an error -- research runs from uncommitted work constantly -- but the
  # diff has to be recoverable, or the run is not reproducible at all.
  if git.patch:
    (root / "git.patch").write_text(git.patch)

  if freeze_requirements:
    frozen = _pip_freeze()
    if frozen:
      (root / "requirements.lock.txt").write_text(frozen)

  return run
