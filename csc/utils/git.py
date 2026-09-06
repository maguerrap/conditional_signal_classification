"""Git provenance for a run.

Every run directory records the exact commit it was launched from, and — when the tree is dirty —
the full diff, so a result produced from uncommitted work can still be reproduced.  Research
codebases accumulate months of "which version produced figure 3?"; a 4 KB patch file in the run
directory answers it permanently.

All functions degrade gracefully: outside a repository, or with no ``git`` on PATH, they return
``None`` rather than raising.  A missing SHA must never be the reason a training job dies.
"""

from __future__ import annotations

import dataclasses
import shutil
import subprocess
from pathlib import Path

__all__ = ["GitInfo", "git_info"]

_TIMEOUT_S = 10


def _run(args: list[str], cwd: Path) -> str | None:
  """Run a git command, tolerating any failure.

  Args:
    args: arguments after ``git``.
    cwd: directory to run in.

  Returns:
    Stripped stdout, or ``None`` if git is missing, errors, or this is not a repository.
  """
  if shutil.which("git") is None:
    return None
  try:
    result = subprocess.run(
      ["git", *args],
      cwd=cwd,
      capture_output=True,
      text=True,
      timeout=_TIMEOUT_S,
      check=False,
    )
  except (OSError, subprocess.SubprocessError):
    return None
  if result.returncode != 0:
    return None
  return result.stdout.strip()


@dataclasses.dataclass(frozen=True)
class GitInfo:
  """A snapshot of the repository state at launch time.

  Attributes:
    sha: full commit hash, or ``None`` outside a repository.
    short_sha: abbreviated hash for display.
    branch: current branch name.
    dirty: whether the working tree had uncommitted changes.
    patch: the uncommitted diff, so a dirty run is still reproducible.
    remote: the origin URL.
  """

  sha: str | None = None
  short_sha: str | None = None
  branch: str | None = None
  dirty: bool = False
  #: Unified diff of tracked, uncommitted changes.  ``None`` when clean or unavailable.
  patch: str | None = None
  remote: str | None = None

  @property
  def available(self) -> bool:
    """Whether git provenance was collected at all."""
    return self.sha is not None

  def describe(self) -> str:
    """One-line summary, safe to print in any environment.

    Returns:
      Something like ``"a1b2c3d on main (dirty)"``, or a placeholder outside a repository.
    """
    if not self.available:
      return "no git information available"
    suffix = " (dirty)" if self.dirty else ""
    return f"{self.branch or 'DETACHED'}@{self.short_sha}{suffix}"

  def to_dict(self) -> dict[str, object]:
    """JSON-serialisable form.

    The patch is excluded; it is written to its own file so metadata stays small.

    Returns:
      The fields except ``patch``.
    """
    payload = dataclasses.asdict(self)
    payload.pop("patch")
    payload["describe"] = self.describe()
    return payload


def git_info(path: str | Path | None = None) -> GitInfo:
  """Collect git provenance for the repository containing ``path``.

  Args:
    path: any path inside the repository.  Defaults to this file's own location, so the
      answer describes the *installed* ``csc``, which is what actually ran.

  Returns:
    The repository state, or an empty ``GitInfo`` outside a repository.
  """
  start = Path(path) if path is not None else Path(__file__).resolve().parent
  cwd = start if start.is_dir() else start.parent
  if not cwd.exists():
    return GitInfo()

  sha = _run(["rev-parse", "HEAD"], cwd)
  if sha is None:
    return GitInfo()

  # `git status --porcelain` covers tracked modifications and untracked files alike; an empty
  # result is the only definition of "clean" that matches what a reader would expect.
  status = _run(["status", "--porcelain"], cwd) or ""
  dirty = bool(status)

  branch = _run(["rev-parse", "--abbrev-ref", "HEAD"], cwd)
  if branch == "HEAD":  # detached
    branch = None

  return GitInfo(
    sha=sha,
    short_sha=sha[:10],
    branch=branch,
    dirty=dirty,
    patch=(_run(["diff", "HEAD"], cwd) or None) if dirty else None,
    remote=_run(["config", "--get", "remote.origin.url"], cwd),
  )
