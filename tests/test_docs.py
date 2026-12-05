"""The documentation and agent guides must describe code that exists.

Docs rot faster than anything else in a project, and they rot silently: a renamed function leaves
the prose reading perfectly well while pointing at nothing.  These tests check the claims that are
*checkable* -- file paths, symbol names, dataset names, links -- so a rename fails here rather than
wasting somebody's afternoon.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
AGENTS = ROOT / "AGENTS.md"
SCRIPTS_README = ROOT / "scripts" / "README.md"
PAPER_SCRIPTS_README = ROOT / "optics_letters" / "scripts" / "README.md"
SKILLS = sorted((ROOT / ".agents" / "skills").rglob("*.md"))


def markdown_files() -> list[Path]:
  return [README, AGENTS, SCRIPTS_README, PAPER_SCRIPTS_README, *SKILLS]


def backticked(text: str) -> list[str]:
  """Inline code spans, which is where file paths and symbol names live."""
  return re.findall(r"`([^`\n]+)`", text)


# --------------------------------------------------------------------------- core guides exist


def test_core_guides_are_present() -> None:
  assert README.is_file()
  assert AGENTS.is_file()
  assert (ROOT / ".agents" / "skills" / "csc-codebase" / "SKILL.md").is_file()
  assert (ROOT / ".agents" / "skills" / "reproduce-paper" / "SKILL.md").is_file()


def test_the_readme_links_to_agent_guides() -> None:
  body = README.read_text()
  for target in (
    "AGENTS.md",
    ".agents/skills/csc-codebase/SKILL.md",
    ".agents/skills/reproduce-paper/SKILL.md",
  ):
    assert target in body, f"the README never mentions {target}"


# --------------------------------------------------------------------------- links resolve


@pytest.mark.parametrize("path", markdown_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_resolve(path: Path) -> None:
  """A broken link is the cheapest kind of documentation rot to catch."""
  broken = []
  for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", path.read_text()):
    if target.startswith(("http://", "https://", "#", "mailto:", "file://", "conversation://")):
      continue
    resolved = (path.parent / target.split("#")[0]).resolve()
    if not resolved.exists():
      broken.append(target)
  assert not broken, f"{path.relative_to(ROOT)} links to missing files: {broken}"


# --------------------------------------------------------------------------- code references


@pytest.mark.parametrize("path", markdown_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_referenced_source_paths_exist(path: Path) -> None:
  """Every backticked path that looks like a file in this repo must be one."""
  missing = []
  for span in backticked(path.read_text()):
    candidate = span.split(":")[0].strip().split()[0]
    if not candidate.startswith(
      ("csc/", "tests/", "configs/", "scripts/", "optics_letters/", "legacy/")
    ):
      continue
    if any(ch in candidate for ch in ("<", "*", "{", "...")) or "..." in candidate:
      continue
    if candidate.endswith("/"):
      if not (ROOT / candidate).is_dir():
        missing.append(candidate)
    elif not (ROOT / candidate).exists():
      missing.append(candidate)
  assert not missing, (
    f"{path.relative_to(ROOT)} names paths that do not exist: {sorted(set(missing))}"
  )


def test_referenced_entrypoints_are_registered() -> None:
  """The commands the docs tell people to run have to be commands."""
  import tomllib

  scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]
  body = "\n".join(p.read_text() for p in markdown_files())
  skill_names = {p.parent.name for p in SKILLS if p.name == "SKILL.md"}
  for command in re.findall(r"(?<![/\w-])(csc-[a-z]+(?:-[a-z]+)*)(?![/\w-])", body):
    if command in skill_names:
      continue
    assert command in scripts, f"the docs mention {command}, which is not an entrypoint"


def test_referenced_test_names_exist() -> None:
  """The docs cite regression tests as evidence; a citation to nothing is worse than none."""
  cited = set()
  for path in markdown_files():
    cited.update(
      name for name in backticked(path.read_text()) if name.startswith("test_") and "*" not in name
    )
  if not cited:
    pytest.skip("no tests are cited")

  defined = set()
  for path in (ROOT / "tests").rglob("test_*.py"):
    defined.update(re.findall(r"^def (test_\w+)", path.read_text(), re.MULTILINE))
    defined.add(path.name)

  missing = sorted(name for name in cited if name not in defined)
  assert not missing, f"the docs cite tests that do not exist: {missing}"


def test_referenced_dataset_names_are_registered() -> None:
  """Dataset names in the docs must resolve, or a reader following them hits a KeyError."""
  import csc.data.registry  # noqa: F401
  from csc.registry import DATASETS

  body = "\n".join(p.read_text() for p in markdown_files())
  cited = {
    s
    for s in backticked(body)
    if s.startswith("lg15/") and not s.endswith("*") and "/" in s[len("lg15/") :]
  }
  missing = sorted(name for name in cited if name not in DATASETS)
  assert not missing, f"the docs name unregistered datasets: {missing}"
