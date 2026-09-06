#!/usr/bin/env python
"""Answer the study's question: within each pair, did conditioning help?

A pair is one architecture trained twice, identical but for its conditioning, so the comparison is
a *difference*, not a ranking.  Reporting the two accuracies side by side and letting a reader
eyeball them wastes the design: the pairing is what removes architecture, seed and schedule from
the comparison, and only a paired statistic uses it.

Three things are reported, in increasing order of what they can support.

**Per pair, per turbulence level.**  The accuracy difference, with McNemar's test on the stored
per-sample predictions.  McNemar is the right test here because both models saw the same evaluation
samples in the same order: only the samples they disagree on carry information, and the null is
that those split evenly.

**Per pair, overall.**  The difference pooled across turbulence levels, which is the number a
reader will quote.

**Across the eight pairs.**  The sign test.  Eight architectures are eight near-independent
experiments, so "how many of eight improved" is a claim about the *problem* rather than about any
one network -- and it is exactly a binomial under the null, needing no assumption about how
accuracy is distributed.

    python scripts/compare_pairs.py --runs runs/pairs
    python scripts/compare_pairs.py --runs runs/pairs --out results/conditioning.md

Imports only h5py and numpy, like everything else on the analysis path.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np


def sign_test(deltas: list[float]) -> tuple[int, int, float]:
  """Two-sided binomial test on the signs of the paired differences.

  Ties count for neither side and leave the sample, which is the standard treatment: a pair that
  came out exactly equal is evidence about neither direction.

  Args:
    deltas: one difference per pair, conditioned minus unconditioned.

  Returns:
    Positives, non-tied pairs, and the two-sided p-value.  ``p`` is 1.0 when nothing is left.
  """
  wins = sum(1 for d in deltas if d > 0)
  total = sum(1 for d in deltas if d != 0)
  if total == 0:
    return 0, 0, 1.0
  tail = sum(
    math.comb(total, k) for k in range(total + 1) if abs(k - total / 2) >= abs(wins - total / 2)
  )
  return wins, total, min(1.0, tail / 2**total)


def group_runs(root: Path) -> dict:
  """Index every evaluated run under ``root`` by the cell it belongs to.

  Run names are ``pairs/<cell>/<backbone>/<arm>/seed<N>``, and the directory layout mirrors that,
  so the grouping is read off the path rather than out of a side file that could disagree with it.

  Args:
    root: sweep workdir.

  Returns:
    ``{(cell, backbone, seed): {arm: results.h5 path}}``.
  """
  from csc.eval.io import read_attrs_of

  groups: dict = {}
  for path in sorted(root.glob("**/eval/best/results.h5")):
    try:
      attrs = read_attrs_of(path)
    except OSError:  # pragma: no cover - a run still being written
      continue
    parts = str(attrs.get("experiment", "")).split("/")
    if len(parts) != 5 or parts[0] != "pairs":
      continue
    _, cell, backbone, arm, seed = parts
    groups.setdefault((cell, backbone, seed), {})[arm] = path
  return groups


def compare(plain: Path, cond: Path) -> list[dict]:
  """One row per evaluation dataset, with the paired test.

  Args:
    plain: the unconditional arm's ``results.h5``.
    cond: the conditioned arm's.

  Returns:
    Rows with the dataset, its Cn2, both accuracies, the difference and McNemar's p-value.
  """
  from csc.eval.io import load_results, paired_correctness, select
  from csc.eval.metrics.bootstrap import mcnemar_test

  accuracy: dict[str, dict[str, float]] = {}
  cn2_of: dict[str, float] = {}
  for arm, path in (("plain", plain), ("cond", cond)):
    rows = select(load_results(path, add_attrs=False), metric="accuracy")
    accuracy[arm] = dict(zip(rows["dataset"], rows["value"], strict=False))
    cn2_of.update(zip(rows["dataset"], rows["cn2"], strict=False))

  out = []
  for dataset in sorted(set(accuracy["plain"]) & set(accuracy["cond"])):
    row = {
      "dataset": dataset,
      "cn2": float(cn2_of.get(dataset, float("nan"))),
      "plain": float(accuracy["plain"][dataset]),
      "cond": float(accuracy["cond"][dataset]),
    }
    row["delta"] = row["cond"] - row["plain"]
    # The paired test needs the per-sample predictions, which live beside the metrics rather than
    # inside them: `results.h5` holds the aggregates, `predictions.h5` the logits and targets.
    try:
      correct_plain, correct_cond = paired_correctness(
        str(plain.with_name("predictions.h5")),
        str(cond.with_name("predictions.h5")),
        dataset,
      )
    except (KeyError, OSError, ValueError):
      # Predictions were not stored (``eval.save_predictions=False``), or the two runs saw
      # different samples.  The accuracies are still comparable; only the paired test is
      # unavailable, and reporting that beats inventing a p-value.
      row["p"] = float("nan")
      row["n"] = 0
    else:
      test = mcnemar_test(correct_cond, correct_plain)
      row["p"] = float(test.p_value)
      row["n"] = int(test.n_discordant)
    out.append(row)
  return out


def heldout_levels(cell: str) -> tuple[float, ...]:
  """The turbulence levels a cell's training view withheld.

  Args:
    cell: the cell name, e.g. ``extrap-coarse125``.

  Returns:
    The withheld levels, or empty when the cell trained on the whole grid.  The extrapolation and
    interpolation scenarios are the point of the study, and their result is the accuracy on levels
    the model never saw -- which is only visible if those rows are separated from the rest.
  """
  from csc.cn2 import heldout_sets

  interpolation, extrapolation = heldout_sets()
  if cell.startswith("extrap"):
    return extrapolation
  if cell.startswith("interp"):
    return interpolation
  return ()


def split_by_exposure(rows: list[dict], withheld: tuple[float, ...]) -> tuple[list, list]:
  """Separate the per-level rows a model trained on from the ones it did not.

  Args:
    rows: per-dataset rows from :func:`compare`.
    withheld: the levels the training view excluded.

  Returns:
    ``(seen, unseen)``, both excluding the aggregate datasets.
  """
  levels = [r for r in rows if "all_cn2" not in r["dataset"] and "only" not in r["dataset"]]
  unseen = [r for r in levels if any(abs(r["cn2"] - c) < 1e-4 * c for c in withheld)]
  seen = [r for r in levels if r not in unseen]
  return seen, unseen


def render(groups: dict, note: str) -> str:
  """The report.

  Args:
    groups: what :func:`group_runs` returned.
    note: one line describing the study, or empty.

  Returns:
    Markdown.
  """
  lines = ["# Does conditioning help?", ""]
  if note:
    lines += [note, ""]

  cells = sorted({cell for cell, _, _ in groups})
  for cell in cells:
    members = {k: v for k, v in groups.items() if k[0] == cell}
    complete = {k: v for k, v in members.items() if "plain" in v and "cond" in v}
    lines += [f"## {cell}", ""]
    if not complete:
      lines += [f"_{len(members)} runs, no complete pairs yet._", ""]
      continue

    lines += [
      "| backbone | seed | plain | conditioned | Δ | McNemar p |",
      "|---|---|---|---|---|---|",
    ]
    deltas: list[float] = []
    for (_, backbone, seed), arms in sorted(complete.items()):
      rows = compare(arms["plain"], arms["cond"])
      pooled = [r for r in rows if "all_cn2" in r["dataset"]]
      overall = pooled[0] if pooled else max(rows, key=lambda r: r["n"])
      deltas.append(overall["delta"])
      p = "n/a" if math.isnan(overall["p"]) else f"{overall['p']:.3g}"
      lines.append(
        f"| {backbone} | {seed} | {overall['plain']:.4f} | {overall['cond']:.4f} | "
        f"{overall['delta']:+.4f} | {p} |"
      )

    wins, total, p_sign = sign_test(deltas)
    mean = float(np.mean(deltas)) if deltas else float("nan")
    lines += [
      "",
      f"**{wins} of {total} pairs improved**, mean Δ accuracy {mean:+.4f}, "
      f"sign-test p = {p_sign:.3g}.",
      "",
    ]

    # For a holdout scenario the answer is the gap between these two columns: conditioning is
    # supposed to help most where the model has no training experience to fall back on.
    withheld = heldout_levels(cell)
    if withheld:
      lines += [
        f"Levels withheld from training: {', '.join(f'{c:.1e}' for c in withheld)}.",
        "",
        "| backbone | seed | Δ on levels seen | Δ on levels withheld |",
        "|---|---|---|---|",
      ]
      gaps: list[float] = []
      for (_, backbone, seed), arms in sorted(complete.items()):
        seen, unseen = split_by_exposure(compare(arms["plain"], arms["cond"]), withheld)
        if not seen or not unseen:
          continue
        seen_delta = float(np.mean([r["delta"] for r in seen]))
        unseen_delta = float(np.mean([r["delta"] for r in unseen]))
        gaps.append(unseen_delta - seen_delta)
        lines.append(f"| {backbone} | {seed} | {seen_delta:+.4f} | {unseen_delta:+.4f} |")
      if gaps:
        wins_gap, total_gap, p_gap = sign_test(gaps)
        lines += [
          "",
          f"**Conditioning helped more on withheld levels in {wins_gap} of {total_gap} pairs**, "
          f"mean gap {float(np.mean(gaps)):+.4f}, sign-test p = {p_gap:.3g}.",
          "",
        ]

    # Per-turbulence-level detail: the whole question is whether the benefit grows with the
    # channel, and a single pooled number cannot show that.
    lines += ["<details><summary>per turbulence level</summary>", ""]
    for (_, backbone, seed), arms in sorted(complete.items()):
      lines += [
        f"`{backbone}` seed {seed}",
        "",
        "| Cn² | plain | conditioned | Δ | p |",
        "|---|---|---|---|---|",
      ]
      for row in sorted(compare(arms["plain"], arms["cond"]), key=lambda r: r["cn2"]):
        if "all_cn2" in row["dataset"]:
          continue
        p = "n/a" if math.isnan(row["p"]) else f"{row['p']:.3g}"
        lines.append(
          f"| {row['cn2']:.1e} | {row['plain']:.4f} | {row['cond']:.4f} "
          f"| {row['delta']:+.4f} | {p} |"
        )
      lines.append("")
    lines += ["</details>", ""]
  return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
  """Build the paired comparison.

  Args:
    argv: command-line arguments; defaults to ``sys.argv``.

  Returns:
    Process exit status.
  """
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--runs", default="runs/pairs", help="sweep workdir")
  parser.add_argument("--out", default=None, help="write markdown here instead of stdout")
  parser.add_argument("--note", default="", help="one line describing the study")
  args = parser.parse_args(sys.argv[1:] if argv is None else argv)

  groups = group_runs(Path(args.runs))
  if not groups:
    print(f"no evaluated pair runs under {args.runs}", file=sys.stderr)
    return 1

  report = render(groups, args.note)
  if args.out:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)
    print(f"wrote {out}")
  else:
    print(report)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
