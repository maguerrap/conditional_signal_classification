#!/usr/bin/env python3
"""Audit of the accuracy numbers used in the paper.

Part A -- internal consistency of every results.h5 under runs/pilot_study (no model needed):
  * every per-C_n^2 test set has 750 samples and the all_cn2 set 9,750 (or 2,250 / the right count
    for the extrapolation view);
  * stored accuracy == trace(confusion) / sum(confusion) for every dataset;
  * all_cn2 accuracy == sample-weighted mean of the per-C_n^2 accuracies;
  * the confusion-matrix row sums are the class supports (50 per class per level);
  * the evaluated checkpoint step equals summary.json's best_step (best-by-validation checkpoint).

Part B -- independent re-evaluation of selected checkpoints, bypassing the repo's data pipeline,
evaluator and metric code:
  * the test shards are read directly with h5py from the manifest the run was trained with;
  * inputs are rebuilt by hand: intensity |psi|^2, per-image z-score (eps 1e-8), pilots in fixed
    mode order (same_realization scope), cond_mask = 1, cond_chars = pilot index;
  * the checkpoint is restored STRICTLY with orbax (no warm-start fallback);
  * accuracy = mean(argmax(logits) == class index), per C_n^2 shard, compared with results.h5.

Usage:  JAX_PLATFORMS=cpu python scripts/paper/audit_accuracy.py [--part A|B|AB]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "pilot_study"
KEY_ALL = "scalars/lg15/res50_bin20/test/all_cn2/accuracy"


# ----------------------------------------------------------------------------------------------
# Part A
# ----------------------------------------------------------------------------------------------
def _table(f) -> dict:
  out = {}
  for r in f["table"][:]:
    ds = r["dataset"].decode() if isinstance(r["dataset"], bytes) else r["dataset"]
    m = r["metric"].decode() if isinstance(r["metric"], bytes) else r["metric"]
    out[(ds, m)] = float(r["value"])
  return out


def part_a(all_runs: bool = False) -> None:
  files = sorted(RUNS.glob("*/*/*/seed*/*/eval/*/results.h5"))
  files = [f for f in files if "_stale_hash" not in str(f)]
  if not all_runs:
    files = [f for f in files if "hrmix" in f.relative_to(RUNS).parts[0]]
  problems: list[str] = []
  n_checked = 0
  sizes: dict[int, int] = {}
  step_mismatch = 0
  for path in files:
    try:
      with h5py.File(path, "r") as f:
        names = [n.decode() if isinstance(n, bytes) else n for n in f["meta/dataset_names"][:]]
        counts = f["meta/n_samples"][:]
        for name, n in zip(names, counts, strict=False):
          sizes[int(n)] = sizes.get(int(n), 0) + 1
          conf = f[f"confusion/{name}/counts"][:]
          acc = float(f[f"scalars/{name}/accuracy"][()])
          if conf.sum() != n:
            problems.append(f"{path}: {name} confusion sum {conf.sum()} != n {n}")
          if abs(np.trace(conf) / conf.sum() - acc) > 1e-9:
            problems.append(f"{path}: {name} acc {acc} != trace/sum {np.trace(conf) / conf.sum()}")
          rows = conf.sum(1)
          if len(set(rows.tolist())) != 1:
            problems.append(f"{path}: {name} unequal class supports {rows.tolist()}")
        per = [(n, c) for n, c in zip(names, counts, strict=False) if "/cn2_" in n]
        alln = [n for n in names if n.endswith("/all_cn2")]
        if per and alln:
          w = np.array([c for _, c in per], float)
          a = np.array([float(f[f"scalars/{n}/accuracy"][()]) for n, _ in per])
          a_all = float(f[f"scalars/{alln[0]}/accuracy"][()])
          n_all = int(counts[names.index(alln[0])])
          if n_all == int(w.sum()) and abs((a * w).sum() / w.sum() - a_all) > 1e-9:
            problems.append(f"{path}: all_cn2 {a_all} != weighted mean {(a * w).sum() / w.sum()}")
        attrs = dict(f.attrs)
      run = path.parents[2]
      summ = run / "summary.json"
      if path.parent.name == "best" and summ.exists() and "checkpoint_step" in attrs:
        best = json.loads(summ.read_text()).get("best_step")
        if best is not None and int(attrs["checkpoint_step"]) != int(best):
          step_mismatch += 1
          if step_mismatch <= 5:
            problems.append(
              f"{path}: checkpoint_step {attrs['checkpoint_step']} != best_step {best}"
            )
      n_checked += 1
    except Exception as exc:
      problems.append(f"{path}: unreadable ({exc})")
  print(f"[A] results.h5 files checked: {n_checked}")
  print(f"[A] dataset sizes seen (n_samples: count): {dict(sorted(sizes.items()))}")
  print(f"[A] checkpoint_step != best_step: {step_mismatch}")
  print(f"[A] problems: {len(problems)}")
  for p in problems[:25]:
    print("    ", p)


# ----------------------------------------------------------------------------------------------
# Part B
# ----------------------------------------------------------------------------------------------
def _zscore(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
  m = x.mean(axis=(-3, -2, -1), keepdims=True)
  s = x.std(axis=(-3, -2, -1), keepdims=True)
  return ((x - m) / (s + eps)).astype(np.float32)


def _manifest_of(run: Path) -> Path:
  argv = json.loads((run / "metadata.json").read_text())["env"]["argv"]
  return ROOT / argv[argv.index("--manifest") + 1]


def _restore_strict(run: Path):
  import orbax.checkpoint as ocp
  from flax import nnx

  from csc.configs.serialize import read_json
  from csc.models.build import build_model

  config = read_json(run / "config.json")
  model = build_model(config.model, rngs=nnx.Rngs(0))
  target = (run / "checkpoints" / "best" / "state").resolve()
  restored = ocp.StandardCheckpointer().restore(target, target=nnx.state(model))
  nnx.update(model, restored)
  model.eval()
  return config, model


def reevaluate(run: Path, eval_name: str = "best", k_eval: int | None = None) -> dict:
  config, model = _restore_strict(run)
  cond_cfg = config.model.conditioning
  mech = cond_cfg.mechanism
  if mech != "none":
    assert cond_cfg.scope == "same_realization", f"only same_realization is re-implemented ({run})"
  k = (k_eval if k_eval is not None else cond_cfg.k_max) if mech != "none" else 0
  k_slots = max(cond_cfg.k_max, k) if mech != "none" else 0
  if mech not in ("none", "channel_concat") and 0 < k < 4:
    raise ValueError("set-encoder arms draw a random pilot subset for K<4; not re-implemented")

  manifest = json.loads(_manifest_of(run).read_text())
  mroot = _manifest_of(run).parent
  tests = sorted([s for s in manifest["shards"] if s["split"] == "test"], key=lambda s: s["cn2"])

  with h5py.File(run / "eval" / eval_name / "results.h5", "r") as f:
    table = _table(f)

  out = {}
  for s in tests:
    with h5py.File(mroot / s["path"], "r") as f:
      sym = np.abs(f["psi_symbol"][:]) ** 2  # (R, 15, H, W)
      pil = np.abs(f["psi_pilot"][:]) ** 2 if mech != "none" else None
      seeds = f["seeds"][:]
    r, c, h, w = sym.shape
    x = _zscore(sym.reshape(r * c, h, w, 1))
    y = np.tile(np.arange(c), r)
    cond = mask = chars = None
    if mech != "none":
      p = pil.reshape(r * c, 4, h, w, 1)
      cond = np.zeros((r * c, k_slots, h, w, 1), np.float32)
      mask = np.zeros((r * c, k_slots), bool)
      chars = np.full((r * c, k_slots), -1, np.int32)
      if k > 0:
        cond[:, :k] = _zscore(p[:, :k])  # first K pilots, fixed order
        mask[:, :k] = True
        chars[:, :k] = np.arange(k, dtype=np.int32)
    logits = []
    for i in range(0, r * c, 250):
      sl = slice(i, i + 250)
      o = model(
        x[sl],
        cond=None if cond is None else cond[sl],
        cond_mask=None if mask is None else mask[sl],
        cond_chars=None if chars is None else chars[sl],
        cond_scalar=None,
        train=False,
      )
      logits.append(np.asarray(o.logits))
    pred = np.concatenate(logits).argmax(-1)
    acc = float((pred == y).mean())
    name = f"lg15/res50_bin20/test/cn2_{s['cn2']:.1e}"
    stored = table.get((name, "accuracy"), np.nan)
    out[s["cn2"]] = (acc, stored, r * c, int(seeds.min()), int(seeds.max()))
  return out


def part_b() -> None:
  def first(pattern: str) -> Path | None:
    hits = sorted(glob.glob(str(RUNS / pattern)))
    hits = [h for h in hits if os.path.exists(os.path.join(h, "DONE"))]
    return Path(hits[-1]) if hits else None

  cases = [
    ("hrmix resnet plain", "all_per_image_zscore_10k_hrmix/resnet/plain/seed0/*", "best", None),
    (
      "hrmix resnet concat",
      "all_per_image_zscore_10k_hrmix/resnet/same_real_spatial/seed0/*",
      "best",
      None,
    ),
    (
      "hrmix resnet FiLM",
      "all_per_image_zscore_10k_hrmix/resnet/same_real_global/seed0/*",
      "best",
      None,
    ),
    ("hrmix vit plain", "all_per_image_zscore_10k_hrmix/vit/plain/seed1/*", "best", None),
    (
      "hrmix vit concat",
      "all_per_image_zscore_10k_hrmix/vit/same_real_spatial/seed1/*",
      "best",
      None,
    ),
    (
      "hrmix vit AdaLN-Zero",
      "all_per_image_zscore_10k_hrmix/vit/same_real_global/seed1/*",
      "best",
      None,
    ),
    (
      "hrmix fno concat",
      "all_per_image_zscore_10k_hrmix/fno/same_real_spatial/seed2/*",
      "best",
      None,
    ),
    (
      "hrmix kfix1 resnet concat",
      "all_per_image_zscore_10k_hrmix_kfix1/resnet/same_real_spatial/seed0/*",
      "best",
      None,
    ),
    (
      "hrmix kuni resnet concat @K=2",
      "all_per_image_zscore_10k_hrmix_kuni/resnet/same_real_spatial/seed0/*",
      "best_k2",
      2,
    ),
    (
      "hrmix kuni resnet concat @K=0",
      "all_per_image_zscore_10k_hrmix_kuni/resnet/same_real_spatial/seed0/*",
      "best_k0",
      0,
    ),
  ]
  worst = 0.0
  for label, pattern, eval_name, k in cases:
    run = first(pattern)
    if run is None or not (run / "eval" / eval_name / "results.h5").exists():
      print(f"[B] {label}: SKIPPED (run or eval/{eval_name} missing)")
      continue
    try:
      res = reevaluate(run, eval_name, k)
    except Exception as exc:
      print(f"[B] {label}: ERROR {type(exc).__name__}: {exc}")
      continue
    diffs = [abs(a - s) for a, s, *_ in res.values()]
    mine = np.mean([a for a, *_ in res.values()])
    stored = np.mean([s for _, s, *_ in res.values()])
    strong = [c for c in sorted(res)][-4:]
    print(
      f"[B] {label:32s} manifest={_manifest_of(run).parent.name:22s} "
      f"overall mine={100 * mine:6.2f} stored={100 * stored:6.2f}  "
      f"strong mine={100 * np.mean([res[c][0] for c in strong]):6.2f} "
      f"stored={100 * np.mean([res[c][1] for c in strong]):6.2f}  "
      f"max|diff|={100 * max(diffs):.3f} pp  n/level={sorted({v[2] for v in res.values()})}"
    )
    worst = max(worst, max(diffs))
  print(f"[B] largest per-level discrepancy over all audited checkpoints: {100 * worst:.3f} pp")


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--part", default="AB")
  ap.add_argument(
    "--all-runs",
    action="store_true",
    help="in Part A, audit all runs under runs/pilot_study (default: *hrmix* runs only)",
  )
  args = ap.parse_args()
  sys.path.insert(0, str(ROOT))
  if "A" in args.part:
    part_a(all_runs=args.all_runs)
  if "B" in args.part:
    part_b()
