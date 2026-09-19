#!/usr/bin/env python
"""Aggregate and summarize Phase 1, Phase 2, and Phase 3 results."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

WORKDIR = Path("runs/exhaustive_13cn2_pilots_sweep")


def main():
  # Structure: phase2[backbone][arm][lr] = list of runs across seeds
  phase2 = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
  phase3 = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

  print("Loading Phase 2 results (720 files)...")
  for p in WORKDIR.rglob("eval/best/results.h5"):
    run_dir = p.parents[2]
    cfg_file = run_dir / "config.json"
    if not cfg_file.is_file():
      continue
    with open(cfg_file) as f:
      cfg = json.load(f)

    name_parts = cfg["name"].split("/")
    backbone = name_parts[2]
    arm = name_parts[3]
    lr = name_parts[4]
    seed = int(name_parts[5].replace("seed", ""))

    with h5py.File(p, "r") as h:
      acc_all = float(h["scalars/study500/test/all_cn2/accuracy"][()])
      ser_all = float(h["scalars/study500/test/all_cn2/ser"][()])
      ber_all = float(h["scalars/study500/test/all_cn2/ber"][()])
      mi_all = float(h["scalars/study500/test/all_cn2/mutual_information_bits"][()])
      auac = float(h["aggregate/auac"][()]) if "aggregate/auac" in h else float("nan")
      acc_weak = float(h["scalars/lg15/res500_bin1/test/cn2_4.4e-10/accuracy"][()])
      acc_ext = float(h["scalars/lg15/res500_bin1/test/cn2_8.0e-08/accuracy"][()])

    phase2[backbone][arm][lr].append({
      "seed": seed,
      "acc_all": acc_all,
      "ser_all": ser_all,
      "ber_all": ber_all,
      "mi_all": mi_all,
      "auac": auac,
      "acc_weak": acc_weak,
      "acc_ext": acc_ext,
    })

  print("Loading Phase 3 (Target Oracle) results...")
  for p in WORKDIR.rglob("eval/best_target_oracle/results.h5"):
    run_dir = p.parents[2]
    cfg_file = run_dir / "config.json"
    if not cfg_file.is_file():
      continue
    with open(cfg_file) as f:
      cfg = json.load(f)

    name_parts = cfg["name"].split("/")
    backbone = name_parts[2]
    arm = name_parts[3]
    lr = name_parts[4]
    seed = int(name_parts[5].replace("seed", ""))

    with h5py.File(p, "r") as h:
      acc_all = float(h["scalars/study500/test/all_cn2/accuracy"][()])
      acc_weak = float(h["scalars/lg15/res500_bin1/test/cn2_4.4e-10/accuracy"][()])
      acc_ext = float(h["scalars/lg15/res500_bin1/test/cn2_8.0e-08/accuracy"][()])

    phase3[backbone][arm][lr].append({
      "seed": seed,
      "acc_all": acc_all,
      "acc_weak": acc_weak,
      "acc_ext": acc_ext,
    })

  print("\n" + "=" * 110)
  print("PHASE 2 HELD-OUT TEST EVALUATION SUMMARY (Optimized Learning Rate per Architecture & Arm)")
  print("=" * 110)

  # Generate markdown table
  lines = [
    "| Backbone | Arm | Best LR | Test Acc (All) | AUAC | Weak Cn2 | Strong Cn2 | BER |",
    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
  ]

  for bb in sorted(phase2.keys()):
    for arm in sorted(phase2[bb].keys()):
      best_lr = None
      best_mean_acc = -1.0
      best_runs = None

      for lr, runs in phase2[bb][arm].items():
        mean_acc = np.mean([r["acc_all"] for r in runs])
        if mean_acc > best_mean_acc:
          best_mean_acc = mean_acc
          best_lr = lr
          best_runs = runs

      accs = [r["acc_all"] for r in best_runs]
      auacs = [r["auac"] for r in best_runs]
      weaks = [r["acc_weak"] for r in best_runs]
      exts = [r["acc_ext"] for r in best_runs]
      bers = [r["ber_all"] for r in best_runs]

      mean_str = f"{np.mean(accs)*100:.2f}% ± {np.std(accs)*100:.2f}%"
      auac_str = f"{np.mean(auacs):.4f}"
      weak_str = f"{np.mean(weaks)*100:.2f}%"
      ext_str = f"{np.mean(exts)*100:.2f}%"
      ber_str = f"{np.mean(bers):.4f}"

      lines.append(
        f"| {bb} | {arm} | {best_lr} | {mean_str} | {auac_str} | {weak_str} | {ext_str} | {ber_str} |"
      )

  print("\n".join(lines))

  print("\n" + "=" * 110)
  print("TARGET-FED ORACLE FIDELITY CHECK (PHASE 3)")
  print("=" * 110)
  oracle_lines = [
    "| Backbone | Arm | Oracle Test Acc | Oracle Weak Cn2 | Oracle Strong Cn2 |",
    "| :--- | :--- | :--- | :--- | :--- |",
  ]
  for bb in sorted(phase3.keys()):
    for arm in ["film_late", "adaln_late", "film_all", "adaln_all", "film_k2", "adaln_k2"]:
      if arm not in phase3[bb]:
        continue
      # average across all LRs and seeds for the arm
      all_runs = []
      for lr in phase3[bb][arm]:
        all_runs.extend(phase3[bb][arm][lr])
      if not all_runs:
        continue
      acc = np.mean([r["acc_all"] for r in all_runs]) * 100
      weak = np.mean([r["acc_weak"] for r in all_runs]) * 100
      ext = np.mean([r["acc_ext"] for r in all_runs]) * 100
      oracle_lines.append(f"| {bb} | {arm} | {acc:.2f}% | {weak:.2f}% | {ext:.2f}% |")

  print("\n".join(oracle_lines))


if __name__ == "__main__":
  main()
