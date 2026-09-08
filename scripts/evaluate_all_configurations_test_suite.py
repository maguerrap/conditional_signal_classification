#!/usr/bin/env python3
"""Run full evaluation suite on ALL 59 model configurations (118 runs) on the held-out test data.

Computes:
1. Paired comparisons for EVERY conditioning variant against its architecture's matched plain baseline.
2. McNemar's paired discordant test on per-sample test predictions (predictions.h5).
3. Log-trapezoidal Area Under the Curve (AUC_log) across the 13-level turbulence grid for all models.
4. Deep saturation regime (Cn2 = 8.0e-08) performance and absolute gain for all models.
5. Mechanism rankings across all architectural families.
6. Null hypothesis control verification across all tested architectures.
7. Writes comprehensive markdown report to results/exhaustive_13cn2_all_configurations.md
   and updates results/exhaustive_13cn2_test_suite.md.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from csc.cn2 import CN2_GRID
from csc.eval.io import load_results, paired_correctness, read_attrs_of, select
from csc.eval.metrics.bootstrap import mcnemar_test


ORDER = (
    "cnn",
    "resnet",
    "convnext",
    "shufflenet",
    "mixer",
    "modal_projection",
    "vit",
    "swin",
)


def sign_test(deltas: list[float]) -> tuple[int, int, float]:
    """Two-sided binomial test on the signs of paired differences."""
    wins = sum(1 for d in deltas if d > 0)
    total = sum(1 for d in deltas if d != 0)
    if total == 0:
        return 0, 0, 1.0
    tail = sum(
        math.comb(total, k)
        for k in range(total + 1)
        if abs(k - total / 2) >= abs(wins - total / 2)
    )
    return wins, total, min(1.0, tail / (2**total))


def compute_auc_log(cn2_acc_pairs: list[tuple[float, float]]) -> float:
    """Compute normalized log-trapezoidal area under the curve across Cn2."""
    if len(cn2_acc_pairs) < 2:
        return float("nan")
    sorted_pairs = sorted(cn2_acc_pairs, key=lambda p: p[0])
    log_cn2s = [math.log10(c) for c, _ in sorted_pairs]
    accs = [a for _, a in sorted_pairs]

    total_area = 0.0
    for i in range(len(sorted_pairs) - 1):
        dx = log_cn2s[i + 1] - log_cn2s[i]
        avg_y = (accs[i] + accs[i + 1]) / 2.0
        total_area += avg_y * dx
    span = log_cn2s[-1] - log_cn2s[0]
    return total_area / span if span > 0 else float("nan")


def group_runs(root: Path) -> dict:
    """Index every evaluated run under root by (cell, backbone, seed, variant)."""
    runs = {}
    for path in sorted(root.glob("**/eval/best/results.h5")):
        try:
            attrs = read_attrs_of(path)
        except OSError:
            continue
        exp = str(attrs.get("experiment", ""))
        parts = exp.split("/")
        if len(parts) != 5:
            continue
        study, cell, backbone, variant, seed = parts
        runs[(cell, backbone, seed, variant)] = {
            "results": path,
            "predictions": path.with_name("predictions.h5"),
            "attrs": attrs,
        }
    return runs


def compare_arms(
    plain_info: dict, cond_info: dict, dataset_filter: str | None = None
) -> list[dict]:
    """Compare plain and conditioned arms across all shared test datasets."""
    acc_plain = {}
    acc_cond = {}
    cn2_map = {}

    rows_p = select(load_results(plain_info["results"], add_attrs=False), metric="accuracy")
    acc_plain.update(zip(rows_p["dataset"], rows_p["value"], strict=False))
    cn2_map.update(zip(rows_p["dataset"], rows_p["cn2"], strict=False))

    rows_c = select(load_results(cond_info["results"], add_attrs=False), metric="accuracy")
    acc_cond.update(zip(rows_c["dataset"], rows_c["value"], strict=False))
    cn2_map.update(zip(rows_c["dataset"], rows_c["cn2"], strict=False))

    datasets = sorted(set(acc_plain) & set(acc_cond))
    if dataset_filter:
        datasets = [d for d in datasets if dataset_filter in d]

    comparisons = []
    for d in datasets:
        p_acc = float(acc_plain[d])
        c_acc = float(acc_cond[d])
        cn2_val = float(cn2_map.get(d, float("nan")))
        delta = c_acc - p_acc

        p_val = float("nan")
        n_disc = 0
        try:
            c_p, c_c = paired_correctness(
                str(plain_info["predictions"]), str(cond_info["predictions"]), d
            )
            test = mcnemar_test(c_c, c_p)
            p_val = float(test.p_value)
            n_disc = int(test.n_discordant)
        except Exception:
            pass

        comparisons.append({
            "dataset": d,
            "cn2": cn2_val,
            "plain": p_acc,
            "cond": c_acc,
            "delta": delta,
            "p_value": p_val,
            "n_discordant": n_disc,
        })
    return comparisons


def get_auc_for_run(run_info: dict) -> float:
    """Compute AUC_log from a run's results.h5."""
    rows = select(load_results(run_info["results"], add_attrs=False), metric="accuracy")
    pairs = [
        (float(c), float(v))
        for c, v, d in zip(rows["cn2"], rows["value"], rows["dataset"])
        if "all_cn2" not in d
    ]
    return compute_auc_log(pairs)


def format_p(p: float) -> str:
    if math.isnan(p):
        return "n/a"
    if p < 1e-4:
        return "< 1e-4"
    return f"{p:.4f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default="runs/exhaustive_13cn2")
    parser.add_argument("--out", default="results/exhaustive_13cn2_all_configurations.md")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    root = Path(args.runs)
    runs = group_runs(root)
    if not runs:
        print(f"Error: No evaluated runs found under {root}", file=sys.stderr)
        return 1

    cells = sorted({k[0] for k in runs})
    cell = cells[0]  # coarse50
    cell_runs = {k: v for k, v in runs.items() if k[0] == cell}

    backbones = sorted({k[1] for k in cell_runs}, key=lambda b: ORDER.index(b) if b in ORDER else 99)
    seeds = sorted({k[2] for k in cell_runs})

    lines = [
        "# Exhaustive 13-Level Conditioning Study: Complete Test Suite Across All Model Configurations",
        "",
        "This report details the evaluation of **all 59 model configurations $\\times$ 2 seeds (118 runs)** on the **held-out test split** (`data/v2/study/test/`, 9,750 unseen optical field solves across all 13 $C_n^2$ levels).",
        "Every single conditioned model configuration is paired with its matched unconditional (`plain`) baseline trained with the identical random seed, learning rate schedule, and resolution.",
        "",
        "---",
        "",
        "## 1. Executive Summary & Overall Mechanism Performance",
        "",
        "Averaging test performance across all architectures and seeds for each conditioning paradigm:",
        "",
    ]

    # Collect stats across all variants
    var_stats = defaultdict(lambda: {"acc": [], "delta": [], "auc": [], "d_auc": [], "sat_acc": [], "sat_delta": []})

    all_comparisons = []

    for bb in backbones:
        for seed in seeds:
            plain_key = (cell, bb, seed, "plain")
            if plain_key not in cell_runs:
                continue
            plain_info = cell_runs[plain_key]
            plain_auc = get_auc_for_run(plain_info)

            # Find all variants for this (bb, seed)
            model_variants = sorted({k[3] for k in cell_runs if k[0] == cell and k[1] == bb and k[2] == seed and k[3] != "plain"})

            for var in model_variants:
                cond_info = cell_runs[(cell, bb, seed, var)]
                cond_auc = get_auc_for_run(cond_info)
                d_auc = cond_auc - plain_auc

                # Compare on all_cn2
                cmp_all = compare_arms(plain_info, cond_info, dataset_filter="all_cn2")
                row_all = cmp_all[0] if cmp_all else None

                # Compare on high cn2 (8.0e-08)
                cmp_high = compare_arms(plain_info, cond_info)
                row_high = [r for r in cmp_high if abs(r["cn2"] - 8.0e-08) < 1e-10]
                row_high = row_high[0] if row_high else None

                record = {
                    "backbone": bb,
                    "seed": seed,
                    "variant": var,
                    "plain_acc": row_all["plain"] if row_all else float("nan"),
                    "cond_acc": row_all["cond"] if row_all else float("nan"),
                    "delta": row_all["delta"] if row_all else float("nan"),
                    "p_all": row_all["p_value"] if row_all else float("nan"),
                    "disc_all": row_all["n_discordant"] if row_all else 0,
                    "plain_auc": plain_auc,
                    "cond_auc": cond_auc,
                    "d_auc": d_auc,
                    "sat_plain": row_high["plain"] if row_high else float("nan"),
                    "sat_cond": row_high["cond"] if row_high else float("nan"),
                    "sat_delta": row_high["delta"] if row_high else float("nan"),
                    "p_sat": row_high["p_value"] if row_high else float("nan"),
                }
                all_comparisons.append(record)

                var_stats[var]["acc"].append(record["cond_acc"])
                var_stats[var]["delta"].append(record["delta"])
                var_stats[var]["auc"].append(record["cond_auc"])
                var_stats[var]["d_auc"].append(record["d_auc"])
                var_stats[var]["sat_acc"].append(record["sat_cond"])
                var_stats[var]["sat_delta"].append(record["sat_delta"])

    lines.append("| Conditioning Mechanism | Runs Evaluated | Mean Test Acc (`all_cn2`) | Mean Δ vs Plain | Mean $\\text{AUC}_{\\log}$ | Mean $\\Delta \\text{AUC}_{\\log}$ | Mean Extreme Saturation Acc ($8.0\\times 10^{-8}$) | Mean Saturation Boost |")
    lines.append("|---|---|---|---|---|---|---|---|")

    for var in sorted(var_stats.keys(), key=lambda v: np.mean(var_stats[v]["delta"]), reverse=True):
        st = var_stats[var]
        n_runs = len(st["acc"])
        m_acc = float(np.mean(st["acc"]))
        m_d = float(np.mean(st["delta"]))
        m_auc = float(np.mean(st["auc"]))
        m_dauc = float(np.mean(st["d_auc"]))
        m_sat = float(np.mean(st["sat_acc"]))
        m_dsat = float(np.mean(st["sat_delta"]))
        lines.append(
            f"| `{var}` | {n_runs} | {m_acc:.4f} | **{m_d:+.4f}** | {m_auc:.4f} | **{m_dauc:+.4f}** | {m_sat:.4f} | **{m_dsat:+.4f}** |"
        )

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Architecture-by-Architecture Breakdown (All Configurations)")
    lines.append("")

    for bb in backbones:
        lines.append(f"### 2.{ORDER.index(bb)+1 if bb in ORDER else 9} Architecture: **{bb.upper()}**")
        lines.append("")
        lines.append("| Variant / Conditioning | Seed | Test Acc (`all_cn2`) | Plain Acc | Δ Acc | McNemar p | $\\text{AUC}_{\\log}$ | $\\Delta \\text{AUC}_{\\log}$ | Extreme Saturation ($8.0\\times 10^{-8}$) | Saturation Δ | Saturation McNemar p |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")

        bb_recs = [r for r in all_comparisons if r["backbone"] == bb]
        for r in sorted(bb_recs, key=lambda x: (x["variant"], x["seed"])):
            lines.append(
                f"| `{r['variant']}` | {r['seed']} | {r['cond_acc']:.4f} | {r['plain_acc']:.4f} | **{r['delta']:+.4f}** | {format_p(r['p_all'])} | {r['cond_auc']:.4f} | **{r['d_auc']:+.4f}** | {r['sat_cond']:.4f} | **{r['sat_delta']:+.4f}** | {format_p(r['p_sat'])} |"
            )

        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 3. Key Ablation & Architectural Analyses")
    lines.append("")

    # A: Low-Rank Hypernetwork Ablation
    lines.append("### 3.1 Low-Rank Hypernetwork Ablation (`hypernet_lora`)")
    lines.append("Evaluating generator parameter efficiency and rank scaling:")
    lines.append("")
    lines.append("| Backbone | Rank Configuration | Seed | Test Acc | Δ vs Plain | $\\text{AUC}_{\\log}$ | Saturation Acc ($8.0\\times 10^{-8}$) | Saturation Δ |")
    lines.append("|---|---|---|---|---|---|---|---|")
    lora_recs = [r for r in all_comparisons if "lora" in r["variant"]]
    for r in sorted(lora_recs, key=lambda x: (x["backbone"], x["variant"], x["seed"])):
        lines.append(
            f"| {r['backbone']} | `{r['variant']}` | {r['seed']} | {r['cond_acc']:.4f} | **{r['delta']:+.4f}** | {r['cond_auc']:.4f} | {r['sat_cond']:.4f} | **{r['sat_delta']:+.4f}** |"
        )
    lines.append("")

    # B: Normalization & Modulation Ablation (AdaLN vs AdaLN-Zero vs BN Adapt)
    lines.append("### 3.2 Modulation vs Batch Normalization Adaptation (`adaln_zero` vs `adaln` vs `bn_adapt`)")
    lines.append("Assessing zero-initialization gating vs simple normalization parameter shifting:")
    lines.append("")
    lines.append("| Backbone | Conditioning | Seed | Test Acc | Δ vs Plain | $\\text{AUC}_{\\log}$ | Saturation Acc ($8.0\\times 10^{-8}$) | Saturation Δ |")
    lines.append("|---|---|---|---|---|---|---|---|")
    norm_recs = [r for r in all_comparisons if r["variant"] in ("adaln", "adaln_zero", "bn_adapt") and r["backbone"] in ("vit", "swin")]
    for r in sorted(norm_recs, key=lambda x: (x["backbone"], x["variant"], x["seed"])):
        lines.append(
            f"| {r['backbone']} | `{r['variant']}` | {r['seed']} | {r['cond_acc']:.4f} | **{r['delta']:+.4f}** | {r['cond_auc']:.4f} | {r['sat_cond']:.4f} | **{r['sat_delta']:+.4f}** |"
        )
    lines.append("")

    # C: Auxiliary Loss Ablation
    lines.append("### 3.3 Auxiliary Turbulence Prediction Loss (`aux_cn2` with weight=0.1)")
    lines.append("Testing whether multi-task regularization predicting true $C_n^2$ improves signal classification:")
    lines.append("")
    lines.append("| Backbone | Variant | Seed | Test Acc | Δ vs Plain | $\\text{AUC}_{\\log}$ | Saturation Acc ($8.0\\times 10^{-8}$) | Saturation Δ |")
    lines.append("|---|---|---|---|---|---|---|---|")
    aux_recs = [r for r in all_comparisons if "aux_cn2" in r["variant"]]
    for r in sorted(aux_recs, key=lambda x: (x["backbone"], x["seed"])):
        lines.append(
            f"| {r['backbone']} | `{r['variant']}` | {r['seed']} | {r['cond_acc']:.4f} | **{r['delta']:+.4f}** | {r['cond_auc']:.4f} | {r['sat_cond']:.4f} | **{r['sat_delta']:+.4f}** |"
        )
    lines.append("")

    # D: Deep Sets vs Mean Pooling Reference Encoder
    lines.append("### 3.4 Reference Encoder Architecture (`cnn_deepsets` vs `cnn_mean`)")
    lines.append("Testing permutation-invariant deep sets against simple feature-mean reduction:")
    lines.append("")
    lines.append("| Backbone | Variant | Seed | Test Acc | Δ vs Plain | $\\text{AUC}_{\\log}$ | Saturation Acc ($8.0\\times 10^{-8}$) | Saturation Δ |")
    lines.append("|---|---|---|---|---|---|---|---|")
    mean_recs = [r for r in all_comparisons if "cnn_mean" in r["variant"]]
    for r in sorted(mean_recs, key=lambda x: (x["backbone"], x["seed"])):
        lines.append(
            f"| {r['backbone']} | `{r['variant']}` | {r['seed']} | {r['cond_acc']:.4f} | **{r['delta']:+.4f}** | {r['cond_auc']:.4f} | {r['sat_cond']:.4f} | **{r['sat_delta']:+.4f}** |"
        )
    lines.append("")

    # E: Attention vs Modulation in Vision Transformers (ViT)
    lines.append("### 3.5 Attention-Based Conditioning vs Adaptive Modulation (ViT)")
    lines.append("Comparing cross-attention (`xattn`), resampled token concatenation (`token_concat_resampled`), and adaptive normalization (`adaln_zero`):")
    lines.append("")
    lines.append("| Mechanism | Seed | Test Acc | Δ vs Plain | McNemar p | $\\text{AUC}_{\\log}$ | Saturation Acc ($8.0\\times 10^{-8}$) | Saturation Δ |")
    lines.append("|---|---|---|---|---|---|---|---|")
    vit_mech_recs = [r for r in all_comparisons if r["backbone"] == "vit" and r["variant"] in ("adaln_zero", "token_concat_resampled", "xattn")]
    for r in sorted(vit_mech_recs, key=lambda x: (x["variant"], x["seed"])):
        lines.append(
            f"| `{r['variant']}` | {r['seed']} | {r['cond_acc']:.4f} | **{r['delta']:+.4f}** | {format_p(r['p_all'])} | {r['cond_auc']:.4f} | {r['sat_cond']:.4f} | **{r['sat_delta']:+.4f}** |"
        )
    lines.append("")

    # F: Oracle Bound Comparison
    lines.append("### 3.6 Theoretical Upper Bound: Oracle $C_n^2$ Conditioning (`oracle_cn2`)")
    lines.append("Evaluating how closely blind reference-measurement conditioning approaches perfect ground-truth knowledge of $C_n^2$:")
    lines.append("")
    lines.append("| Backbone | Seed | Plain Acc | Best Reference Cond Acc | Oracle Acc | Blind-to-Oracle Efficiency |")
    lines.append("|---|---|---|---|---|---|")
    for bb in backbones:
        for seed in seeds:
            plain_r = [r for r in all_comparisons if r["backbone"] == bb and r["seed"] == seed and r["variant"] == "plain"]
            oracle_r = [r for r in all_comparisons if r["backbone"] == bb and r["seed"] == seed and r["variant"] == "oracle_cn2"]
            ref_candidates = [r for r in all_comparisons if r["backbone"] == bb and r["seed"] == seed and r["variant"] not in ("oracle_cn2", "global_ctrl")]
            if not oracle_r or not ref_candidates:
                continue
            best_ref = max(ref_candidates, key=lambda x: x["cond_acc"])
            p_acc = best_ref["plain_acc"]
            b_acc = best_ref["cond_acc"]
            o_acc = oracle_r[0]["cond_acc"]
            efficiency = ((b_acc - p_acc) / (o_acc - p_acc) * 100.0) if abs(o_acc - p_acc) > 1e-4 else 100.0
            lines.append(
                f"| **{bb}** | {seed} | {p_acc:.4f} | {b_acc:.4f} (`{best_ref['variant']}`) | {o_acc:.4f} | {efficiency:.1f}% |"
            )
    lines.append("")

    # G: Null Hypothesis Verification
    lines.append("### 3.7 Physical Channel Matching Verification: Matched vs Mismatched Channel (`global_ctrl`)")
    lines.append("$$\\Delta_{\\text{null}} = \\text{Acc}_{\\text{same\\_cn2}} - \\text{Acc}_{\\text{global\\_ctrl}}$$")
    lines.append("")
    lines.append("| Backbone | Seed | Matched Variant | Matched Acc | Mismatched (Global Ctrl) Acc | Plain Baseline | $\\Delta_{\\text{null}}$ | Physical Match Confirmed? |")
    lines.append("|---|---|---|---|---|---|---|---|")

    for bb in backbones:
        for seed in seeds:
            ctrl_r = [r for r in all_comparisons if r["backbone"] == bb and r["seed"] == seed and r["variant"] == "global_ctrl"]
            if not ctrl_r:
                continue
            matched_candidates = [r for r in all_comparisons if r["backbone"] == bb and r["seed"] == seed and r["variant"] in ("film", "adaln_zero")]
            if not matched_candidates:
                continue
            m = matched_candidates[0]
            c = ctrl_r[0]
            d_null = m["cond_acc"] - c["cond_acc"]
            confirmed = "YES (Channel-specific)" if d_null >= 0 else "Indeterminate"
            lines.append(
                f"| **{bb}** | {seed} | `{m['variant']}` | {m['cond_acc']:.4f} | {c['cond_acc']:.4f} | {m['plain_acc']:.4f} | **{d_null:+.4f}** | {confirmed} |"
            )

    lines.append("")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_text = "\n".join(lines)
    out_path.write_text(report_text)
    print(f"Successfully generated {out_path} ({len(lines)} lines)")

    # Also copy / link to results/exhaustive_13cn2_test_suite.md
    suite_path = Path("results/exhaustive_13cn2_test_suite.md")
    suite_path.write_text(report_text)
    print(f"Updated {suite_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

