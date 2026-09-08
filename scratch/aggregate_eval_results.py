"""Aggregate test evaluation metrics across all exhaustive conditioning sweep models."""

import json
from pathlib import Path
from collections import defaultdict
import h5py
import numpy as np

def main():
    root = Path("runs/exhaustive/exhaustive/coarse50")
    runs = sorted(root.glob("*/*/*/*"))
    
    results = defaultdict(dict)
    
    for r in runs:
        res_file = r / "eval" / "best" / "results.h5"
        if not res_file.exists():
            continue
        
        parts = r.relative_to(root).parts
        arch, cond, seed, run_name = parts[0], parts[1], parts[2], parts[3]
        
        try:
            with h5py.File(res_file, "r") as f:
                # Top-level mixture test accuracy
                acc_all = float(f["scalars/study500/test/all_cn2/accuracy"][()]) * 100.0
                
                # Aggregate metrics
                auac = float(f["aggregate/auac"][()]) * 100.0 if "aggregate/auac" in f else float("nan")
                worst_acc = float(f["aggregate/worst_accuracy"][()]) * 100.0 if "aggregate/worst_accuracy" in f else float("nan")
                deg_rate = float(f["aggregate/degradation_per_decade"][()]) if "aggregate/degradation_per_decade" in f else float("nan")
                
                # Highest turbulence shard (8.0e-08)
                shard_worst = "scalars/lg15/res500_bin1/test/cn2_8.0e-08/accuracy"
                acc_8e8 = float(f[shard_worst][()]) * 100.0 if shard_worst in f else float("nan")
                
                # Lowest turbulence shard (4.4e-10)
                shard_best = "scalars/lg15/res500_bin1/test/cn2_4.4e-10/accuracy"
                acc_4e10 = float(f[shard_best][()]) * 100.0 if shard_best in f else float("nan")

                results[arch][(cond, seed)] = {
                    "accuracy": acc_all,
                    "auac": auac,
                    "worst_acc": worst_acc,
                    "acc_8e8": acc_8e8,
                    "acc_4e10": acc_4e10,
                    "deg_rate": deg_rate,
                }
        except Exception as e:
            print(f"Error reading {res_file}: {e}")

    # Output formatted report
    architectures = ["modal_projection", "vit", "swin", "cnn", "resnet", "convnext", "shufflenet", "mixer"]
    
    print("\n" + "="*95)
    print(f"{'ARCHITECTURE & CONDITIONING VARIANT':<35} | {'TEST ACC (S0/S1/MEAN)':<25} | {'AUAC (MEAN)':<12} | {'CN2 8E-8 (MEAN)':<14}")
    print("="*95)

    summary_records = []

    for arch in architectures:
        if arch not in results:
            continue
        print(f"\n--- {arch.upper()} ---")
        conds = sorted(set(c for (c, s) in results[arch].keys()))
        if "plain" in conds:
            conds.remove("plain")
            conds = ["plain"] + conds
        
        plain_s0 = results[arch].get(("plain", "seed0"), {}).get("accuracy", float("nan"))
        plain_s1 = results[arch].get(("plain", "seed1"), {}).get("accuracy", float("nan"))
        plain_mean = (plain_s0 + plain_s1) / 2.0
        
        plain_auac_s0 = results[arch].get(("plain", "seed0"), {}).get("auac", float("nan"))
        plain_auac_s1 = results[arch].get(("plain", "seed1"), {}).get("auac", float("nan"))
        plain_auac_mean = (plain_auac_s0 + plain_auac_s1) / 2.0

        for c in conds:
            d0 = results[arch].get((c, "seed0"), {})
            d1 = results[arch].get((c, "seed1"), {})
            
            acc0 = d0.get("accuracy", float("nan"))
            acc1 = d1.get("accuracy", float("nan"))
            mean_acc = np.nanmean([acc0, acc1]) if not (np.isnan(acc0) and np.isnan(acc1)) else float("nan")
            
            auac0 = d0.get("auac", float("nan"))
            auac1 = d1.get("auac", float("nan"))
            mean_auac = np.nanmean([auac0, auac1]) if not (np.isnan(auac0) and np.isnan(auac1)) else float("nan")
            
            w0 = d0.get("acc_8e8", float("nan"))
            w1 = d1.get("acc_8e8", float("nan"))
            mean_w = np.nanmean([w0, w1]) if not (np.isnan(w0) and np.isnan(w1)) else float("nan")
            
            delta_acc = mean_acc - plain_mean
            delta_auac = mean_auac - plain_auac_mean
            
            summary_records.append({
                "arch": arch,
                "cond": c,
                "acc_seed0": acc0,
                "acc_seed1": acc1,
                "acc_mean": mean_acc,
                "delta_acc": delta_acc,
                "auac_mean": mean_auac,
                "delta_auac": delta_auac,
                "worst_cn2_mean": mean_w,
            })
            
            delta_str = f"({delta_acc:+5.2f}%)" if c != "plain" else "  (base) "
            acc_str = f"{acc0:5.2f} / {acc1:5.2f} -> {mean_acc:5.2f}% {delta_str}"
            print(f"  {c:<32} | {acc_str:<25} | {mean_auac:6.2f}% ({delta_auac:+5.2f}%) | {mean_w:6.2f}%")

    with open("scratch/eval_summary.json", "w") as f:
        json.dump(summary_records, f, indent=2)
    print("\nSaved evaluation summary to scratch/eval_summary.json")

if __name__ == "__main__":
    main()

