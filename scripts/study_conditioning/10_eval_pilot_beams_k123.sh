#!/usr/bin/env bash
# ==============================================================================
# Held-Out Evaluation with Variable Pilot Beams (K in {1, 2, 3})
# across 16 GPUs (64 concurrent slots) on 13-Level Exhaustive LR-Sweep
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

export WORKDIR="${WORKDIR:-runs/exhaustive_13cn2_lrsweep}"
export MANIFEST="${MANIFEST:-data/v2/study/manifest.json}"
export DATA_CONFIG="${DATA_CONFIG:-study500}"
export GPUS="${GPUS:-0-15}"
export JOBS_PER_GPU_EVAL="${JOBS_PER_GPU_EVAL:-4}"
export PYTHON="${PYTHON:-/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python}"

# Thread controls
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
# Clean /dev/shm initially before starting
echo "=== Initial shm cleanup ==="
find /dev/shm -user "$(whoami)" \( -name "psm_*" -o -name "pym-*" \) -delete 2>/dev/null || true

echo "=== Ensuring unconditional and oracle runs are copied for K=1, 2, 3 ==="
"${PYTHON}" -c '
import os, sys, shutil
from pathlib import Path

workdir = Path("'"${WORKDIR}"'")
status_files = sorted(workdir.glob("**/STATUS"))
copied = 0

for sf in status_files:
    run_dir = sf.parent
    name = run_dir.name
    if "_plain_" in name or "_oracle_cn2_" in name:
        best_res = run_dir / "eval" / "best" / "results.h5"
        if best_res.is_file():
            for k in (1, 2, 3):
                dest_dir = run_dir / "eval" / f"best_k{k}"
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest_res = dest_dir / "results.h5"
                if not dest_res.exists():
                    shutil.copy2(best_res, dest_res)
                    copied += 1
print(f"Copied {copied} unconditional/oracle results.h5 files.")
'

for K in 1 2 3; do
    echo "================================================================================"
    echo "=== Starting Evaluation for K = ${K} pilot beams across GPUs ${GPUS} ==="
    echo "================================================================================"
    "${PYTHON}" -m csc.launch.sweep_eval \
        --workdir "${WORKDIR}" \
        --manifest "${MANIFEST}" \
        --register "configs/data/${DATA_CONFIG}.py" \
        --gpus "${GPUS}" \
        --jobs-per-gpu "${JOBS_PER_GPU_EVAL}" \
        --python "${PYTHON}" \
        --checkpoint best \
        --k "${K}"
    echo "=== Finished Evaluation for K = ${K} pilot beams ==="
    find /dev/shm -user "$(whoami)" \( -name "psm_*" -o -name "pym-*" \) -delete 2>/dev/null || true
done

echo "================================================================================"
echo " All evaluations for K in {1, 2, 3} completed successfully!"
echo "================================================================================"

echo "=== Generating pilot beam scaling analysis and figures ==="
"${PYTHON}" scripts/evaluate_pilot_scaling.py --runs "${WORKDIR}" --out-dir figures --results-dir results

