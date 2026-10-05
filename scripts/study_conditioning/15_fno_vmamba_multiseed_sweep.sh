#!/usr/bin/env bash
# ==============================================================================
# Multi-Seed Multi-LR FNO vs VMamba Comparison Sweep Across 16 GPUs (50px)
# ==============================================================================
#
# SCIENTIFIC OBJECTIVES:
#   1. Statistically rigorous comparison across 5 independent seeds (0, 1, 2, 3, 4)
#      and 3 learning rates (3e-4, 1e-3, 3e-3) under Cosine warmup schedule:
#      - Fourier Neural Operator (FNO-2D): Unconditional Plain vs FiLM (K=4)
#      - Vision Mamba (VMamba / S6): Unconditional Plain vs AdaLN-Zero (K=4)
#   2. Evaluate all models across 13 physical turbulence levels on test shards.
#   3. Calculate empirical mean, std error, and statistical significance.
#
# USAGE:
#   GPUS=0-15 scripts/study_conditioning/15_fno_vmamba_multiseed_sweep.sh
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

export SWEEP="configs/sweeps/fno_vmamba_comparison_sweep.py"
export WORKDIR="${WORKDIR:-runs/fno_vmamba_multiseed}"
export LRS="${LRS:-3e-4,1e-3,3e-3}"
export SEEDS="${SEEDS:-0,1,2,3,4}"
export STEPS="${STEPS:-15200}"
export CSC_LRS="${LRS}"
export CSC_SEEDS="${SEEDS}"
export CSC_STEPS="${STEPS}"
export DATA_CONFIG="${DATA_CONFIG:-study500}"
export DATA_DIR="${DATA_DIR:-data/v2/study}"
export GPUS="${GPUS:-0-15}"
export PYTHON="${PYTHON:-/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python}"
export JOBS_PER_GPU="${JOBS_PER_GPU:-2}"
export JOBS_PER_GPU_EVAL="${JOBS_PER_GPU_EVAL:-4}"
export PACKS="${PACKS:-data/packs/pairs}"
export LAUNCH_DELAY="${LAUNCH_DELAY:-2.0}"

# 50px resolution
export CSC_RESOLUTION="50"
TARGET_RES="50"

# Host CPU and compiler thread controls
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export XLA_FLAGS="${XLA_FLAGS:---xla_cpu_multi_thread_eigen=false}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-/tmp/jax_cache_${USER}}"
mkdir -p "${JAX_COMPILATION_CACHE_DIR}"

source scripts/study_conditioning/_common.sh

# Pre-flight sanitation: clean leaked POSIX shared memory segments
echo "=== Purging orphaned POSIX shared memory objects..."
find /dev/shm -user "$(whoami)" -name "psm_*" -delete 2>/dev/null || true

export MANIFEST="configs/data/study500_manifest.json"
if [[ -f "${MANIFEST}" ]]; then
    echo "Using existing verified manifest: ${MANIFEST}"
else
    ensure_manifest
fi

export CSC_DATA="${DATA_CONFIG}"
export CSC_PACKS="${PACKS}"

echo "================================================================================"
echo " Starting FNO vs VMamba Multi-Seed Multi-LR Benchmark Across 16 GPUs"
echo " Resolution   : ${TARGET_RES} px"
echo " LearningRates: ${LRS}"
echo " Seeds        : ${SEEDS}"
echo " Steps        : ${CSC_STEPS}"
echo " GPUs         : ${GPUS}"
echo " Jobs / GPU   : ${JOBS_PER_GPU} (training), ${JOBS_PER_GPU_EVAL} (eval)"
echo " Launch Delay : ${LAUNCH_DELAY}s"
echo " Workdir      : ${WORKDIR}"
echo " Packs        : ${PACKS}/${TARGET_RES}"
echo "================================================================================"

# Verify memmap packs
echo "=== Verifying 13-level memmap packs in ${PACKS}/${TARGET_RES}..."
for split in train val; do
    out_dir="${PACKS}/${TARGET_RES}/${split}"
    if [[ ! -f "${out_dir}/header.json" ]]; then
        echo "Pack ${out_dir} not found! Packing ${split} split at ${TARGET_RES}px..."
        "${PYTHON}" scripts/pack_memmap.py \
            --manifest "${MANIFEST}" \
            --dataset "study500/${split}/all_cn2" \
            --register "configs/data/${DATA_CONFIG}.py" \
            --resolution "${TARGET_RES}" \
            --workers 13 \
            --out "${out_dir}"
    else
        "${PYTHON}" -c "
import json, sys
h = json.load(open('${out_dir}/header.json'))
shards = len(h.get('shards', []))
if shards < 13:
    sys.exit(f'ERROR: ${out_dir} only has {shards} shards, expected 13!')
print(f'Pack ${out_dir} verified: {shards} shards, shape {h.get(\"shape\")}')
"
    fi
done

# Initialize SQLite database with WAL mode
mkdir -p "${WORKDIR}"
if [[ ! -f "${WORKDIR}/sweep.db" ]]; then
    "${PYTHON}" -c "
import sqlite3
con = sqlite3.connect('${WORKDIR}/sweep.db')
con.execute('PRAGMA journal_mode=WAL;')
con.execute('PRAGMA busy_timeout=60000;')
con.execute('PRAGMA synchronous=NORMAL;')
con.commit()
con.close()
"
fi

echo "=== Launching training sweep across GPUs ${GPUS} (workdir: ${WORKDIR})..."
while true; do
    "${PYTHON}" -m csc.launch.sweep \
        --sweep "${SWEEP}" \
        --manifest "${MANIFEST}" \
        --workdir "${WORKDIR}" \
        --gpus "${GPUS}" \
        --jobs-per-gpu "${JOBS_PER_GPU}" \
        --launch-delay "${LAUNCH_DELAY}" \
        --python "${PYTHON}" \
        --resume \
        --retry-failed

    remaining=$("${PYTHON}" -c "
import sqlite3
con = sqlite3.connect('${WORKDIR}/sweep.db')
cur = con.cursor()
cur.execute('SELECT COUNT(*) FROM jobs WHERE status = \"pending\"')
n = cur.fetchone()[0]
con.close()
print(n)
")
    if [[ "${remaining}" -eq 0 ]]; then
        echo "All training jobs complete!"
        break
    fi
    echo "[$(date '+%H:%M:%S')] Remaining pending jobs in database: ${remaining}. Resuming sweep..."
    sleep 3
done

echo "=== Training sweep completed. Launching parallel evaluation queue across GPUs ${GPUS}..."
"${PYTHON}" -m csc.launch.sweep_eval \
    --workdir "${WORKDIR}" \
    --manifest "${MANIFEST}" \
    --register "configs/data/${DATA_CONFIG}.py" \
    --gpus "${GPUS}" \
    --jobs-per-gpu "${JOBS_PER_GPU_EVAL}" \
    --python "${PYTHON}" \
    --checkpoint best

echo "=== Evaluation completed. Generating statistical analysis and comparison plots..."
"${PYTHON}" scripts/analyze_fno_vmamba_multiseed.py \
    --workdir "${WORKDIR}" \
    --artifact-dir "/home/lzepedanunez_google_com/.gemini/antigravity/brain/dee0f751-3379-4d64-be3b-6172b8763589"

echo "================================================================================"
echo " FNO vs VMamba Multi-Seed Multi-LR Benchmark Finished Successfully!"
echo " Results Directory: ${WORKDIR}"
echo "================================================================================"
