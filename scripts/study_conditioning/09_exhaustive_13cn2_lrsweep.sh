#!/usr/bin/env bash
# ==============================================================================
# Exhaustive Conditioning Study on 13 Turbulence Levels across 16 GPUs (50px)
# with Learning Rate Sweep (3 LRs) and 5 Seeds per Experiment (885 Total Runs)
# ==============================================================================
#
# SCIENTIFIC OBJECTIVES:
#   1. Rigorous empirical test of channel-matched conditioning across all 13
#      physical turbulence levels on the physical grid (CN2_GRID in csc/cn2.py).
#   2. Learning Rate Robustness: Sweeps 3 learning rates ([3e-4, 1e-3, 3e-3]) to
#      test whether conditioning widens the optimization basin of attraction.
#   3. High Statistical Power: 5 independent seeds per cell (seeds 0, 1, 2, 3, 4)
#      allowing seed-matched paired t-tests and False Discovery Rate (FDR) control.
#
# EXPERIMENTAL ARMS & MATRIX:
#   - 8 backbones: cnn, modal_projection, shufflenet, mixer, resnet, convnext, vit, swin
#   - 59 variants per seed x 3 LRs x 5 seeds = 885 total training runs
#   - Pinned resolution: 50px (coarse50)
#   - Complete isolation: Workdir runs/exhaustive_13cn2_lrsweep/
#   - Schedule: Cosine with 500-step linear warmup (1e-2 floors) and grad_clip_norm=1.0
#   - Concurrency: JOBS_PER_GPU=2 (32 concurrent slots, ~18.4 GB / job)
#
# USAGE:
#   # Run full 885-run sweep across all 16 GPUs:
#   GPUS=0-15 scripts/study_conditioning/09_exhaustive_13cn2_lrsweep.sh
#
#   # Run specific learning rate or seeds:
#   LRS=1e-3 SEEDS=0,1 GPUS=0-7 scripts/study_conditioning/09_exhaustive_13cn2_lrsweep.sh
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

export SWEEP="configs/sweeps/exhaustive_13cn2_lrsweep.py"
export WORKDIR="${WORKDIR:-runs/exhaustive_13cn2_lrsweep}"
export LRS="${LRS:-3e-4,1e-3,3e-3}"
export SEEDS="${SEEDS:-0,1,2,3,4}"
export CSC_EXHAUSTIVE_LRS="${LRS}"
export CSC_EXHAUSTIVE_SEEDS="${SEEDS}"
export DATA_CONFIG="${DATA_CONFIG:-study500}"
export DATA_DIR="${DATA_DIR:-data/v2/study}"
export GPUS="${GPUS:-0-15}"
export PYTHON="${PYTHON:-/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python}"
export JOBS_PER_GPU="${JOBS_PER_GPU:-2}"
export JOBS_PER_GPU_EVAL="${JOBS_PER_GPU_EVAL:-4}"
export PACKS="${PACKS:-data/packs/pairs}"
export LAUNCH_DELAY="${LAUNCH_DELAY:-2.0}"

# Strictly pin resolution to 50px
export CSC_EXHAUSTIVE_RESOLUTION="50"
TARGET_RES="50"

# Host CPU and compiler thread controls (prevents LLVM JIT thundering herd across 32 jobs)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export XLA_FLAGS="${XLA_FLAGS:---xla_cpu_multi_thread_eigen=false}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-/tmp/jax_cache_${USER}}"
mkdir -p "${JAX_COMPILATION_CACHE_DIR}"

source scripts/study_conditioning/_common.sh
export SWEEP="configs/sweeps/exhaustive_13cn2_lrsweep.py"

# Pre-flight sanitation: clean leaked POSIX shared memory segments from Python multiprocessing
echo "=== Purging orphaned POSIX shared memory objects..."
find /dev/shm -user "$(whoami)" -name "psm_*" -delete 2>/dev/null || true

ensure_manifest

export CSC_EXHAUSTIVE_RESOLUTION="${TARGET_RES}"
export CSC_EXHAUSTIVE_DATA="${DATA_CONFIG}"
export CSC_EXHAUSTIVE_STEPS="${STEPS:-10000}"
export CSC_EXHAUSTIVE_PACKS="${PACKS}"

echo "================================================================================"
echo " Starting 13-Level Exhaustive Conditioning Study (LR Sweep & 5 Seeds)"
echo " Resolution   : ${TARGET_RES} px"
echo " LearningRates: ${LRS}"
echo " Seeds        : ${SEEDS}"
echo " Steps        : ${CSC_EXHAUSTIVE_STEPS}"
echo " GPUs         : ${GPUS}"
echo " Jobs / GPU   : ${JOBS_PER_GPU} (training), ${JOBS_PER_GPU_EVAL} (eval)"
echo " Launch Delay : ${LAUNCH_DELAY}s"
echo " Workdir      : ${WORKDIR}"
echo " Packs        : ${PACKS}/${TARGET_RES}"
echo "================================================================================"

# Preflight verification of existing 13-level memmap packs at 50px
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

# Set SQLite WAL mode and busy timeout on workdir initialization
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

echo "=== Training sweep completed. Launching parallel evaluation queue across GPUs ${GPUS}..."
"${PYTHON}" -m csc.launch.sweep_eval \
    --workdir "${WORKDIR}" \
    --manifest "${MANIFEST}" \
    --register "configs/data/${DATA_CONFIG}.py" \
    --gpus "${GPUS}" \
    --jobs-per-gpu "${JOBS_PER_GPU_EVAL}" \
    --python "${PYTHON}" \
    --checkpoint best

echo "================================================================================"
echo " 13-Level Exhaustive LR-Sweep Conditioning Study Completed Successfully!"
echo " Runs recorded in ${WORKDIR}"
echo "================================================================================"

