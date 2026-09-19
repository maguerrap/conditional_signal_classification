#!/usr/bin/env bash
# ==============================================================================
# Exhaustive LCT & 2D-RoPE Cross-Attention Conditioning Study across 16 GPUs (50px)
# with Learning Rate Sweep (3 LRs) and 2 Seeds (228 Total Runs)
# ==============================================================================
#
# SCIENTIFIC OBJECTIVES:
#   1. Evaluate Lightweight Conditioning Transformer (LCT, ~34k params) vs CNN Set Encoder
#      under discrete character index conditioning (c_k in {0..14}) across all 8 backbones.
#   2. Evaluate 2D Axial Rotary Position Embedding (2D-RoPE) Cross-Attention on ViT vs
#      the standard 1D cross-attention baseline.
#   3. Evaluate AdaLN-Zero and FiLM modulation driven by LCT.
#   4. Pilot budget scaling (K=1 vs K=2) under the new architectures.
#
# USAGE:
#   # Run full 228-run sweep across all 16 GPUs:
#   GPUS=0-15 scripts/study_conditioning/11_exhaustive_lct_rope.sh
#
#   # Run specific learning rate or seeds:
#   LRS=1e-3 SEEDS=0 GPUS=0-7 scripts/study_conditioning/11_exhaustive_lct_rope.sh
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

export SWEEP="configs/sweeps/exhaustive_13cn2_lct_rope_sweep.py"
export WORKDIR="${WORKDIR:-runs/exhaustive_13cn2_lct_rope}"
export LRS="${LRS:-3e-4,1e-3,3e-3}"
export SEEDS="${SEEDS:-0,1}"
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

# Host CPU and compiler thread controls
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export XLA_FLAGS="${XLA_FLAGS:---xla_cpu_multi_thread_eigen=false}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-/tmp/jax_cache_${USER}}"
mkdir -p "${JAX_COMPILATION_CACHE_DIR}"

source scripts/study_conditioning/_common.sh
export SWEEP="configs/sweeps/exhaustive_13cn2_lct_rope_sweep.py"

# Pre-flight sanitation: clean leaked POSIX shared memory segments
echo "=== Purging orphaned POSIX shared memory objects..."
find /dev/shm -user "$(whoami)" -name "psm_*" -delete 2>/dev/null || true

ensure_manifest

export CSC_EXHAUSTIVE_RESOLUTION="${TARGET_RES}"
export CSC_EXHAUSTIVE_DATA="${DATA_CONFIG}"
export CSC_EXHAUSTIVE_STEPS="${STEPS:-10000}"
export CSC_EXHAUSTIVE_PACKS="${PACKS}"

echo "================================================================================"
echo " Starting 13-Level Exhaustive LCT & 2D-RoPE Conditioning Study"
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
echo " 13-Level Exhaustive LCT & 2D-RoPE Conditioning Study Completed Successfully!"
echo " Runs recorded in ${WORKDIR}"
echo "================================================================================"
