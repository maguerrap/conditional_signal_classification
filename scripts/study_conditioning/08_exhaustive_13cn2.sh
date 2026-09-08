#!/usr/bin/env bash
# ==============================================================================
# Exhaustive Conditioning Study on 13 Turbulence Levels across 16 GPUs (50px)
# ==============================================================================
#
# SCIENTIFIC OBJECTIVE:
#   Rigorous empirical test of the core conditioning hypothesis across all
#   13 physical turbulence levels on the physical grid (CN2_GRID in csc/cn2.py).
#
# EXPERIMENTAL ARMS & VARIANTS (59 configurations per seed, 118 total runs):
#   - Pinned resolution: 50px (coarse50)
#   - Optimized LR: Cosine schedule with 500-step linear warmup (peak 1e-3)
#   - Complete isolation: Workdir runs/exhaustive_13cn2/ (zero overlap with runs/exhaustive/)
#   - 8 backbones: cnn, modal_projection, shufflenet, mixer, resnet, convnext, vit, swin
#   - 2 seeds: seed0, seed1
#
# USAGE:
#   # Run full 118-run sweep across all 16 GPUs:
#   GPUS=0-15 scripts/study_conditioning/08_exhaustive_13cn2.sh
#
#   # Run subset of GPUs or single seed:
#   GPUS=0-7 SEEDS=0 scripts/study_conditioning/08_exhaustive_13cn2.sh
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

export SWEEP="configs/sweeps/exhaustive_13cn2.py"
export WORKDIR="${WORKDIR:-runs/exhaustive_13cn2}"
export SEEDS="${SEEDS:-0,1}"
export CSC_EXHAUSTIVE_SEEDS="${SEEDS}"
export DATA_CONFIG="${DATA_CONFIG:-study500}"
export DATA_DIR="${DATA_DIR:-data/v2/study}"
export GPUS="${GPUS:-0-15}"
export PYTHON="${PYTHON:-/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python}"
export JOBS_PER_GPU="${JOBS_PER_GPU:-1}"
export JOBS_PER_GPU_EVAL="${JOBS_PER_GPU_EVAL:-4}"
export PACKS="${PACKS:-data/packs/pairs}"

# Strictly pin resolution to 50px
export CSC_EXHAUSTIVE_RESOLUTION="50"
TARGET_RES="50"

source scripts/study_conditioning/_common.sh
export SWEEP="configs/sweeps/exhaustive_13cn2.py"

# Pre-flight sanitation: clean leaked POSIX shared memory segments from Python multiprocessing
echo "=== Purging orphaned POSIX shared memory objects..."
find /dev/shm -user "$(whoami)" -name "psm_*" -delete 2>/dev/null || true

ensure_manifest

export CSC_EXHAUSTIVE_RESOLUTION="${TARGET_RES}"
export CSC_EXHAUSTIVE_DATA="${DATA_CONFIG}"
export CSC_EXHAUSTIVE_STEPS="${STEPS:-10000}"
export CSC_EXHAUSTIVE_PACKS="${PACKS}"

echo "================================================================================"
echo " Starting 13-Level Exhaustive Conditioning Study"
echo " Resolution : ${TARGET_RES} px"
echo " Seeds      : ${SEEDS}"
echo " Steps      : ${CSC_EXHAUSTIVE_STEPS}"
echo " GPUs       : ${GPUS}"
echo " Workdir    : ${WORKDIR}"
echo " Packs      : ${PACKS}/${TARGET_RES}"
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
    elif [[ "${VERIFY_PACKS:-0}" == "1" ]]; then
        echo "Pack ${out_dir} exists. Verifying SHA-256 against manifest..."
        "${PYTHON}" scripts/pack_memmap.py \
            --manifest "${MANIFEST}" \
            --dataset "study500/${split}/all_cn2" \
            --register "configs/data/${DATA_CONFIG}.py" \
            --out "${out_dir}" \
            --verify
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

# Set SQLite WAL mode on workdir initialization
mkdir -p "${WORKDIR}"
if [[ ! -f "${WORKDIR}/sweep.db" ]]; then
    "${PYTHON}" -c "
import sqlite3
con = sqlite3.connect('${WORKDIR}/sweep.db')
con.execute('PRAGMA journal_mode=WAL;')
con.execute('PRAGMA busy_timeout=30000;')
con.commit()
con.close()
"
fi

echo "=== Launching 118-run training sweep across GPUs ${GPUS} (workdir: ${WORKDIR})..."
"${PYTHON}" -m csc.launch.sweep \
    --sweep "${SWEEP}" \
    --manifest "${MANIFEST}" \
    --workdir "${WORKDIR}" \
    --gpus "${GPUS}" \
    --jobs-per-gpu "${JOBS_PER_GPU:-1}" \
    --python "${PYTHON}" \
    --resume

echo "=== Training sweep completed. Launching parallel evaluation queue across GPUs ${GPUS}..."
"${PYTHON}" -m csc.launch.sweep_eval \
    --workdir "${WORKDIR}" \
    --manifest "${MANIFEST}" \
    --register "configs/data/${DATA_CONFIG}.py" \
    --gpus "${GPUS}" \
    --jobs-per-gpu "${JOBS_PER_GPU_EVAL:-4}" \
    --python "${PYTHON}" \
    --checkpoint best

echo "================================================================================"
echo " 13-Level Exhaustive Conditioning Study Completed Successfully!"
echo " Runs recorded in ${WORKDIR}"
echo "================================================================================"
