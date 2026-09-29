#!/usr/bin/env bash
# ==============================================================================
# Modulation-Only PEFT Sweep Across 16 GPUs (Frozen Backbone Adaptation)
# ==============================================================================
#
# SCIENTIFIC OBJECTIVES:
#   1. Parameter-Efficient Adaptation of Frozen Backbones:
#      Augment pre-trained unconditioned backbones with identity-initialized
#      modulation heads (FiLM for Conv/Mixer/Modal, AdaLN-Zero for ViT/Swin).
#      Freeze 100% of backbone parameters and train ONLY the modulation parameters.
#   2. Compare Frozen PEFT (LCT K=4, LCT uniform K) against Full Fine-Tuning.
#   3. Evaluate adaptation efficiency across all 13 physical turbulence levels.
#
# USAGE:
#   GPUS=0-15 scripts/study_conditioning/14_modulation_peft_sweep.sh
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

export SWEEP="configs/sweeps/modulation_peft_sweep.py"
export WORKDIR="${WORKDIR:-runs/modulation_peft_study}"
export LRS="${LRS:-3e-4,1e-3,3e-3}"
export SEEDS="${SEEDS:-0,1,2,3,4}"
export STEPS="${STEPS:-5000}"
export CSC_PEFT_LRS="${LRS}"
export CSC_PEFT_SEEDS="${SEEDS}"
export DATA_CONFIG="${DATA_CONFIG:-study500}"
export DATA_DIR="${DATA_DIR:-data/v2/study}"
export GPUS="${GPUS:-0-15}"
export PYTHON="${PYTHON:-/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python}"
export JOBS_PER_GPU="${JOBS_PER_GPU:-2}"
export JOBS_PER_GPU_EVAL="${JOBS_PER_GPU_EVAL:-4}"
export PACKS="${PACKS:-data/packs/pairs}"
export LAUNCH_DELAY="${LAUNCH_DELAY:-2.0}"

# Strictly pin resolution to 50px
export CSC_PEFT_RESOLUTION="50"
TARGET_RES="50"

# Host CPU and compiler thread controls
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export XLA_FLAGS="${XLA_FLAGS:---xla_cpu_multi_thread_eigen=false}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-/tmp/jax_cache_${USER}}"
mkdir -p "${JAX_COMPILATION_CACHE_DIR}"

source scripts/study_conditioning/_common.sh
export SWEEP="configs/sweeps/modulation_peft_sweep.py"

# Pre-flight sanitation: clean leaked POSIX shared memory segments
echo "=== Purging orphaned POSIX shared memory objects..."
find /dev/shm -user "$(whoami)" -name "psm_*" -delete 2>/dev/null || true

export MANIFEST="configs/data/study500_manifest.json"
if [[ -f "${MANIFEST}" ]]; then
    echo "Using existing verified manifest: ${MANIFEST}"
else
    ensure_manifest
fi

export CSC_PEFT_RESOLUTION="${TARGET_RES}"
export CSC_PEFT_DATA="${DATA_CONFIG}"
export CSC_PEFT_STEPS="${STEPS:-5000}"
export CSC_PEFT_PACKS="${PACKS}"

echo "================================================================================"
echo " Starting Modulation PEFT Adaptation Benchmark (13 Physical Turbulence Levels)"
echo " Resolution   : ${TARGET_RES} px"
echo " LearningRates: ${LRS}"
echo " Seeds        : ${SEEDS}"
echo " Steps        : ${CSC_PEFT_STEPS}"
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

echo "================================================================================"
echo " Modulation PEFT Benchmark Finished Successfully!"
echo " Results Directory: ${WORKDIR}"
echo "================================================================================"
