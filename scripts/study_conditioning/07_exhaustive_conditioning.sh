#!/usr/bin/env bash
#
# Exhaustive Conditioning Study across 8 Backbones and all Conditioning Variants.
#
# Explores:
#   - Core injection mechanisms: none, bn_adapt, channel_concat, film, film_late,
#     hypernet_lora (rank 4, 8, 16), adaln, adaln_zero, xattn, token_concat_resampled, oracle_cn2.
#   - Encoders & ablations: cnn_mean vs cnn_deepsets, aux_cn2_weight=0.05, init_scale=0.01.
#   - Controls: scope="global" for unmatched turbulence strength, plus evaluation-time
#     shuffled reference null test.
#
# Resumable: re-run it after an interruption.
#
# Usage:
#   GPUS=0-15 scripts/study_conditioning/07_exhaustive_conditioning.sh
#   SEEDS=0,1 GPUS=0-7 scripts/study_conditioning/07_exhaustive_conditioning.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

export SWEEP="configs/sweeps/exhaustive_conditioning.py"
export WORKDIR="${WORKDIR:-runs/exhaustive}"
export SEEDS="${SEEDS:-0,1}"
export CSC_EXHAUSTIVE_SEEDS="${SEEDS}"
export DATA_CONFIG="${DATA_CONFIG:-study500}"
export DATA_DIR="${DATA_DIR:-data/v2/study}"
export JOBS_PER_GPU_EVAL="${JOBS_PER_GPU_EVAL:-4}"

source scripts/study_conditioning/_common.sh

ensure_manifest

TARGET_RES="${CSC_EXHAUSTIVE_RESOLUTION:-$(coarse_target 3)}"
export CSC_EXHAUSTIVE_RESOLUTION="${TARGET_RES}"
export CSC_EXHAUSTIVE_DATA="${DATA_CONFIG}"
export CSC_EXHAUSTIVE_STEPS="${STEPS:-10000}"
export CSC_EXHAUSTIVE_PACKS="${PACKS}"

echo "================================================================================"
echo " Starting Exhaustive Conditioning Study"
echo " Resolution : ${TARGET_RES} px"
echo " Seeds      : ${SEEDS}"
echo " Steps      : ${CSC_EXHAUSTIVE_STEPS}"
echo " GPUs       : ${GPUS}"
echo " Workdir    : ${WORKDIR}"
echo "================================================================================"

# Pack cell if needed
pack_cell "${TARGET_RES}"

echo "=== Launching training sweep across GPUs ${GPUS}..."
"${PYTHON}" -m csc.launch.sweep \
    --sweep "${SWEEP}" \
    --manifest "${MANIFEST}" \
    --workdir "${WORKDIR}" \
    --gpus "${GPUS}" \
    --jobs-per-gpu "${JOBS_PER_GPU:-1}" \
    --resume

echo "=== Training sweep completed. Launching parallel evaluation queue across GPUs ${GPUS}..."
evaluate_new_runs

echo "================================================================================"
echo " Exhaustive Conditioning Study Completed Successfully!"
echo " Runs recorded in ${WORKDIR}"
echo "================================================================================"

