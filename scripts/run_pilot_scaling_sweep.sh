#!/usr/bin/env bash
# ==============================================================================
# Full Runner for Pilot Beam Scaling Sweep (K in {2, 3, 4} Fixed vs. Uniform K)
# 480 Configurations across 16 NVIDIA A100-SXM4-40GB GPUs
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$ROOT_DIR"

PYTHON="/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python"
export PYTHONPATH="."
export CUDA_DEVICE_ORDER="PCI_BUS_ID"

# Setup shared JAX compilation cache
export CSC_JAX_CACHE_DIR="/home/lzepedanunez_google_com/.cache/jax_nv_cache"
mkdir -p "$CSC_JAX_CACHE_DIR"
export JAX_COMPILATION_CACHE_DIR="$CSC_JAX_CACHE_DIR"

SWEEP_CONFIG="configs/sweeps/pilot_scaling_sweep.py"
MANIFEST="data/v2/study/manifest.json"
WORKDIR="runs/pilot_scaling_sweep"
mkdir -p "$WORKDIR"
LOG_FILE="$WORKDIR/master_sweep_execution.log"

log() {
  local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  echo "$msg" | tee -a "$LOG_FILE"
}

log "======================================================================"
log "Starting Pilot Beam Scaling Sweep across 16 NVIDIA A100 GPUs"
log "Root directory: $ROOT_DIR"
log "Sweep config:   $SWEEP_CONFIG"
log "Manifest:       $MANIFEST"
log "Workdir:        $WORKDIR"
log "Log file:       $LOG_FILE"
log "Total runs:     480 (8 backbones x 4 regimes x 3 LRs x 5 seeds)"
log "======================================================================"

# ------------------------------------------------------------------------------
# Phase 1: Multi-GPU Training Sweep (480 jobs)
# ------------------------------------------------------------------------------
log ">>> PHASE 1: Launching multi-GPU training sweep (480 jobs across 16 GPUs)..."
$PYTHON -m csc.launch.sweep \
  --sweep "$SWEEP_CONFIG" \
  --manifest "$MANIFEST" \
  --workdir "$WORKDIR" \
  --gpus 0-15 \
  --jobs-per-gpu 1 \
  --launch-delay 5.0 \
  --resume 2>&1 | tee -a "$LOG_FILE"
log ">>> PHASE 1: Training sweep completed."

# ------------------------------------------------------------------------------
# Phase 2: Native Test Split Evaluation (best checkpoint)
# ------------------------------------------------------------------------------
log ">>> PHASE 2: Launching native test evaluation (best checkpoint)..."
$PYTHON -m csc.launch.sweep_eval \
  --workdir "$WORKDIR" \
  --manifest "$MANIFEST" \
  --gpus 0-15 \
  --jobs-per-gpu 4 \
  --python "$PYTHON" \
  --checkpoint best 2>&1 | tee -a "$LOG_FILE"
log ">>> PHASE 2: Native evaluation completed."

# ------------------------------------------------------------------------------
# Phase 3: Multi-K Scaling Evaluation (K in {1, 2, 3, 4})
# ------------------------------------------------------------------------------
log ">>> PHASE 3: Launching multi-K scaling evaluations (K=1, 2, 3, 4)..."
for k_val in 1 2 3 4; do
  log "--- Evaluating K=$k_val across 16 GPUs (4 jobs/GPU = 64 slots) ---"
  $PYTHON -m csc.launch.sweep_eval \
    --workdir "$WORKDIR" \
    --manifest "$MANIFEST" \
    --gpus 0-15 \
    --jobs-per-gpu 4 \
    --python "$PYTHON" \
    --checkpoint best \
    --k "$k_val" \
    --name "best_k${k_val}" 2>&1 | tee -a "$LOG_FILE"
  log "--- Completed K=$k_val ---"
done
log ">>> PHASE 3: Multi-K evaluations completed."

# ------------------------------------------------------------------------------
# Phase 4: Statistical Analysis and Scaling Figures Generation
# ------------------------------------------------------------------------------
log ">>> PHASE 4: Generating statistical analysis and pilot scaling figures..."
$PYTHON scripts/analyze_pilot_scaling_sweep.py \
  --workdir "$WORKDIR" \
  --output-dir "$WORKDIR/analysis" 2>&1 | tee -a "$LOG_FILE"

log ">>> PHASE 4: Analysis and figures successfully generated!"
log "======================================================================"
log "Pilot Beam Scaling Sweep pipeline successfully completed!"
log "======================================================================"

