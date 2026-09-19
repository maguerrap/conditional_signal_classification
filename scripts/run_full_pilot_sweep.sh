#!/usr/bin/env bash
# ==============================================================================
# Full Long-Running Sweep Runner for Pilot Character Conditioning
# ==============================================================================
# This script executes the complete training and evaluation pipeline across
# 16 NVIDIA A100 GPUs in the background:
#   Phase 1: Multi-GPU Training Sweep (720 configurations, fixed K=1 primary, K=2 ablation)
#   Phase 2: Standard Test Evaluation (best checkpoint, default K=1)
#   Phase 3: Target-Fed Oracle Fidelity Check (c_pilot = c_target)
#   Phase 4: Multi-K Scaling Evaluation (K in {2, 3, 4})
#   Phase 5: Alphabet Character-by-Character Ranking (c in {0, ..., 14})
#   Phase 6: Statistical Analysis & Report Generation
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

SWEEP_CONFIG="configs/sweeps/exhaustive_13cn2_pilots_sweep.py"
MANIFEST="data/v2/study/manifest.json"
WORKDIR="runs/exhaustive_13cn2_pilots_sweep"
mkdir -p "$WORKDIR"
LOG_FILE="$WORKDIR/master_sweep_execution.log"

log() {
  local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  echo "$msg" | tee -a "$LOG_FILE"
}

log "======================================================================"
log "Starting Master Pilot Conditioning Sweep across 16 A100 GPUs"
log "Root directory: $ROOT_DIR"
log "Sweep config:   $SWEEP_CONFIG"
log "Manifest:       $MANIFEST"
log "Workdir:        $WORKDIR"
log "Log file:       $LOG_FILE"
log "======================================================================"

# ------------------------------------------------------------------------------
# Phase 1: Training Sweep across 16 GPUs
# ------------------------------------------------------------------------------
log ">>> PHASE 1: Launching multi-GPU training sweep (720 jobs)..."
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
# Phase 2: Standard Test Evaluation (best checkpoint, default K=1)
# ------------------------------------------------------------------------------
log ">>> PHASE 2: Launching standard evaluation (best checkpoint, K=1)..."
$PYTHON -m csc.launch.sweep_eval \
  --workdir "$WORKDIR" \
  --manifest "$MANIFEST" \
  --gpus 0-15 \
  --jobs-per-gpu 2 \
  --checkpoint best \
  --register configs/data/study500.py 2>&1 | tee -a "$LOG_FILE"
log ">>> PHASE 2: Standard evaluation completed."

# ------------------------------------------------------------------------------
# Phase 3: Target-Fed Oracle Fidelity Check (c_pilot = c_target)
# ------------------------------------------------------------------------------
log ">>> PHASE 3: Launching Target-Fed Oracle Fidelity Check..."
$PYTHON -m csc.launch.sweep_eval \
  --workdir "$WORKDIR" \
  --manifest "$MANIFEST" \
  --gpus 0-15 \
  --jobs-per-gpu 2 \
  --checkpoint best \
  --target-fed-oracle \
  --name best_target_oracle \
  --register configs/data/study500.py 2>&1 | tee -a "$LOG_FILE"
log ">>> PHASE 3: Target-Fed Oracle Fidelity Check completed."

# ------------------------------------------------------------------------------
# Phase 4: Multi-K Scaling Evaluation (K in {2, 3, 4})
# ------------------------------------------------------------------------------
log ">>> PHASE 4: Launching multi-K scaling evaluations (K=2, 3, 4)..."
for k_val in 2 3 4; do
  log "--- Evaluating K=$k_val ---"
  $PYTHON -m csc.launch.sweep_eval \
    --workdir "$WORKDIR" \
    --manifest "$MANIFEST" \
    --gpus 0-15 \
    --jobs-per-gpu 2 \
    --checkpoint best \
    --k "$k_val" \
    --register configs/data/study500.py 2>&1 | tee -a "$LOG_FILE"
done
log ">>> PHASE 4: Multi-K scaling evaluations completed."

# ------------------------------------------------------------------------------
# Phase 5: Alphabet Character-by-Character Ranking (c in {0, ..., 14})
# ------------------------------------------------------------------------------
log ">>> PHASE 5: Launching character-by-character ranking evaluations (c=0..14)..."
for char_id in $(seq 0 14); do
  log "--- Evaluating Pilot Character c=$char_id ---"
  $PYTHON -m csc.launch.sweep_eval \
    --workdir "$WORKDIR" \
    --manifest "$MANIFEST" \
    --gpus 0-15 \
    --jobs-per-gpu 2 \
    --checkpoint best \
    --pilot-char "$char_id" \
    --name "best_char${char_id}" \
    --register configs/data/study500.py 2>&1 | tee -a "$LOG_FILE"
done
log ">>> PHASE 5: Character evaluations completed."

# ------------------------------------------------------------------------------
# Phase 6: Statistical Analysis and Report Generation
# ------------------------------------------------------------------------------
log ">>> PHASE 6: Running statistical analysis and character ranking summary..."
$PYTHON scripts/analyze_pilot_sweep.py \
  --workdir "$WORKDIR" \
  --output-dir "$WORKDIR/analysis" 2>&1 | tee -a "$LOG_FILE"
log ">>> PHASE 6: Analysis complete! Summary generated at $WORKDIR/analysis/pilot_sweep_report.md"

log "======================================================================"
log "Master Pilot Conditioning Sweep successfully completed!"
log "======================================================================"

