#!/usr/bin/env bash
# ==============================================================================
# Phase 5: Alphabet Character-by-Character Ranking (c in {0, ..., 14})
# Phase 6: Statistical Analysis & Comprehensive Report Generation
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

MANIFEST="data/v2/study/manifest.json"
WORKDIR="runs/exhaustive_13cn2_pilots_sweep"
mkdir -p "$WORKDIR"
LOG_FILE="$WORKDIR/phase5_phase6_execution.log"

log() {
  local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  echo "$msg" | tee -a "$LOG_FILE"
}

log "======================================================================"
log "Starting Phase 5 & Phase 6 across 16 NVIDIA A100 GPUs"
log "Workdir: $WORKDIR"
log "Manifest: $MANIFEST"
log "======================================================================"

# ------------------------------------------------------------------------------
# Phase 5: Alphabet Character-by-Character Ranking (c in {0, ..., 14})
# ------------------------------------------------------------------------------
log ">>> PHASE 5: Launching character-by-character ranking evaluations (c=0..14)..."
for char_id in $(seq 0 14); do
  log "--- [Phase 5] Evaluating Pilot Character c=$char_id across 16 GPUs (4 jobs/GPU = 64 concurrent workers) ---"
  $PYTHON -m csc.launch.sweep_eval \
    --workdir "$WORKDIR" \
    --manifest "$MANIFEST" \
    --gpus 0-15 \
    --jobs-per-gpu 4 \
    --python "$PYTHON" \
    --checkpoint best \
    --pilot-char "$char_id" \
    --name "best_char${char_id}" 2>&1 | tee -a "$LOG_FILE"
  log "--- [Phase 5] Completed Pilot Character c=$char_id ---"
done
log ">>> PHASE 5: Character evaluations c=0..14 completed."

# ------------------------------------------------------------------------------
# Phase 6: Statistical Analysis and Report Generation
# ------------------------------------------------------------------------------
log ">>> PHASE 6: Running statistical analysis and character ranking summary..."
$PYTHON scripts/analyze_pilot_sweep.py \
  --workdir "$WORKDIR" \
  --output-dir "$WORKDIR/analysis" 2>&1 | tee -a "$LOG_FILE"

log ">>> PHASE 6: Analysis complete! Summary generated at $WORKDIR/analysis/pilot_sweep_report.md"
log "======================================================================"
log "Phases 5 & 6 successfully completed!"
log "======================================================================"
