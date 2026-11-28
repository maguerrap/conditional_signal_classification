#!/usr/bin/env bash
# Clean, protocol-matched, shortcut-free Experiment E8 (Photon Budget Sweep):
#   - Pure Poisson shot noise (read_sigma=0.0 -> zero dark-corner mode-count leak)
#   - Identical AugmentConfig (roll=0, shift=0, eval_detector_noise=True) across ALL
#     N_phot in {1e2, 3e2, 1e3, 3e3, 1e4, 1e6}, including protocol-matched 1e6 & eqphot1e6
#   - VMamba LR=1e-3 (best_e8clean) to eliminate low-photon training collapse
# Runs across all 16 A100 GPUs (0-15, 48 concurrent slots for training, 32 for eval).
set -euo pipefail

cd /home/lzepedanunez_google_com/conditional_signal_classification
PY=/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python
SWEEP=/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/csc-sweep
CFG=configs/sweeps/pilot_hypothesis.py
MANIFEST_HR=data/v2/study50_pilots_hrmix/manifest.json
GPUS_CSV="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"

echo "=================================================================="
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Step 1: Clean E8 Training (380 runs across 16 GPUs, 48 slots)"
echo "=================================================================="
CSC_PILOT_MULTI_QUEUE=e8_clean \
  $SWEEP --sweep "$CFG" --manifest "$MANIFEST_HR" --gpus 0-15 --jobs-per-gpu 3 --resume

echo "=================================================================="
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Step 2: Clean E8 Zero-Shot Evals on protocol-matched 1e6 models"
echo "=================================================================="
$PY scripts/paper/eval_e7_e8.py --gpus "$GPUS_CSV" --jobs-per-gpu 2 --mode e8_clean

echo "=================================================================="
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Step 3: Regenerate photon_budget.{pdf,png} & table_photons.tex"
echo "=================================================================="
JAX_PLATFORMS=cpu $PY scripts/paper/plot_e8_photons.py
cp optics_letters/figures/photons/photon_budget.pdf optics_letters/arxiv/figures/photons/photon_budget.pdf
cp optics_letters/figures/tables/table_photons.tex optics_letters/arxiv/figures/tables/table_photons.tex

echo "=================================================================="
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Clean E8 Complete!"
echo "=================================================================="
