#!/usr/bin/env bash
# Master execution queue for Priority P1 Experiments E7 (channel decorrelation rho) & E8 (photon budget).
# Runs across all 16 GPUs (0-15, 32 concurrent slots for training/eval).
set -euo pipefail

cd /home/lzepedanunez_google_com/conditional_signal_classification
PY=/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python
SWEEP=/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/csc-sweep
CFG=configs/sweeps/pilot_hypothesis.py
MANIFEST_HR=data/v2/study50_pilots_hrmix/manifest.json
GPUS_CSV="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"
BB4="resnet,vit,fno,vmamba"

echo "=================================================================="
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Step 1: E8a Zero-Shot Photon-Budget Evaluations (1,250 evals)"
echo "=================================================================="
$PY scripts/paper/eval_e7_e8.py --gpus "$GPUS_CSV" --jobs-per-gpu 2 --mode e8
JAX_PLATFORMS=cpu $PY scripts/paper/plot_e8_photons.py

echo "=================================================================="
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Step 2: E7a Test Shard Generation (rho in {0,0.25,0.5,0.75,0.9,0.95}) + Zero-Shot Evals (600 evals)"
echo "=================================================================="
$PY scripts/paper/gen_e7_rho_data.py --gpus "$GPUS_CSV" --test-only
$PY scripts/paper/eval_e7_e8.py --gpus "$GPUS_CSV" --jobs-per-gpu 2 --mode e7
JAX_PLATFORMS=cpu $PY scripts/paper/plot_e7_rho.py

echo "=================================================================="
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Step 3: E7b Train+Val Shard Generation (rho in {0.5, 0.9}) + Retraining (80 runs)"
echo "=================================================================="
$PY scripts/paper/gen_e7_rho_data.py --gpus "$GPUS_CSV"

while pgrep -f "run_capacity.sh" > /dev/null; do
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Waiting for E9 capacity sweep on GPUs 5-15 to finish before E7b/E8b training..."
  sleep 30
done

for RHO in 0.5 0.9; do
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] E7b Retraining at rho=${RHO} on ${BB4} (40 runs across 32 slots)"
  CSC_PILOT_STEPS=10000 CSC_PILOT_WARMUP=500 CSC_PILOT_SEEDS=0,1,2,3,4 \
  CSC_PILOT_SCENARIO=all CSC_PILOT_K_MAX=4 CSC_PILOT_K_TRAIN=fixed CSC_PILOT_LR=best \
  CSC_PILOT_TAG_SUFFIX="_10k_hrmix_rho${RHO}" \
  CSC_PILOT_BACKBONES="$BB4" CSC_PILOT_ARMS="same_real_spatial,same_real_global" \
    $SWEEP --sweep "$CFG" --manifest "data/v2/study50_pilots_hrmix_rho${RHO}/manifest.json" \
    --gpus 0-15 --jobs-per-gpu 2 --resume
  JAX_PLATFORMS=cpu $PY scripts/paper/plot_e7_rho.py
done

echo "=================================================================="
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Step 4: E8b Photon-Budget Retraining (500 runs across 32 slots)"
echo "=================================================================="
CSC_PILOT_MULTI_QUEUE=e8_all \
  $SWEEP --sweep "$CFG" --manifest "$MANIFEST_HR" --gpus 0-15 --jobs-per-gpu 2 --resume
JAX_PLATFORMS=cpu $PY scripts/paper/plot_e8_photons.py

echo "=================================================================="
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] E7 & E8 Complete!"
echo "=================================================================="
