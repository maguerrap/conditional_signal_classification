#!/usr/bin/env bash
# Retrained rho=0 control (referee request): pilots from an independent realization at the same Cn2,
# used for both training and testing. 1) generate rho=0 train/val shards, 2) train concat + global on
# 4 backbones x 5 seeds at the best LR, 3) refresh the rho figure/data.
set -euo pipefail
cd /home/lzepedanunez_google_com/conditional_signal_classification
PY=/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python
SWEEP=/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/csc-sweep
CFG=configs/sweeps/pilot_hypothesis.py
BB4="resnet,vit,fno,vmamba"
GPUS_CSV="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"

echo "[$(date -u +%FT%TZ)] rho=0 train/val shard generation"
CSC_E7_TRAIN_RHOS=0 $PY scripts/paper/gen_e7_rho_data.py --gpus "$GPUS_CSV"
python3 - <<'EOF'
import json
n=json.load(open("data/v2/study50_pilots_hrmix_rho0/rho_notes.json"))
assert "train" in n["splits_generated"], n
print("rho0 notes:", n)
EOF

echo "[$(date -u +%FT%TZ)] rho=0 retraining (40 runs)"
CSC_PILOT_STEPS=10000 CSC_PILOT_WARMUP=500 CSC_PILOT_SEEDS=0,1,2,3,4 \
CSC_PILOT_SCENARIO=all CSC_PILOT_K_MAX=4 CSC_PILOT_K_TRAIN=fixed CSC_PILOT_LR=best \
CSC_PILOT_TAG_SUFFIX="_10k_hrmix_rho0" \
CSC_PILOT_BACKBONES="$BB4" CSC_PILOT_ARMS="same_real_spatial,same_real_global" \
  $SWEEP --sweep "$CFG" --manifest "data/v2/study50_pilots_hrmix_rho0/manifest.json" \
  --gpus 0-15 --jobs-per-gpu 2 --resume
echo "[$(date -u +%FT%TZ)] done"
