#!/usr/bin/env bash
# Capacity control (E9): unconditioned "large" backbones (~4x parameters) on the corrected data.
# Each backbone is trained at the validation-best LR of its base unconditioned model and the two
# neighbouring LRs of the grid (5 seeds each). One csc-sweep per LR group, each on its own GPU
# subset, all running concurrently. (The lr=1e-4 group, FNO only, runs separately on GPUs 0-4.)
# Results: runs/pilot_study/all_per_image_zscore_10k_hrmix_large_lr*/
set -uo pipefail
cd /home/lzepedanunez_google_com/conditional_signal_classification
SWEEP=/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/csc-sweep
CFG=configs/sweeps/pilot_hypothesis.py
M_HR=data/v2/study50_pilots_hrmix/manifest.json
export CSC_PILOT_STEPS=10000 CSC_PILOT_WARMUP=500 CSC_PILOT_SEEDS=0,1,2,3,4 CSC_PILOT_SIZE=large CSC_PILOT_ARMS=plain
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

launch () {  # $1=lr $2=backbones $3=gpus
  CSC_PILOT_LR=$1 CSC_PILOT_TAG_SUFFIX="_10k_hrmix_large_lr$1" CSC_PILOT_BACKBONES="$2" \
    $SWEEP --sweep $CFG --manifest $M_HR --gpus "$3" --jobs-per-gpu 2 --resume > "logs/capacity_lr$1.log" 2>&1 &
}
launch 5e-3 cnn,resnet,convnext,shufflenet,mixer,vmamba 5,6,7
launch 1e-3 fno,shufflenet,vit,swin,funnel_vit,vmamba 8,9,10
launch 3e-3 shufflenet,mixer,vit,swin,funnel_vit,vmamba 11,12,13
launch 3e-4 fno,vit,swin,funnel_vit 14,15
( while pgrep -f "large_lr1e-4" > /dev/null; do sleep 60; done
  launch 1e-2 cnn,resnet,convnext,mixer 0,1,2,3,4; wait ) &
wait
echo "[$(date -u +%FT%TZ)] capacity control groups finished"
