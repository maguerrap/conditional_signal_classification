#!/usr/bin/env bash
# Token-concatenation experiment (docs/TOKEN_CONCAT.md): corrected data, K=4 same-realization pilots,
# LR grid x 5 seeds, 10k steps.  Arms: same_real_token_concat on vit/funnel_vit/swin/vmamba (GPUs 0-11)
# and same_real_token_concat_mid on vit (GPUs 12-15), run concurrently per learning rate.
# Launch detached:  setsid nohup scripts/paper/run_token_concat.sh > logs/run_token_concat.log 2>&1 < /dev/null & disown
set -uo pipefail
cd /home/lzepedanunez_google_com/conditional_signal_classification
SWEEP=/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/csc-sweep
CFG=configs/sweeps/pilot_hypothesis.py
MANIFEST=data/v2/study50_pilots_hrmix/manifest.json

run() {  # $1=lr $2=backbones $3=arm $4=gpus
  CSC_PILOT_STEPS=10000 CSC_PILOT_WARMUP=500 CSC_PILOT_SEEDS=0,1,2,3,4 \
  CSC_PILOT_SCENARIO=all CSC_PILOT_K_MAX=4 CSC_PILOT_K_TRAIN=fixed CSC_PILOT_LR="$1" \
  CSC_PILOT_TAG_SUFFIX="_10k_hrmix_tok_lr$1" CSC_PILOT_BACKBONES="$2" CSC_PILOT_ARMS="$3" \
    "$SWEEP" --sweep "$CFG" --manifest "$MANIFEST" --gpus "$4" --jobs-per-gpu 2 --resume \
    > "logs/token_concat_lr$1_$3.log" 2>&1
}

for LR in 1e-3 3e-4 3e-3 1e-4 5e-3 1e-2; do
  echo "[$(date -u +%FT%TZ)] lr=${LR} start"
  run "$LR" vit,funnel_vit,swin,vmamba same_real_token_concat 0-11 &
  run "$LR" vit same_real_token_concat_mid 12-15 &
  wait
  echo "[$(date -u +%FT%TZ)] lr=${LR} done"
done
echo "[$(date -u +%FT%TZ)] all done"

