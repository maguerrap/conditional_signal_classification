#!/usr/bin/env bash
# P0 queue v3 (2026-10-20): Full 16-GPU (32-slot) unified queue with zero tail-drain between blocks.
#
# Why v3 replaces v2:
#   1. Uses all 16 GPUs (--gpus 0-15 --jobs-per-gpu 2 = 32 concurrent slots) now that E10 data
#      regeneration on GPUs 14-15 is 100% complete.
#   2. Replaces the per-backbone bash loop (which only queued 5 seeds = 5 jobs at a time, leaving
#      27/32 GPU slots idle) with CSC_PILOT_MULTI_QUEUE=hrmix_all (710 remaining E2a/E2b/E2c/E3
#      jobs in a single continuous 32-slot pool) followed by CSC_PILOT_MULTI_QUEUE=e4_all (100 E4
#      jobs in a single 32-slot pool).
set -euo pipefail

cd /home/lzepedanunez_google_com/conditional_signal_classification
PY=/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python
SWEEP=/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/csc-sweep
CFG=configs/sweeps/pilot_hypothesis.py
M_OLD=data/v2/study50_pilots/manifest.json
M_HR=data/v2/study50_pilots_hrmix/manifest.json
GPUS=0-15
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

echo "[$(date -u +%FT%TZ)] waiting for last 5 vmamba kfix2 jobs from v2 to exit..."
while pgrep -f "bin/csc-sweep" > /dev/null || pgrep -f "csc.launch.train" > /dev/null; do
  sleep 5
done

echo "[$(date -u +%FT%TZ)] updating plot_k_scaling.py with completed K=1,2 results..."
JAX_PLATFORMS=cpu $PY scripts/paper/plot_k_scaling.py || true

# Background CPU watcher that regenerates tables/figures as each sub-block inside hrmix_all completes
(
  sleep 15
  k3_done=0
  p_done=0
  while pgrep -f "bin/csc-sweep" > /dev/null; do
    sleep 60
    if [ "$k3_done" -eq 0 ]; then
      n_k3=$(find runs/pilot_study/all_per_image_zscore_10k_hrmix_kfix3 -name "results.h5" -path "*/eval/best/*" 2>/dev/null | wc -l)
      if [ "$n_k3" -ge 100 ]; then
        echo "[$(date -u +%FT%TZ)] [watcher] E2a K=3 reached 100/100; running plot_k_scaling.py"
        JAX_PLATFORMS=cpu $PY scripts/paper/plot_k_scaling.py || true
        k3_done=1
      fi
    fi
    if [ "$p_done" -eq 0 ]; then
      n_p=$(find runs/pilot_study/all_per_image_zscore_10k_hrmix_k1_p* -name "results.h5" -path "*/eval/best/*" 2>/dev/null | wc -l)
      if [ "$n_p" -ge 160 ]; then
        echo "[$(date -u +%FT%TZ)] [watcher] E2c single-pilot identity reached 160/160; running plot_k_scaling.py"
        JAX_PLATFORMS=cpu $PY scripts/paper/plot_k_scaling.py || true
        p_done=1
      fi
    fi
  done
) &
WATCHER_PID=$!

echo "=== [E2a K=3 + E2b kuni + E2c pilot identity + E3 extrap] Unified 32-slot queue on GPUs $GPUS ==="
CSC_PILOT_MULTI_QUEUE=hrmix_all \
  $SWEEP --sweep $CFG --manifest $M_HR --gpus $GPUS --jobs-per-gpu 2 --resume

kill $WATCHER_PID 2>/dev/null || true

echo "=== [E2b Eval] Evaluating variable-K models at K=0..4 on GPUs $GPUS ==="
for K in 0 1 2 3 4; do
  $PY scripts/paper/eval_many.py --manifest $M_HR --name best_k${K} --k ${K} --gpus $GPUS --jobs-per-gpu 2 \
    --runs "runs/pilot_study/all_per_image_zscore_10k_hrmix_kuni/*/*/seed*/*"
done

echo "=== [Post E2 & E3] Generating K-scaling and Extrapolation figures/tables ==="
JAX_PLATFORMS=cpu $PY scripts/paper/plot_k_scaling.py || true
JAX_PLATFORMS=cpu $PY scripts/paper/plot_extrap.py || true

echo "=== [E4] 20k-step plain control (100 runs across GPUs $GPUS, 32 slots) ==="
CSC_PILOT_MULTI_QUEUE=e4_all \
  $SWEEP --sweep $CFG --manifest $M_OLD --gpus $GPUS --jobs-per-gpu 2 --resume

JAX_PLATFORMS=cpu $PY scripts/paper/table_warmstart.py || true
echo "[$(date -u +%FT%TZ)] P0 queue v3 finished"
