#!/usr/bin/env bash
# P0 queue v2 (2026-10-19, replaces run_p0_queue.sh after the hash fix and the E6 finding).
#
# Changes vs v1:
#   * training uses GPUs 0-13; GPUs 14,15 are reserved for scripts/paper/regen_highres.py (E10 data);
#   * E10 (core 3 arms on the mixed-resolution dataset, C_n^2 >= 2.5e-8 regenerated at dx=0.05 mm)
#     runs right after E1/E5, and E2 (K) + E3 (extrapolation) use the corrected dataset;
#   * E1 (mechanism ablations), E5 (null test) and E4 (20k plain vs warm-start) stay on the original
#     dataset so they remain comparable with the existing runs they are compared against.
set -euo pipefail

cd /home/lzepedanunez_google_com/conditional_signal_classification
PY=/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python
SWEEP=/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/csc-sweep
CFG=configs/sweeps/pilot_hypothesis.py
M_OLD=data/v2/study50_pilots/manifest.json
M_HR=data/v2/study50_pilots_hrmix/manifest.json
GPUS=0-13
export CSC_PILOT_STEPS=10000 CSC_PILOT_WARMUP=500 CSC_PILOT_SEEDS=0,1,2,3,4
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
BB10=cnn,resnet,fno,convnext,shufflenet,mixer,vit,swin,funnel_vit,vmamba
BB4=resnet,vit,fno,vmamba

best_lr () { $PY -c "import json;d=json.load(open('optics_letters/figures/hero/hero_data.json'));print(d['$1/$2']['lr'])"; }
run_best_lr () {  # $1=arm  $2=tag-suffix  $3=manifest
  for bb in ${BB10//,/ }; do
    CSC_PILOT_LR=$(best_lr $bb $1) CSC_PILOT_TAG_SUFFIX="${2}" CSC_PILOT_BACKBONES=$bb CSC_PILOT_ARMS=$1 \
      $SWEEP --sweep $CFG --manifest $3 --gpus $GPUS --jobs-per-gpu 2 --resume
  done
}

echo "[$(date -u +%FT%TZ)] waiting for any running csc-sweep / csc.launch.train (E1 from v1) to exit"
while pgrep -f "bin/csc-sweep" > /dev/null || pgrep -f "csc.launch.train" > /dev/null; do sleep 60; done

echo "=== [E1] Wave 5 Mechanism & Stage Ablations (lr=1e-3, original data) ==="
CSC_PILOT_LR=1e-3 CSC_PILOT_TAG_SUFFIX=_10k_lr1e-3 CSC_PILOT_BACKBONES=$BB10 \
CSC_PILOT_ARMS=same_cn2_global,same_cn2_spatial,same_real_lora,same_real_bn_adapt,same_real_global_first,same_real_global_mid,same_real_global_last \
  $SWEEP --sweep $CFG --manifest $M_OLD --gpus $GPUS --jobs-per-gpu 2 --resume
CSC_PILOT_LR=1e-3 CSC_PILOT_TAG_SUFFIX=_10k_lr1e-3 CSC_PILOT_BACKBONES=vit \
CSC_PILOT_ARMS=same_real_xattn_rope,same_real_token_concat,same_cn2_xattn_rope \
  $SWEEP --sweep $CFG --manifest $M_OLD --gpus $GPUS --jobs-per-gpu 2 --resume
JAX_PLATFORMS=cpu $PY scripts/paper/plot_mechanisms.py || true

echo "=== [E5] Shuffled-Pilot Null Test (eval only, original data) ==="
$PY scripts/paper/table_null.py --run-eval --gpus $GPUS --jobs-per-gpu 2 || true

echo "[$(date -u +%FT%TZ)] waiting for the mixed-resolution manifest ($M_HR)"
while [ ! -f "$M_HR" ]; do sleep 120; done

echo "=== [E10] Core arms on the corrected (mixed-resolution) dataset, best LR, N=5 ==="
for arm in plain same_real_global same_real_spatial; do
  run_best_lr $arm _10k_hrmix $M_HR
done

echo "=== [E2a] Fixed-K models on corrected data (K in 1,2,3) ==="
for K in 1 2 3; do
  export CSC_PILOT_K_MAX=$K CSC_PILOT_K_TRAIN=fixed
  run_best_lr same_real_spatial _10k_hrmix_kfix${K} $M_HR
  run_best_lr same_real_global  _10k_hrmix_kfix${K} $M_HR
done
unset CSC_PILOT_K_MAX CSC_PILOT_K_TRAIN

echo "=== [E2b] Variable-K models on corrected data + K=0..4 eval ==="
export CSC_PILOT_K_TRAIN=uniform
run_best_lr same_real_spatial _10k_hrmix_kuni $M_HR
run_best_lr same_real_global  _10k_hrmix_kuni $M_HR
unset CSC_PILOT_K_TRAIN
for K in 0 1 2 3 4; do
  $PY scripts/paper/eval_many.py --manifest $M_HR --name best_k${K} --k ${K} --gpus $GPUS --jobs-per-gpu 2 \
    --runs "runs/pilot_study/all_per_image_zscore_10k_hrmix_kuni/*/*/seed*/*"
done

echo "=== [E2c] Single-pilot identity (K=1, pilot p) on corrected data, 4 backbones ==="
for P in 0 1 2 3; do
  export CSC_PILOT_K_MAX=1 CSC_PILOT_K_TRAIN=fixed CSC_PILOT_SUBSET=$P
  for arm in same_real_spatial same_real_global; do
    for bb in ${BB4//,/ }; do
      CSC_PILOT_LR=$(best_lr $bb $arm) CSC_PILOT_TAG_SUFFIX="_10k_hrmix_k1_p${P}" CSC_PILOT_BACKBONES=$bb \
      CSC_PILOT_ARMS=$arm $SWEEP --sweep $CFG --manifest $M_HR --gpus $GPUS --jobs-per-gpu 2 --resume
    done
  done
done
unset CSC_PILOT_K_MAX CSC_PILOT_K_TRAIN CSC_PILOT_SUBSET

echo "=== [E3] Extrapolation to unseen strong turbulence on corrected data ==="
CSC_PILOT_SCENARIO=extrap CSC_PILOT_LR=1e-3 CSC_PILOT_TAG_SUFFIX=_10k_hrmix_lr1e-3 CSC_PILOT_BACKBONES=$BB10 \
CSC_PILOT_ARMS=plain,same_cn2_global,same_cn2_spatial,same_real_global,same_real_spatial \
  $SWEEP --sweep $CFG --manifest $M_HR --gpus $GPUS --jobs-per-gpu 2 --resume
export CSC_PILOT_SCENARIO=extrap
run_best_lr plain _10k_hrmix_bestlr $M_HR
run_best_lr same_real_spatial _10k_hrmix_bestlr $M_HR
unset CSC_PILOT_SCENARIO

echo "=== [E4] 20k-step plain control (original data, to match the warm-start runs) ==="
export CSC_PILOT_STEPS=20000 CSC_PILOT_WARMUP=1000
CSC_PILOT_LR=1e-3 CSC_PILOT_TAG_SUFFIX=_20k_lr1e-3 CSC_PILOT_BACKBONES=$BB10 CSC_PILOT_ARMS=plain \
  $SWEEP --sweep $CFG --manifest $M_OLD --gpus $GPUS --jobs-per-gpu 2 --resume
run_best_lr plain _20k_bestlr $M_OLD
export CSC_PILOT_STEPS=10000 CSC_PILOT_WARMUP=500
JAX_PLATFORMS=cpu $PY scripts/paper/table_warmstart.py || true
echo "[$(date -u +%FT%TZ)] P0 queue v2 finished"
