#!/usr/bin/env bash
set -uo pipefail

PY="/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python"
SWEEP="/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/csc-sweep"
SWEEP_EVAL="/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/csc-sweep-eval"
MANIFEST="data/v2/study50_pilots/manifest.json"
CFG="configs/sweeps/pilot_hypothesis.py"
BACKBONES_10="cnn,resnet,fno,convnext,shufflenet,mixer,vit,swin,funnel_vit,vmamba"

export CSC_PILOT_STEPS=10000
export CSC_PILOT_WARMUP=500

echo "=== [Wave 1] Complete 3-seed 10k-step Core Sweep at lr=1e-4 (40/90 already DONE) ==="
CSC_PILOT_LR=1e-4 CSC_PILOT_TAG_SUFFIX="_10k_lr1e-4" CSC_PILOT_SEEDS=0,1,2 \
  CSC_PILOT_BACKBONES="${BACKBONES_10}" CSC_PILOT_ARMS="plain,same_real_global,same_real_spatial" \
  "${SWEEP}" --sweep "${CFG}" --manifest "${MANIFEST}" --gpus 0-15 --jobs-per-gpu 2 --resume || true
CSC_PILOT_LR=1e-4 CSC_PILOT_TAG_SUFFIX="_10k_lr1e-4" CSC_PILOT_SEEDS=0,1,2 \
  CSC_PILOT_BACKBONES="${BACKBONES_10}" CSC_PILOT_ARMS="plain,same_real_global,same_real_spatial" \
  "${SWEEP}" --sweep "${CFG}" --manifest "${MANIFEST}" --gpus 0-15 --jobs-per-gpu 2 --resume || true

"${PY}" scripts/verify_10k_convergence.py
"${PY}" scripts/plot_hero_master_grid.py

echo "=== [Wave 2] Complete 3-seed 10k-step Core Sweep at lr=1e-3 (10 backbones x 3 arms) ==="
CSC_PILOT_LR=1e-3 CSC_PILOT_TAG_SUFFIX="_10k_lr1e-3" CSC_PILOT_SEEDS=0,1,2 \
  CSC_PILOT_BACKBONES="${BACKBONES_10}" CSC_PILOT_ARMS="plain,same_real_global,same_real_spatial" \
  "${SWEEP}" --sweep "${CFG}" --manifest "${MANIFEST}" --gpus 0-15 --jobs-per-gpu 2 --resume

"${PY}" scripts/verify_10k_convergence.py
"${PY}" scripts/plot_hero_master_grid.py

echo "=== [Wave 3] Expand 10k-step Core Sweeps (lr=1e-4 & lr=1e-3) to N=5 seeds (seeds 0..4) ==="
for lr in 1e-4 1e-3; do
  CSC_PILOT_LR="${lr}" CSC_PILOT_TAG_SUFFIX="_10k_lr${lr}" CSC_PILOT_SEEDS=0,1,2,3,4 \
    CSC_PILOT_BACKBONES="${BACKBONES_10}" CSC_PILOT_ARMS="plain,same_real_global,same_real_spatial" \
    "${SWEEP}" --sweep "${CFG}" --manifest "${MANIFEST}" --gpus 0-15 --jobs-per-gpu 2 --resume
  "${PY}" scripts/verify_10k_convergence.py
  "${PY}" scripts/plot_hero_master_grid.py
done

echo "=== [Wave 4] 10k-step LR Sweep at lr in {3e-4, 3e-3, 5e-3} ==="
for lr in 3e-4 3e-3 5e-3; do
  CSC_PILOT_LR="${lr}" CSC_PILOT_TAG_SUFFIX="_10k_lr${lr}" CSC_PILOT_SEEDS=0,1,2,3,4 \
    CSC_PILOT_BACKBONES="${BACKBONES_10}" CSC_PILOT_ARMS="plain,same_real_global,same_real_spatial" \
    "${SWEEP}" --sweep "${CFG}" --manifest "${MANIFEST}" --gpus 0-15 --jobs-per-gpu 2 --resume
  "${PY}" scripts/verify_10k_convergence.py
  "${PY}" scripts/plot_hero_master_grid.py
done

echo "=== [Wave 5] 10k-step Warm-Start Sweeps (warm_finetune & warm_frozen from 10k plain) ==="
CSC_PILOT_LR=1e-3 CSC_PILOT_TAG_SUFFIX="_10k_warm_finetune" \
  CSC_PILOT_WARMSTART_ROOT="runs/pilot_study/all_per_image_zscore_10k_lr1e-3" \
  CSC_PILOT_FREEZE_BACKBONE=0 CSC_PILOT_SEEDS=0,1,2,3,4 \
  CSC_PILOT_BACKBONES="${BACKBONES_10}" CSC_PILOT_ARMS="same_real_lora,same_real_global,same_real_spatial" \
  "${SWEEP}" --sweep "${CFG}" --manifest "${MANIFEST}" --gpus 0-15 --jobs-per-gpu 2 --resume

CSC_PILOT_LR=1e-3 CSC_PILOT_TAG_SUFFIX="_10k_warm_frozen" \
  CSC_PILOT_WARMSTART_ROOT="runs/pilot_study/all_per_image_zscore_10k_lr1e-3" \
  CSC_PILOT_FREEZE_BACKBONE=1 CSC_PILOT_SEEDS=0,1,2,3,4 \
  CSC_PILOT_BACKBONES="${BACKBONES_10}" CSC_PILOT_ARMS="same_real_lora,same_real_global,same_real_spatial" \
  "${SWEEP}" --sweep "${CFG}" --manifest "${MANIFEST}" --gpus 0-15 --jobs-per-gpu 2 --resume

"${PY}" scripts/verify_10k_convergence.py
"${PY}" scripts/plot_hero_master_grid.py

echo "=== [Wave 6] 10k-step Conditioning Mechanism & Stage Ablations at lr=1e-3 ==="
CSC_PILOT_LR=1e-3 CSC_PILOT_TAG_SUFFIX="_10k_lr1e-3" CSC_PILOT_SEEDS=0,1,2,3,4 \
  CSC_PILOT_BACKBONES="${BACKBONES_10}" \
  CSC_PILOT_ARMS="same_cn2_global,same_cn2_spatial,same_real_lora,same_real_bn_adapt,same_real_global_first,same_real_global_mid,same_real_global_last" \
  "${SWEEP}" --sweep "${CFG}" --manifest "${MANIFEST}" --gpus 0-15 --jobs-per-gpu 2 --resume

CSC_PILOT_LR=1e-3 CSC_PILOT_TAG_SUFFIX="_10k_lr1e-3" CSC_PILOT_SEEDS=0,1,2,3,4 \
  CSC_PILOT_BACKBONES="vit" CSC_PILOT_ARMS="same_real_xattn_rope,same_real_token_concat,same_cn2_xattn_rope" \
  "${SWEEP}" --sweep "${CFG}" --manifest "${MANIFEST}" --gpus 0-15 --jobs-per-gpu 2 --resume

echo "=== [Wave 7] 10k-step Variable-K (K in 1..4) Sweep ==="
CSC_PILOT_LR=1e-3 CSC_PILOT_TAG_SUFFIX="_10k_k_uniform" CSC_PILOT_K_TRAIN="uniform" \
  CSC_PILOT_SEEDS=0,1,2,3,4 CSC_PILOT_BACKBONES="${BACKBONES_10}" \
  CSC_PILOT_ARMS="same_real_global,same_real_spatial,same_real_lora" \
  "${SWEEP}" --sweep "${CFG}" --manifest "${MANIFEST}" --gpus 0-15 --jobs-per-gpu 2 --resume

for k in 1 2 3 4; do
  "${SWEEP_EVAL}" --root runs/pilot_study/all_per_image_zscore_10k_k_uniform \
    --manifest "${MANIFEST}" --checkpoint best --eval-name "best_k${k}" --k-eval "${k}" --gpus 0-15
done

"${PY}" scripts/verify_10k_convergence.py
"${PY}" scripts/plot_hero_master_grid.py
echo "=== ALL 10K SWEEPS COMPLETED ==="

