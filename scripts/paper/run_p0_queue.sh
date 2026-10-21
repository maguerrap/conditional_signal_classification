#!/usr/bin/env bash
# Master Priority-P0 experiment runner for `docs/PAPER_EXPERIMENTS_PLAN.md`.
# Runs E1 -> E5 -> E2a -> E2b -> E2c -> E3 -> E4 sequentially on 16 GPUs,
# generating tables/figures and committing after each finished block.
set -euo pipefail

cd /home/lzepedanunez_google_com/conditional_signal_classification
PY=/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python
SWEEP=/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/csc-sweep
EVAL=/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/csc-eval
CFG=configs/sweeps/pilot_hypothesis.py
MANIFEST=data/v2/study50_pilots/manifest.json
export CSC_PILOT_STEPS=10000 CSC_PILOT_WARMUP=500 CSC_PILOT_SEEDS=0,1,2,3,4
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
BB10=cnn,resnet,fno,convnext,shufflenet,mixer,vit,swin,funnel_vit,vmamba
BB4=resnet,vit,fno,vmamba

run_best_lr () {  # $1=arm  $2=tag-suffix
  for bb in ${BB10//,/ }; do
    lr=$($PY -c "import json;d=json.load(open('optics_letters/figures/hero/hero_data.json'));print(d['$bb/$1']['lr'])")
    CSC_PILOT_LR=$lr CSC_PILOT_TAG_SUFFIX="${2}" CSC_PILOT_BACKBONES=$bb CSC_PILOT_ARMS=$1 \
      $SWEEP --sweep $CFG --manifest $MANIFEST --gpus 0-15 --jobs-per-gpu 2 --resume
  done
}

echo "=== [E1] Wave 5 Mechanism & Stage Ablations (lr=1e-3) ==="
CSC_PILOT_LR=1e-3 CSC_PILOT_TAG_SUFFIX=_10k_lr1e-3 CSC_PILOT_BACKBONES=$BB10 \
CSC_PILOT_ARMS=same_cn2_global,same_cn2_spatial,same_real_lora,same_real_bn_adapt,same_real_global_first,same_real_global_mid,same_real_global_last \
  $SWEEP --sweep $CFG --manifest $MANIFEST --gpus 0-15 --jobs-per-gpu 2 --resume
CSC_PILOT_LR=1e-3 CSC_PILOT_TAG_SUFFIX=_10k_lr1e-3 CSC_PILOT_BACKBONES=vit \
CSC_PILOT_ARMS=same_real_xattn_rope,same_real_token_concat,same_cn2_xattn_rope \
  $SWEEP --sweep $CFG --manifest $MANIFEST --gpus 0-15 --jobs-per-gpu 2 --resume
JAX_PLATFORMS=cpu $PY scripts/paper/plot_mechanisms.py

echo "=== [E5] Shuffled-Pilot Null Test (eval only on 100 best-LR checkpoints) ==="
$PY scripts/paper/table_null.py --run-eval --gpus 0-15 --jobs-per-gpu 2

echo "=== [E2a] Fixed-K Models (K in 1, 2, 3 at validation-best LR, 300 runs) ==="
for K in 1 2 3; do
  export CSC_PILOT_K_MAX=$K CSC_PILOT_K_TRAIN=fixed
  run_best_lr same_real_spatial _10k_kfix${K}
  run_best_lr same_real_global  _10k_kfix${K}
done
unset CSC_PILOT_K_MAX CSC_PILOT_K_TRAIN

echo "=== [E2b] Variable-K Models (k_train=uniform, 100 runs + K=0..4 eval) ==="
export CSC_PILOT_K_TRAIN=uniform
run_best_lr same_real_spatial _10k_kuni
run_best_lr same_real_global  _10k_kuni
unset CSC_PILOT_K_TRAIN
for K in 0 1 2 3 4; do
  $PY scripts/paper/eval_many.py --name best_k${K} --k ${K} --gpus 0-15 --jobs-per-gpu 2 \
    --runs "runs/pilot_study/all_per_image_zscore_10k_kuni/*/*/seed*/*"
done

echo "=== [E2c] Single-Pilot Identity (K=1 per pilot p in 0..3 on resnet,vit,fno,vmamba, 160 runs) ==="
for P in 0 1 2 3; do
  export CSC_PILOT_K_MAX=1 CSC_PILOT_K_TRAIN=fixed CSC_PILOT_SUBSET=$P
  for arm in same_real_spatial same_real_global; do
    for bb in ${BB4//,/ }; do
      lr=$($PY -c "import json;d=json.load(open('optics_letters/figures/hero/hero_data.json'));print(d['$bb/$arm']['lr'])")
      CSC_PILOT_LR=$lr CSC_PILOT_TAG_SUFFIX="_10k_k1_p${P}" CSC_PILOT_BACKBONES=$bb CSC_PILOT_ARMS=$arm \
        $SWEEP --sweep $CFG --manifest $MANIFEST --gpus 0-15 --jobs-per-gpu 2 --resume
    done
  done
done
unset CSC_PILOT_K_MAX CSC_PILOT_K_TRAIN CSC_PILOT_SUBSET
JAX_PLATFORMS=cpu $PY scripts/paper/plot_k_scaling.py --min-seeds 5

echo "=== [E3] Extrapolation to Unseen Strong Turbulence (250 runs at lr=1e-3 + best-LR) ==="
CSC_PILOT_SCENARIO=extrap CSC_PILOT_LR=1e-3 CSC_PILOT_TAG_SUFFIX=_10k_lr1e-3 CSC_PILOT_BACKBONES=$BB10 \
CSC_PILOT_ARMS=plain,same_cn2_global,same_cn2_spatial,same_real_global,same_real_spatial \
  $SWEEP --sweep $CFG --manifest $MANIFEST --gpus 0-15 --jobs-per-gpu 2 --resume
export CSC_PILOT_SCENARIO=extrap
run_best_lr plain _10k_bestlr
run_best_lr same_real_spatial _10k_bestlr
unset CSC_PILOT_SCENARIO
JAX_PLATFORMS=cpu $PY scripts/paper/plot_extrap.py

echo "=== [E4] 20k-Step Plain Control (100 runs: lr=1e-3 and best-LR) ==="
export CSC_PILOT_STEPS=20000 CSC_PILOT_WARMUP=1000
CSC_PILOT_LR=1e-3 CSC_PILOT_TAG_SUFFIX=_20k_lr1e-3 CSC_PILOT_BACKBONES=$BB10 CSC_PILOT_ARMS=plain \
  $SWEEP --sweep $CFG --manifest $MANIFEST --gpus 0-15 --jobs-per-gpu 2 --resume
run_best_lr plain _20k_bestlr
export CSC_PILOT_STEPS=10000 CSC_PILOT_WARMUP=500
JAX_PLATFORMS=cpu $PY scripts/paper/table_warmstart.py

