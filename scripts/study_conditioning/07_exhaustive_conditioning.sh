# ==============================================================================
# Exhaustive Conditioning Study across 8 Backbones and all Conditioning Variants
# ==============================================================================
#
# SCIENTIFIC OBJECTIVE:
#   Rigorous empirical test of the core hypothesis:
#   "Giving a receiver a handful of reference measurements taken through the same
#    turbulence strength significantly boosts communication signal classification."
#
#   This sweep expands beyond single-technique pairs (FiLM/AdaLN-Zero) to systematically
#   compare EVERY conditioning mechanism, encoder variant, loss ablation, and control
#   present in the codebase across 8 distinct architectural paradigms.
#
# EXPERIMENTAL ARMS & VARIANTS (59 configurations per seed, 118 total runs):
#   1. Unconditional Baselines ("plain"):
#      - Pure backbone classification without reference conditioning (mechanism="none").
#   2. Upper Bound Ceiling ("oracle_cn2"):
#      - Feeds the exact ground-truth physical turbulence strength Cn2 as an embedded
#        vector directly to the modulation layers, establishing the theoretical limit
#        of turbulence-aware performance.
#   3. Core Modulation Mechanisms:
#      - FiLM (Feature-wise Linear Modulation): per-channel scale and shift across all stages.
#      - Late FiLM (film_late): modulation restricted to the final stage to prevent capacity
#        overfitting in deep ConvNets (ResNet, ConvNeXt).
#      - AdaLN / AdaLN-Zero: adaptive layer normalization in Transformer blocks. AdaLN-Zero
#        initializes modulation to zero, ensuring exact mathematical identity at step 0.
#      - Cross-Attention (xattn): multi-head cross-attention over reference token sets.
#      - Resampled Token Concatenation (token_concat_resampled): Perceiver-style fixed reference
#        tokens concatenated directly into the transformer sequence.
#      - Hypernetwork LoRA (hypernet_lora): reference-conditioned low-rank adapter matrices
#        evaluated at ranks 4, 8, and 16 to evaluate capacity constraints.
#      - Channel Concatenation (channel_concat): early spatial stacking of reference frames.
#      - Batch-Norm Adaptation (bn_adapt): unconditional test-time/train-time BN statistics.
#   4. Reference Representation & Loss Ablations:
#      - Pooling: Permutation-invariant cnn_deepsets vs simple cnn_mean spatial-mean pooling.
#      - Auxiliary Loss: Multi-task target-normalized log10(Cn2) regression head (aux_cn2_weight=0.05).
#      - Initialization: Exact identity start (init_scale=0.0) vs small gradient bypass (init_scale=0.01).
#   5. Rigorous Empirical Controls:
#      - Scope Control ("global_ctrl"): references sampled uniformly across all turbulence levels,
#        testing whether gains come specifically from channel-matched physics rather than extra data.
#      - Scrambled Reference Null Test: test-time evaluation with reference realizations randomly shuffled.
#
# ARCHITECTURES EVALUATED (8 Backbones):
#   - Standard ConvNet (cnn)
#   - Physics-Informed (modal_projection)
#   - Efficient ConvNet (shufflenet - ShuffleNet-V2)
#   - MLP-Only (mixer - MLP-Mixer)
#   - Residual ConvNet (resnet - ResNet-18-GN)
#   - Modern ConvNet (convnext - ConvNeXt)
#   - Vision Transformer (vit - ViT)
#   - Hierarchical Transformer (swin - Swin)
#
# RESOURCE & QUEUE MANAGEMENT:
#   - Training: Queued across 16 GPUs using SQLite state tracking (runs/exhaustive/sweep.db).
#     Allocates 1 job per GPU (mem_fraction=0.90) for maximum memory stability.
#   - Evaluation: Automatically launched via csc.launch.sweep_eval across the 16 GPUs
#     with 4 jobs per GPU (64 parallel evaluation slots, mem_fraction=0.15), scoring all
#     test sets (per-Cn2 and shuffled reference controls) in minutes.
#   - Resumable: Re-running this script resumes uncompleted cells safely without re-training
#     completed models.
#
# USAGE:
#   # Run full 118-run sweep across all 16 GPUs on node turbulence:
#   GPUS=0-15 SEEDS=0,1 scripts/study_conditioning/07_exhaustive_conditioning.sh
#
#   # Run subset of GPUs or single seed:
#   GPUS=0-7 SEEDS=0 scripts/study_conditioning/07_exhaustive_conditioning.sh
#
# ENVIRONMENT VARIABLES:
#   GPUS                GPU device list, e.g. "0-15" or "0,1,2,3"   (default: 0-15)
#   SEEDS               Comma-separated seeds, e.g. "0,1"           (default: 0,1)
#   WORKDIR             Directory where run artifacts are stored    (default: runs/exhaustive)
#   DATA_CONFIG         Data configuration stem in configs/data/    (default: study500)
#   DATA_DIR            Source dataset directory containing shards  (default: data/v2/study)
#   STEPS               Optimization steps per training run         (default: 10000)
#   JOBS_PER_GPU        Concurrent training jobs per GPU card       (default: 1)
#   JOBS_PER_GPU_EVAL   Concurrent evaluation jobs per GPU card     (default: 4)
#   PACKS               Path to coarsened memory-mapped packs       (default: data/packs/pairs)
#   PYTHON              Python interpreter path                     (default: /home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python)
# ==============================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."

export SWEEP="configs/sweeps/exhaustive_conditioning.py"
export WORKDIR="${WORKDIR:-runs/exhaustive}"
export SEEDS="${SEEDS:-0,1}"
export CSC_EXHAUSTIVE_SEEDS="${SEEDS}"
export DATA_CONFIG="${DATA_CONFIG:-study500}"
export DATA_DIR="${DATA_DIR:-data/v2/study}"
export GPUS="${GPUS:-0-15}"
export PYTHON="${PYTHON:-/home/lzepedanunez_google_com/anaconda3/envs/jax/bin/python}"
export JOBS_PER_GPU_EVAL="${JOBS_PER_GPU_EVAL:-4}"

source scripts/study_conditioning/_common.sh
export SWEEP="configs/sweeps/exhaustive_conditioning.py"

ensure_manifest

TARGET_RES="${CSC_EXHAUSTIVE_RESOLUTION:-$(coarse_target 3)}"
export CSC_EXHAUSTIVE_RESOLUTION="${TARGET_RES}"
export CSC_EXHAUSTIVE_DATA="${DATA_CONFIG}"
export CSC_EXHAUSTIVE_STEPS="${STEPS:-10000}"
export CSC_EXHAUSTIVE_PACKS="${PACKS}"

echo "================================================================================"
echo " Starting Exhaustive Conditioning Study"
echo " Resolution : ${TARGET_RES} px"
echo " Seeds      : ${SEEDS}"
echo " Steps      : ${CSC_EXHAUSTIVE_STEPS}"
echo " GPUs       : ${GPUS}"
echo " Workdir    : ${WORKDIR}"
echo "================================================================================"

# Pack cell if needed
pack_cell "${TARGET_RES}"

echo "=== Launching training sweep across GPUs ${GPUS}..."
"${PYTHON}" -m csc.launch.sweep \
    --sweep "${SWEEP}" \
    --manifest "${MANIFEST}" \
    --workdir "${WORKDIR}" \
    --gpus "${GPUS}" \
    --jobs-per-gpu "${JOBS_PER_GPU:-1}" \
    --python "${PYTHON}" \
    --resume

echo "=== Training sweep completed. Launching parallel evaluation queue across GPUs ${GPUS}..."
evaluate_new_runs

echo "================================================================================"
echo " Exhaustive Conditioning Study Completed Successfully!"
echo " Runs recorded in ${WORKDIR}"
echo "================================================================================"

