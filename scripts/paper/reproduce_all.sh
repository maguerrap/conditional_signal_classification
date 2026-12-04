#!/usr/bin/env bash
# End-to-end reproduction driver for "Conditional Classification of Structured Light
# Propagating in Turbulent Media" (all 195 uniform 1000x1000x200 shards, 2,275 training runs,
# post-hoc evaluations, figures, tables, diagnostics, and arXiv PDF/tarball).
#
# Usage:
#   GPUS=0-15 JOBS_PER_GPU=3 scripts/paper/reproduce_all.sh
#   STAGES=data GPUS=0-7 scripts/paper/reproduce_all.sh
#   STAGES=figures scripts/paper/reproduce_all.sh
#
# Environment variables:
#   STAGES        Comma-separated subset of:
#                   data,lrsweep,core,appendix,rho,evals,figures,audit
#                 (default: all)
#   GPUS          GPU range or list for csc-sweep / generators (default: 0-7)
#   JOBS_PER_GPU  Concurrent training jobs per GPU (default: 2)
#   PYTHON        Python interpreter with csc + JAX installed (default: python)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-python}"
GPUS="${GPUS:-0-7}"
JOBS_PER_GPU="${JOBS_PER_GPU:-2}"
STAGES="${STAGES:-data,lrsweep,core,appendix,rho,evals,figures,audit}"

CFG="configs/sweeps/pilot_hypothesis.py"
MANIFEST="data/v2/study50_pilots_hrmix/manifest.json"
BB4="resnet,vit,fno,vmamba"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

wants() { [[ ",${STAGES}," == *",$1,"* ]]; }

# Expand a GPU spec like "0-3" or "0,2,4" into a comma-separated list for Python helper CLIs.
GPUS_CSV="$("${PYTHON}" - "${GPUS}" <<'PY'
import sys
spec = sys.argv[1]
out = []
for part in spec.split(","):
    if "-" in part:
        lo, hi = (int(x) for x in part.split("-", 1))
        out.extend(str(i) for i in range(lo, hi + 1))
    else:
        out.append(part.strip())
print(",".join(out))
PY
)"

if wants data; then
    echo "=== [Stage 1/8: data] Generate 39 main + 156 partial-coherence 1000x1000x200 shards ==="
    "${PYTHON}" scripts/paper/gen_exact_dataset.py --gpus "${GPUS_CSV}"
    "${PYTHON}" scripts/paper/gen_e7_rho_data.py --gpus "${GPUS_CSV}" --test-only
    CSC_E7_TRAIN_RHOS="0,0.5,0.9" "${PYTHON}" scripts/paper/gen_e7_rho_data.py --gpus "${GPUS_CSV}"
fi

if wants lrsweep; then
    echo "=== [Stage 2/8: lrsweep] 6-LR validation sweep (180 runs) + select best_lrs.json ==="
    CSC_PILOT_MULTI_QUEUE=hrmix_lrsweep_full \
        "${PYTHON}" -m csc.launch.sweep \
        --sweep "${CFG}" --manifest "${MANIFEST}" \
        --gpus "${GPUS}" --jobs-per-gpu "${JOBS_PER_GPU}" --resume
    JAX_PLATFORMS=cpu "${PYTHON}" scripts/paper/select_hrmix_lrs.py --from-lrsweep-only --apply
fi

if wants core; then
    echo "=== [Stage 3/8: core] Core 10-backbone 5-seed benchmark (150 runs) ==="
    CSC_PILOT_MULTI_QUEUE=hrmix_core_all \
        "${PYTHON}" -m csc.launch.sweep \
        --sweep "${CFG}" --manifest "${MANIFEST}" \
        --gpus "${GPUS}" --jobs-per-gpu "${JOBS_PER_GPU}" --resume
fi

if wants appendix; then
    echo "=== [Stage 4/8: appendix] All appendix sweeps (1,825 runs: warmstart, capacity, K, extrap, token_concat, photons) ==="
    CSC_PILOT_MULTI_QUEUE=hrmix_appendix_all \
        "${PYTHON}" -m csc.launch.sweep \
        --sweep "${CFG}" --manifest "${MANIFEST}" \
        --gpus "${GPUS}" --jobs-per-gpu "${JOBS_PER_GPU}" --resume
fi

if wants rho; then
    echo "=== [Stage 5/8: rho] Retrained partial-coherence sweeps for rho in {0, 0.5, 0.9} (120 runs) ==="
    for RHO in 0 0.5 0.9; do
        CSC_PILOT_STEPS=10000 CSC_PILOT_WARMUP=500 CSC_PILOT_SEEDS=0,1,2,3,4 \
        CSC_PILOT_SCENARIO=all CSC_PILOT_K_MAX=4 CSC_PILOT_K_TRAIN=fixed CSC_PILOT_LR=best \
        CSC_PILOT_TAG_SUFFIX="_10k_hrmix_rho${RHO}" \
        CSC_PILOT_BACKBONES="${BB4}" CSC_PILOT_ARMS="same_real_spatial,same_real_global" \
            "${PYTHON}" -m csc.launch.sweep \
            --sweep "${CFG}" --manifest "data/v2/study50_pilots_hrmix_rho${RHO}/manifest.json" \
            --gpus "${GPUS}" --jobs-per-gpu "${JOBS_PER_GPU}" --resume
    done
fi

if wants evals; then
    echo "=== [Stage 6/8: evals] Post-hoc evaluations (shuffled null, variable-K, zero-shot rho, clean shot-noise) ==="
    "${PYTHON}" scripts/paper/table_null.py --run-eval --gpus "${GPUS}" --jobs-per-gpu "${JOBS_PER_GPU}"
    for K in 0 1 2 3 4; do
        "${PYTHON}" scripts/paper/eval_many.py \
            --glob "runs/pilot_study/all_per_image_zscore_10k_hrmix_kuni/*/*/seed*/*" \
            --manifest "${MANIFEST}" --gpus "${GPUS}" --jobs-per-gpu "${JOBS_PER_GPU}" \
            --k "${K}" --name "best_k${K}"
    done
    "${PYTHON}" scripts/paper/eval_e7_e8.py --gpus "${GPUS_CSV}" --jobs-per-gpu "${JOBS_PER_GPU}" --mode e7
    "${PYTHON}" scripts/paper/eval_e7_e8.py --gpus "${GPUS_CSV}" --jobs-per-gpu "${JOBS_PER_GPU}" --mode e8_clean
fi

if wants figures; then
    echo "=== [Stage 7/8: figures] Regenerate physics diagnostics, tables, figures, and sync to optics_letters/arxiv/ ==="
    "${PYTHON}" scripts/paper/turbulence_diagnostics.py
    JAX_PLATFORMS=cpu "${PYTHON}" scripts/paper/table_hrmix.py
    JAX_PLATFORMS=cpu "${PYTHON}" scripts/paper/table_null.py
    JAX_PLATFORMS=cpu "${PYTHON}" scripts/paper/table_warmstart.py
    JAX_PLATFORMS=cpu "${PYTHON}" optics_letters/scripts/fig01_pipeline_architecture.py
    JAX_PLATFORMS=cpu "${PYTHON}" optics_letters/scripts/fig02_09_10_hero_and_all_backbones.py
    JAX_PLATFORMS=cpu "${PYTHON}" optics_letters/scripts/fig03_to_07_lg_beams.py
    JAX_PLATFORMS=cpu "${PYTHON}" optics_letters/scripts/fig08_conditioning_diagram.py
    JAX_PLATFORMS=cpu "${PYTHON}" optics_letters/scripts/fig11_confusion.py
    JAX_PLATFORMS=cpu "${PYTHON}" optics_letters/scripts/fig12_warmstart.py
    JAX_PLATFORMS=cpu "${PYTHON}" optics_letters/scripts/fig13_capacity.py
    JAX_PLATFORMS=cpu "${PYTHON}" optics_letters/scripts/fig14_k_scaling.py
    JAX_PLATFORMS=cpu "${PYTHON}" optics_letters/scripts/fig15_extrap.py
    JAX_PLATFORMS=cpu "${PYTHON}" optics_letters/scripts/fig16_token_concat_diagram.py
    JAX_PLATFORMS=cpu "${PYTHON}" optics_letters/scripts/fig17_token_concat.py
    JAX_PLATFORMS=cpu "${PYTHON}" optics_letters/scripts/fig18_rho.py
    JAX_PLATFORMS=cpu "${PYTHON}" optics_letters/scripts/fig19_photons.py

    # Sync paper assets into the clean arXiv directory and strip internal generator comments.
    cp optics_letters/figures/hero/hero_hrmix.pdf optics_letters/arxiv/figures/hero/hero.pdf
    cp optics_letters/figures/supplement/supp_acc_all_hrmix.pdf optics_letters/arxiv/figures/supplement/supp_acc_all.pdf
    cp optics_letters/figures/supplement/supp_xent_all_hrmix.pdf optics_letters/arxiv/figures/supplement/supp_xent_all.pdf
    cp optics_letters/figures/confusion/confusion_shufflenet.pdf optics_letters/arxiv/figures/confusion/confusion_shufflenet.pdf
    cp optics_letters/figures/warmstart/warmstart.pdf optics_letters/arxiv/figures/warmstart/warmstart.pdf
    cp optics_letters/figures/capacity/capacity.pdf optics_letters/arxiv/figures/capacity/capacity.pdf
    cp optics_letters/figures/k_scaling/k_scaling.pdf optics_letters/arxiv/figures/k_scaling/k_scaling.pdf
    cp optics_letters/figures/extrap/extrap.pdf optics_letters/arxiv/figures/extrap/extrap.pdf
    cp optics_letters/figures/token_concat/token_concat.pdf optics_letters/arxiv/figures/token_concat/token_concat.pdf
    cp optics_letters/figures/rho/rho_coherence.pdf optics_letters/arxiv/figures/rho/rho_coherence.pdf
    cp optics_letters/figures/photons/photon_budget.pdf optics_letters/arxiv/figures/photons/photon_budget.pdf
    cp optics_letters/figures/diagrams/conditioning.pdf optics_letters/arxiv/figures/diagrams/conditioning.pdf
    cp optics_letters/figures/diagrams/token_concat_diagram.pdf optics_letters/arxiv/figures/diagrams/token_concat_diagram.pdf
    cp optics_letters/figures/diagrams/pipeline_architecture.png optics_letters/arxiv/figures/pipeline_architecture.png

    cp optics_letters/figures/tables/table_hrmix.tex optics_letters/arxiv/figures/tables/table_main.tex
    for tbl in table_capacity table_null table_photons table_rho table_token_concat table_warmstart; do
        cp "optics_letters/figures/tables/${tbl}.tex" "optics_letters/arxiv/figures/tables/${tbl}.tex"
    done
    "${PYTHON}" - <<'PY'
from pathlib import Path
for p in sorted(Path("optics_letters/arxiv/figures/tables").glob("*.tex")):
    lines = [ln for ln in p.read_text().splitlines() if not ln.lstrip().startswith("%")]
    p.write_text("\n".join(lines) + "\n")
PY
fi

if wants audit; then
    echo "=== [Stage 8/8: audit] Verify HDF5 consistency across all runs ==="
    JAX_PLATFORMS=cpu "${PYTHON}" scripts/paper/audit_accuracy.py
fi

echo "=== Done (${STAGES}) ==="
