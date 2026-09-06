#!/usr/bin/env bash
#
# Generate a complete v2 dataset: one HDF5 shard per (split, Cn2).
#
# Shards are separate files on purpose -- the loader mixes turbulence levels by choosing files, so
# a new level can be added without regenerating anything, and one crash costs one shard rather than
# the whole run.
#
# Usage:
#   scripts/generate_dataset.sh [preset] [train] [val] [test] [outdir]
#
#   scripts/generate_dataset.sh smoke   4  2  2         # seconds, for checking the plumbing
#   scripts/generate_dataset.sh medium 40 10 10         # minutes on a CPU, hours for the full grid
#   GPUS=0-15 scripts/generate_dataset.sh study 200 50 50   # the real thing, across a whole node
#
# Set GPUS to generate in parallel.  Shards are independent -- separate solves writing separate
# files -- so the only shared state is the seed layout, and that is decided up front rather than
# negotiated between workers.  The scheduler is the same one that runs a training sweep, so the
# concurrency bound and the per-job device assignment behave identically.
#
# Without GPUS the shards are generated one at a time, and the seed layout comes from
# `csc-generate --print-plan` rather than being recomputed here.  Blocks are a cumulative sum over
# shards of differing size, and duplicating that arithmetic in bash is exactly how two splits end
# up sharing a turbulence realization.
set -euo pipefail

PRESET="${1:-smoke}"
N_TRAIN="${2:-4}"
N_VAL="${3:-2}"
N_TEST="${4:-2}"
OUTDIR="${5:-data/v2/${PRESET}}"

# The turbulence grid.  Override by exporting CN2_GRID before calling.
CN2_GRID="${CN2_GRID:-4.4e-10 1.4e-09 4.4e-09 1.4e-08 4.4e-08 8.0e-08}"

PYTHON="${PYTHON:-python}"

echo "=== generating '${PRESET}' into ${OUTDIR}"
echo "    realizations: train=${N_TRAIN} val=${N_VAL} test=${N_TEST}"
echo "    cn2 grid:     ${CN2_GRID}"
mkdir -p "${OUTDIR}"

# Parallel path: one process per shard, scheduled across the devices.  It resumes on its own --
# a shard that exists is finished, because each is a separate file.
if [[ -n "${GPUS:-}" ]]; then
    "${PYTHON}" -m csc.launch.generate --all \
        --out-dir "${OUTDIR}" \
        --preset "${PRESET}" \
        --train "${N_TRAIN}" --val "${N_VAL}" --test "${N_TEST}" \
        --cn2-grid ${CN2_GRID} \
        --gpus "${GPUS}" \
        --jobs-per-gpu "${JOBS_PER_GPU:-1}"
    echo
    echo "=== done. ${OUTDIR} contains:"
    find "${OUTDIR}" -name '*.h5' | sort | sed 's/^/    /'
    exit 0
fi

PLAN=$("${PYTHON}" -m csc.launch.generate --print-plan \
    --preset "${PRESET}" \
    --train "${N_TRAIN}" --val "${N_VAL}" --test "${N_TEST}" \
    --cn2-grid ${CN2_GRID})

echo "${PLAN}" > "${OUTDIR}/plan.tsv"

# Skip the header, then one shard per line.
echo "${PLAN}" | tail -n +2 | while IFS=$'\t' read -r index split cn2 realizations seed_start; do
    out="${OUTDIR}/${split}/csc-v2_cn2-${cn2}_${split}.h5"
    if [[ -f "${out}" ]]; then
        echo "--- shard ${index}: ${out} exists, skipping"
        continue
    fi
    echo "--- shard ${index}: ${split} cn2=${cn2}"
    "${PYTHON}" -m csc.launch.generate \
        --out "${out}" \
        --preset "${PRESET}" \
        --split "${split}" \
        --cn2 "${cn2}" \
        --realizations "${realizations}" \
        --seed-start "${seed_start}"
done

echo
echo "=== done. ${OUTDIR} contains:"
find "${OUTDIR}" -name '*.h5' | sort | sed 's/^/    /'
