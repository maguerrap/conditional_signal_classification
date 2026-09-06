#!/usr/bin/env bash
#
# Shared setup for the conditioning study.  Sourced, never run.
#
# Every knob is an environment variable with a default, so the numbered scripts stay readable and
# a different dataset or a bigger node needs no edits:
#
#   DATA_DIR        where the shards live               (default data/v2/small)
#   DATA_CONFIG     the matching configs/data/ stem     (default small256)
#   WORKDIR         where runs are written              (default runs/pairs)
#   GPUS            devices, '0-7' or '0,1'            (default 0)
#   JOBS_PER_GPU    co-tenants per card                 (default 1)
#   STEPS           optimisation steps per run          (default 3000)
#   SEEDS           comma-separated                     (default 0)
#   PYTHON          interpreter                         (default python)
set -euo pipefail

PYTHON="${PYTHON:-python}"
DATA_DIR="${DATA_DIR:-data/v2/small}"
DATA_CONFIG="${DATA_CONFIG:-small256}"
WORKDIR="${WORKDIR:-runs/pairs}"
GPUS="${GPUS:-0}"
JOBS_PER_GPU="${JOBS_PER_GPU:-1}"
STEPS="${STEPS:-3000}"
SEEDS="${SEEDS:-0}"
MANIFEST="${DATA_DIR}/manifest.json"
SWEEP="configs/sweeps/pairs.py"

# The manifest is rebuilt rather than trusted: it is cheap, it re-checks that no two splits share
# a turbulence realization, and a stale one that silently omits a shard is hard to notice.
ensure_manifest() {
    if [[ ! -d "${DATA_DIR}" ]]; then
        echo "no dataset at ${DATA_DIR} -- run scripts/generate_dataset.sh first" >&2
        exit 1
    fi
    "${PYTHON}" - "${DATA_DIR}" "${MANIFEST}" <<'PYEOF'
import sys
from csc.data.manifest import build_manifest

root, out = sys.argv[1], sys.argv[2]
manifest = build_manifest(root, require_seed_ranges=True)
manifest.save(out)
levels = sorted({s.cn2 for s in manifest.shards})
print(f"    {len(manifest.shards)} shards, {len(levels)} turbulence levels, seeds verified disjoint")
PYEOF
}

# The dataset's own resolution, and the divisors a coarsened cell may use.  Read from the data
# config rather than hard-coded, so a 500px study dataset gets 250/100/50 where a 256px one gets
# 128/64/32.  Area-averaging needs an integral ratio, so a non-divisor is refused up front.
native_resolution() {
    "${PYTHON}" - "${DATA_CONFIG}" <<'PYEOF'
import sys
from pathlib import Path
from csc.configs.loader import load_module

module = load_module(Path("configs/data") / f"{sys.argv[1]}.py")
print(module.get_config().array_resolution)
PYEOF
}

# The n-th coarsening step: the largest divisor at or below native / 2**n.
coarse_target() {
    "${PYTHON}" - "$(native_resolution)" "$1" <<'PYEOF'
import sys

native, step = int(sys.argv[1]), int(sys.argv[2])
ceiling = native // (2**step)
print(max(d for d in range(1, ceiling + 1) if native % d == 0))
PYEOF
}

# One cell: sixteen runs (eight pairs) at one resolution, then evaluation of each.
#
# `--resume` is not optional in practice.  Sixteen runs outlive a login session, and the sweep
# state is keyed on the resolved config hash, so re-invoking after an interruption re-runs the
# cells that did not finish and skips the ones that did.
run_cell() {
    local resolution="$1"
    local scope="${2:-same_cn2}"

    export CSC_PAIRS_RESOLUTION="${resolution}"
    export CSC_PAIRS_DATA="${DATA_CONFIG}"
    export CSC_PAIRS_SEEDS="${SEEDS}"
    export CSC_PAIRS_STEPS="${STEPS}"
    export CSC_PAIRS_SCOPE="${scope}"

    echo "=== ${resolution} px, scope=${scope}: $("${PYTHON}" -c "
from csc.configs.loader import load_sweep
print(len(load_sweep('${SWEEP}')))
") runs on GPUs ${GPUS}"

    "${PYTHON}" -m csc.launch.sweep \
        --sweep "${SWEEP}" \
        --manifest "${MANIFEST}" \
        --workdir "${WORKDIR}" \
        --gpus "${GPUS}" \
        --jobs-per-gpu "${JOBS_PER_GPU}" \
        --resume

    evaluate_new_runs
}

# `csc-sweep` trains; it does not evaluate.  (`EvalConfig.run_after_training` exists but nothing
# reads it -- see the note in scripts/study_conditioning/README.md.)  Scoring here rather than in
# the report keeps the expensive part on the node that has the GPUs.
evaluate_new_runs() {
    local run
    while IFS= read -r run; do
        if [[ -f "${run}/eval/best/results.h5" ]]; then
            continue
        fi
        echo "--- evaluating ${run}"
        "${PYTHON}" -m csc.launch.eval \
            --run "${run}" \
            --manifest "${MANIFEST}" \
            --register "configs/data/${DATA_CONFIG}.py" \
            --checkpoint best \
            --quiet
    done < <(find "${WORKDIR}" -name STATUS -exec dirname {} \; | sort)
}
