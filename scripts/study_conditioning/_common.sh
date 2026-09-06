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
#   PACKS           pack root, or empty to read shards   (default data/packs/pairs)
#   PACK_WORKERS    processes to pack with               (default one per core)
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
PACKS="${PACKS-data/packs/pairs}"
PACK_WORKERS="${PACK_WORKERS:-}"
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

# The registered dataset name for one split, read from the data config rather than guessed from
# its filename.  The two coincide for `small256` and `smoke64` and do not for `study500`, whose
# splits are registered as `lg15/res500_bin1/<split>/all_cn2`.
dataset_name() {
    "${PYTHON}" - "${DATA_CONFIG}" "$1" <<'DATASET_NAME_PY'
import sys
from pathlib import Path

from csc.configs.loader import load_module

config = load_module(Path("configs/data") / f"{sys.argv[1]}.py").get_config()
name = config.dataset if sys.argv[2] == "train" else config.val_dataset
if not name:
    raise SystemExit(f"{sys.argv[1]} has no {sys.argv[2]} dataset")
print(name)
DATASET_NAME_PY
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

# Pack the training and validation splits at one resolution, once, before sixteen runs read them.
#
# Sixteen runs read the training split sixteen times.  Coarsening a 500px frame on load costs about
# 0.8 ms per sample against 0.001 ms to read one already stored at the target resolution, so at the
# study grid this is the difference between a GPU-bound sweep and a loader-bound one.  Set PACKS=
# to skip it and read the shards.
pack_cell() {
    local resolution="$1"
    [[ -z "${PACKS}" ]] && return 0

    # Packs are named for the resolution they hold, so the native cell resolves to a number.
    local cell="${resolution}"
    [[ "${cell}" == "native" ]] && cell="$(native_resolution)"
    for split in train val; do
        local out="${PACKS}/${cell}/${split}"
        if [[ -f "${out}/header.json" ]]; then
            echo "--- ${out} exists, skipping"
            continue
        fi
        local args=(--manifest "${MANIFEST}"
                    --dataset "$(dataset_name "${split}")"
                    --register "configs/data/${DATA_CONFIG}.py"
                    --out "${out}")
        args+=(--resolution "${cell}")
        [[ -n "${PACK_WORKERS}" ]] && args+=(--workers "${PACK_WORKERS}")
        "${PYTHON}" scripts/pack_memmap.py "${args[@]}"
    done
}

# One cell: sixteen runs (eight pairs) at one resolution, then evaluation of each.
#
# `--resume` is not optional in practice.  Sixteen runs outlive a login session, and the sweep
# state is keyed on the resolved config hash, so re-invoking after an interruption re-runs the
# cells that did not finish and skips the ones that did.
run_cell() {
    local resolution="$1"
    local scope="${2:-same_cn2}"

    pack_cell "${resolution}"

    export CSC_PAIRS_RESOLUTION="${resolution}"
    export CSC_PAIRS_DATA="${DATA_CONFIG}"
    export CSC_PAIRS_SEEDS="${SEEDS}"
    export CSC_PAIRS_STEPS="${STEPS}"
    export CSC_PAIRS_SCOPE="${scope}"
    export CSC_PAIRS_PACKS="${PACKS}"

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
