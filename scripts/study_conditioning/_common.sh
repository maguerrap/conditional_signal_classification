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
#   STEPS           optimisation steps per run          (default 10000)
#   SEEDS           comma-separated                     (default 0)
#   SCENARIO        all | extrap | interp                (default all)
#   PACKS           pack root, or empty to read shards   (default data/packs/pairs)
#   PACK_WORKERS    processes to pack with               (default one per core)
#   PYTHON          interpreter                         (default python)
set -euo pipefail

PYTHON="${PYTHON:-python}"
DATA_DIR="${DATA_DIR:-data/v2/small}"
DATA_CONFIG="${DATA_CONFIG:-study500}"
WORKDIR="${WORKDIR:-runs/pairs}"
GPUS="${GPUS:-0}"
JOBS_PER_GPU="${JOBS_PER_GPU:-1}"
STEPS="${STEPS:-10000}"
SEEDS="${SEEDS:-0}"
PACKS="${PACKS-data/packs/pairs}"
SCENARIO="${SCENARIO:-all}"
PACK_WORKERS="${PACK_WORKERS:-}"
MANIFEST="${MANIFEST:-${DATA_DIR}/manifest.json}"
SWEEP="${SWEEP:-configs/sweeps/pairs.py}"

# The manifest is rebuilt rather than trusted: it is cheap, it re-checks that no two splits share
# a turbulence realization, and a stale one that silently omits a shard is hard to notice.
ensure_manifest() {
    if [[ ! -d "${DATA_DIR}" ]]; then
        echo "no dataset at ${DATA_DIR} -- run scripts/generate_dataset.sh first" >&2
        exit 1
    fi
    "${PYTHON}" - "${DATA_DIR}" "${MANIFEST}" <<'PYEOF'
import sys
from pathlib import Path
from csc.data.manifest import DatasetManifest, build_manifest, check_seed_disjointness

root, out = sys.argv[1], sys.argv[2]
if Path(out).exists():
    manifest = DatasetManifest.load(out)
    check_seed_disjointness(manifest.shards)
    levels = sorted({s.cn2 for s in manifest.shards})
    print(f"    Loaded existing verified manifest {out}: {len(manifest.shards)} shards, {len(levels)} turbulence levels")
else:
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

# Pack every view the cell will read, once, before sixteen runs read them.
#
# What to pack is asked of the sweep itself rather than derived here: a cell trains on one view,
# validates on another and is scored on a dozen more -- one per Cn2 level, which is the result --
# and a driver that reconstructed that list would be a third place for it to drift.  Set PACKS= to
# skip packing and read the shards.
pack_cell() {
    [[ -z "${PACKS}" ]] && return 0

    local views
    views=$("${PYTHON}" - <<'PACK_VIEWS_PY'
from csc.configs.loader import load_sweep

wanted: dict[str, str] = {}
for config in load_sweep("configs/sweeps/pairs.py"):
  data = config.data
  wanted[data.dataset] = data.memmap_dir or ""
  if data.val_dataset:
    wanted[data.val_dataset] = data.val_memmap_dir or ""
  for name in config.eval.datasets:
    wanted.setdefault(name, "")
for name in wanted:
  print(name)
PACK_VIEWS_PY
) || return 1

    local resolution="${CSC_PAIRS_RESOLUTION}"
    [[ "${resolution}" == "native" ]] && resolution="$(native_resolution)"

    local view
    while IFS= read -r view; do
        [[ -z "${view}" ]] && continue
        local out="${PACKS}/${resolution}/${view//\//_}"
        if [[ -f "${out}/header.json" ]]; then
            echo "--- ${out} exists, skipping"
            continue
        fi
        local args=(--manifest "${MANIFEST}"
                    --dataset "${view}"
                    --register "configs/data/${DATA_CONFIG}.py"
                    --resolution "${resolution}"
                    --pack-root "${PACKS}")
        [[ -n "${PACK_WORKERS}" ]] && args+=(--workers "${PACK_WORKERS}")
        "${PYTHON}" scripts/pack_memmap.py "${args[@]}"
    done <<< "${views}"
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
    export CSC_PAIRS_SCENARIO="${SCENARIO}"
    export CSC_PAIRS_PACKS="${PACKS}"

    pack_cell

    echo "=== ${resolution} px, scenario=${SCENARIO}, scope=${scope}: $("${PYTHON}" -c "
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
    "${PYTHON}" -m csc.launch.sweep_eval \
        --workdir "${WORKDIR}" \
        --manifest "${MANIFEST}" \
        --register "configs/data/${DATA_CONFIG}.py" \
        --gpus "${GPUS}" \
        --jobs-per-gpu "${JOBS_PER_GPU_EVAL:-4}" \
        --python "${PYTHON}" \
        --checkpoint best
}
