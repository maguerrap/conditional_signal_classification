#!/usr/bin/env bash
#
# Train configs/experiments/study_cnn.py end to end: generate, verify, pack, train, evaluate.
#
# Each stage checks what the previous one produced, so a mistake stops here rather than surfacing
# as a slow or wrong run hours later.  Every stage is skippable and resumable -- re-running does
# the work that is missing and nothing else.
#
# Usage:
#   scripts/run_study.sh [config] [data-dir] [workdir]
#
#   GPUS=0-15 scripts/run_study.sh                                  # the whole thing
#   STAGES=generate GPUS=0-15 scripts/run_study.sh                  # one stage
#   STAGES=pack,train,eval scripts/run_study.sh                     # skip generation
#
# Environment:
#   GPUS          devices for generation, '0-15' or '0,1'   (default 0)
#   STAGES        comma-separated subset of generate,verify,pack,train,eval  (default all)
#   TRAIN/VAL/TEST  realizations per split                  (default 200/50/50)
#   RESOLUTION    what the network receives                 (default 100)
#   PACK_DIR      where the packed observable goes          (default data/packs/study_<res>)
#   PYTHON        interpreter                               (default python)
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${1:-configs/experiments/study_cnn.py}"
DATA_DIR="${2:-data/v2/study}"
WORKDIR="${3:-runs/study}"

PYTHON="${PYTHON:-python}"
GPUS="${GPUS:-0}"
STAGES="${STAGES:-generate,verify,pack,train,eval}"
N_TRAIN="${TRAIN:-200}"
N_VAL="${VAL:-50}"
N_TEST="${TEST:-50}"
RESOLUTION="${RESOLUTION:-100}"
PACK_DIR="${PACK_DIR:-data/packs/study_${RESOLUTION}}"
MANIFEST="${DATA_DIR}/manifest.json"

wants() { [[ ",${STAGES}," == *",$1,"* ]]; }
rule() { printf '\n=== %s\n' "$1"; }

# ---------------------------------------------------------------- 1. generate
if wants generate; then
    rule "generate ${DATA_DIR}"
    "${PYTHON}" -m csc.launch.generate --estimate \
        --preset study --train "${N_TRAIN}" --val "${N_VAL}" --test "${N_TEST}"
    GPUS="${GPUS}" scripts/generate_dataset.sh study "${N_TRAIN}" "${N_VAL}" "${N_TEST}" "${DATA_DIR}"
fi

# ---------------------------------------------------------------- 2. verify
# The manifest is where the invariants are checked, so building it *is* the verification: it
# refuses shards whose splits share turbulence seeds, and it reports any that record no seeds.
if wants verify; then
    rule "verify ${DATA_DIR}"
    "${PYTHON}" - "${DATA_DIR}" "${MANIFEST}" <<'PYEOF'
import sys
from collections import Counter

from csc.cn2 import CN2_GRID
from csc.data.manifest import build_manifest

root, out = sys.argv[1], sys.argv[2]
manifest = build_manifest(root, require_seed_ranges=True)
manifest.save(out)

by_split = Counter(s.split for s in manifest.shards)
levels = sorted({s.cn2 for s in manifest.shards})
samples = sum(s.num_samples for s in manifest.shards)
resolutions = sorted({s.resolution for s in manifest.shards})
pools = sorted({s.sensor_pool for s in manifest.shards})
pilots = sorted({s.n_pilots for s in manifest.shards})

print(f"    shards        {len(manifest.shards)}  {dict(by_split)}")
print(f"    samples       {samples:,}")
print(f"    resolution    {resolutions}  sensor_pool {pools}  pilots {pilots}")
print(f"    cn2 levels    {len(levels)}")
print("    seeds         disjoint across splits (build_manifest refuses otherwise)")

problems = []
if resolutions != [500]:
    problems.append(f"expected 500px shards, found {resolutions}")
if pools != [1]:
    problems.append(f"expected unbinned shards (sensor_pool=1), found {pools}")
missing = [c for c in CN2_GRID if not any(abs(s.cn2 - c) < 1e-12 for s in manifest.shards)]
if missing:
    problems.append(f"{len(missing)} of {len(CN2_GRID)} turbulence levels were not generated: {missing}")
for split in ("train", "val", "test"):
    if not by_split.get(split):
        problems.append(f"no {split} shards")
if problems:
    print("\n    PROBLEMS:")
    for p in problems:
        print(f"      - {p}")
    raise SystemExit(1)
print("    OK")
PYEOF
fi

# ---------------------------------------------------------------- 3. pack
# Reading a 500px complex frame and area-averaging it to the training resolution costs ~0.8 ms per
# sample; reading a packed frame at that resolution costs ~0.001 ms.  Packing does the reduction
# once, and the one file is shared through the page cache by every concurrent job.
if wants pack; then
    rule "pack the observable at ${RESOLUTION}px"
    for split in train val; do
        "${PYTHON}" scripts/pack_memmap.py \
            --manifest "${MANIFEST}" \
            --dataset "lg15/res500_bin1/${split}/all_cn2" \
            --resolution "${RESOLUTION}" \
            --out "${PACK_DIR}/${split}"
    done
    "${PYTHON}" scripts/pack_memmap.py --manifest "${MANIFEST}" \
        --dataset lg15/res500_bin1/train/all_cn2 --out "${PACK_DIR}/train" --verify
fi

# ---------------------------------------------------------------- 4. train
if wants train; then
    rule "train ${CONFIG}"
    # A sanity check before committing hours to it: if this reports fewer samples per second
    # than the model can consume, the loader is the bottleneck and the run will be idle-bound.
    "${PYTHON}" scripts/bench_pipeline.py \
        --config "${CONFIG}" --manifest "${MANIFEST}" \
        --resolution "${RESOLUTION}" --memmap-dir "${PACK_DIR}/train" --batches 10

    TRAIN_LOG=$(mktemp)
    trap 'rm -f "${TRAIN_LOG}"' EXIT
    set -o pipefail
    "${PYTHON}" -m csc.launch.train \
        --config "${CONFIG}" \
        --manifest "${MANIFEST}" \
        --workdir "${WORKDIR}" \
        "--cfg.data.array_resolution=${RESOLUTION}" \
        "--cfg.data.memmap_dir=${PACK_DIR}/train" \
        "--cfg.data.val_memmap_dir=${PACK_DIR}/val" \
        | tee "${TRAIN_LOG}"

    RUN=$(sed -n 's/^run directory: //p' "${TRAIN_LOG}" | head -1)
    if [[ -z "${RUN}" ]]; then
        echo "could not determine the run directory from csc-train's output" >&2
        exit 1
    fi
    echo "${RUN}" > "${WORKDIR}/.last_run"
fi

# ---------------------------------------------------------------- 5. evaluate
# Scored on the shards, not on the training pack: the test datasets are per-turbulence-level views
# the pack does not cover, and evaluation is not throughput-bound.
if wants eval; then
    rule "evaluate"
    RUN="${RUN:-$(cat "${WORKDIR}/.last_run")}"
    "${PYTHON}" -m csc.launch.eval \
        --run "${RUN}" \
        --manifest "${MANIFEST}" \
        --checkpoint best
    echo
    echo "results in ${RUN}/eval/best/"
fi
