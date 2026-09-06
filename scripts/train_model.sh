#!/usr/bin/env bash
#
# Train one experiment on a generated dataset, then evaluate the best checkpoint.
#
# Usage:
#   scripts/train_model.sh [config] [dataset-dir] [workdir] [extra csc-train args...]
#
#   scripts/train_model.sh configs/experiments/smoke_cnn.py data/v2/smoke
#   scripts/train_model.sh configs/experiments/cnn_baseline.py data/v2/study runs --cfg.train.seed=1
#
# The manifest is rebuilt from the shards on every run rather than trusted from disk: it is cheap,
# it re-checks that no two splits share a turbulence realization, and a stale manifest that silently
# omits a newly generated shard is otherwise very hard to notice.
set -euo pipefail

CONFIG="${1:-configs/experiments/smoke_cnn.py}"
DATA_DIR="${2:-data/v2/smoke}"
WORKDIR="${3:-runs}"
shift 3 2>/dev/null || shift $# || true

PYTHON="${PYTHON:-python}"
MANIFEST="${DATA_DIR}/manifest.json"

if [[ ! -d "${DATA_DIR}" ]]; then
    echo "no dataset at ${DATA_DIR} -- run scripts/generate_dataset.sh first" >&2
    exit 1
fi

echo "=== building manifest from ${DATA_DIR}"
"${PYTHON}" - "$DATA_DIR" "$MANIFEST" <<'PYEOF'
import sys
from csc.data.manifest import build_manifest

root, out = sys.argv[1], sys.argv[2]
manifest = build_manifest(root, require_seed_ranges=True)
manifest.save(out)
levels = sorted({s.cn2 for s in manifest.shards})
print(f"    {len(manifest.shards)} shards, {len(levels)} turbulence levels, seeds verified disjoint")
PYEOF

echo
echo "=== training ${CONFIG}"
# The run directory is read from csc-train's own announcement rather than guessed from the
# filesystem.  Guessing is how you evaluate the wrong model: picking the newest STATUS file by
# alphabetical sort silently prefers runs/smoke_cnn over runs/small_cnn, and picking by mtime races
# with any other run finishing on the same node.  The trainer already prints the path it chose.
TRAIN_LOG=$(mktemp)
trap 'rm -f "${TRAIN_LOG}"' EXIT

set -o pipefail
"${PYTHON}" -m csc.launch.train \
    --config "${CONFIG}" \
    --manifest "${MANIFEST}" \
    --workdir "${WORKDIR}" \
    "$@" | tee "${TRAIN_LOG}"

RUN=$(sed -n 's/^run directory: //p' "${TRAIN_LOG}" | head -1)
if [[ -z "${RUN}" ]]; then
    echo "could not determine the run directory from csc-train's output" >&2
    exit 1
fi

echo
echo "=== evaluating ${RUN}"
"${PYTHON}" -m csc.launch.eval \
    --run "${RUN}" \
    --manifest "${MANIFEST}" \
    --checkpoint best

echo
echo "=== results in ${RUN}/eval/best/"
