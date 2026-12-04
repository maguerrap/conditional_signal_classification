#!/usr/bin/env bash
# Train one experiment on a generated dataset, then evaluate the best checkpoint.
#
# Usage:
#   scripts/train_model.sh [config] [dataset-dir] [workdir] [extra csc-train args...]
#
# Examples:
#   scripts/train_model.sh configs/experiments/smoke_cnn.py data/v2/smoke runs/smoke
#   scripts/train_model.sh configs/experiments/resnet_channel_concat.py data/v2/study50_pilots_hrmix runs/examples
set -euo pipefail

CONFIG="${1:-configs/experiments/resnet_channel_concat.py}"
DATA_DIR="${2:-data/v2/study50_pilots_hrmix}"
WORKDIR="${3:-runs/examples}"
shift 3 2>/dev/null || shift $# || true

PYTHON="${PYTHON:-python}"
MANIFEST="${DATA_DIR}/manifest.json"

if [[ ! -d "${DATA_DIR}" ]]; then
    echo "No dataset at ${DATA_DIR}. Generate it first (e.g. scripts/paper/gen_exact_dataset.py or csc-generate)." >&2
    exit 1
fi

echo "=== Building manifest from ${DATA_DIR}"
"${PYTHON}" - "$DATA_DIR" "$MANIFEST" <<'PYEOF'
import sys
from csc.data.manifest import build_manifest

root, out = sys.argv[1], sys.argv[2]
manifest = build_manifest(root, require_seed_ranges=True)
manifest.save(out)
levels = sorted({s.cn2 for s in manifest.shards})
print(f"    {len(manifest.shards)} shards, {len(levels)} turbulence levels, seeds verified disjoint")
PYEOF

echo "=== Training ${CONFIG}"
"${PYTHON}" -m csc.launch.train \
    --config "${CONFIG}" \
    --manifest "${MANIFEST}" \
    --workdir "${WORKDIR}" \
    "$@"

RUN_DIR=$("${PYTHON}" - "$WORKDIR" <<'PYEOF'
import sys
from pathlib import Path

root = Path(sys.argv[1])
candidates = sorted(root.glob("**/STATUS"), key=lambda p: p.stat().st_mtime)
if not candidates:
    raise SystemExit("no completed run found under " + str(root))
print(candidates[-1].parent)
PYEOF
)

echo "=== Evaluating best checkpoint in ${RUN_DIR}"
"${PYTHON}" -m csc.launch.eval \
    --run "${RUN_DIR}" \
    --manifest "${MANIFEST}" \
    --checkpoint best
