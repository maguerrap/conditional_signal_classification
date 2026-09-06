#!/usr/bin/env bash
#
# Build every cell of the study without training anything.
#
# Run this first.  It costs seconds and catches the failures that otherwise surface an hour into a
# sweep: a coarsening target that does not divide the dataset, a backbone with no geometry valid at
# 32px, a dataset name the registry has never heard of, a missing manifest.
#
#   scripts/study_conditioning/00_preflight.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/study_conditioning/_common.sh

echo "=== dataset"
ensure_manifest
NATIVE=$(native_resolution)
echo "    ${DATA_CONFIG}: ${NATIVE}px native"

for STEP in 0 1 2 3; do
    if [[ "${STEP}" == "0" ]]; then RES=native; else RES=$(coarse_target "${STEP}"); fi
    echo
    echo "=== cell ${STEP}: ${RES}"
    export CSC_PAIRS_RESOLUTION="${RES}" CSC_PAIRS_DATA="${DATA_CONFIG}" \
           CSC_PAIRS_SEEDS="${SEEDS}" CSC_PAIRS_STEPS="${STEPS}" CSC_PAIRS_SCOPE=same_cn2
    "${PYTHON}" - <<'PYEOF'
from csc.configs.loader import load_sweep

jobs = load_sweep("configs/sweeps/pairs.py")
print(f"    {len(jobs)} runs")
for plain, cond in zip(jobs[0::2], jobs[1::2]):
    backbone = plain.name.split("/")[2]
    params = plain.model
    print(
        f"      {backbone:17} {type(params).__name__:22} "
        f"none | {cond.model.conditioning.mechanism} "
        f"({cond.model.conditioning.scope}, K<={cond.model.conditioning.k_max})"
    )
PYEOF
done

echo
echo "=== every cell builds.  Run 01_native.sh next."
