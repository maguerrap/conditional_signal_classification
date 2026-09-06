#!/usr/bin/env bash
#
# Collect every finished pair into one answer.
#
# Evaluates anything the cells left unscored, then writes the paired comparison: per pair, per
# turbulence level, with McNemar on the stored per-sample predictions, and a sign test across the
# eight architectures.
#
#   scripts/study_conditioning/06_report.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/study_conditioning/_common.sh

ensure_manifest
evaluate_new_runs

"${PYTHON}" scripts/compare_pairs.py \
    --runs "${WORKDIR}" \
    --out results/conditioning.md \
    --note "Eight architectures, each trained with and without a same-Cn2 reference set."

"${PYTHON}" scripts/build_results_index.py \
    --runs "${WORKDIR}" \
    --out results/conditioning_index.md \
    --title "Conditioning study" \
    --note "Every run of the paired conditioning study."

echo
echo "=== results/conditioning.md"
