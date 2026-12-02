#!/usr/bin/env bash
#
# Cell 0 of 4: the eight pairs at the dataset's own resolution.
#
# Sixteen runs.  Each pair is one architecture trained twice -- identical widths, optimiser,
# schedule, batches and seed -- differing only in whether it is given a set of reference
# measurements drawn from other realizations at the symbol's own Cn2.
#
# Resumable: the sweep state is keyed on each cell's resolved config hash, so re-running skips what
# finished and retries what did not.
#
#   scripts/study_conditioning/01_native.sh
#   GPUS=0-7 JOBS_PER_GPU=2 scripts/study_conditioning/01_native.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/study_conditioning/_common.sh

ensure_manifest
run_cell native
