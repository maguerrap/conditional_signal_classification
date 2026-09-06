#!/usr/bin/env bash
#
# Cell 3 of 4: the same eight pairs at an eighth of the dataset's resolution.
#
# The data is **not** regenerated.  Coarsening happens on the fly in the grain pipeline:
# `csc.data.transforms.Resize` area-averages each frame -- and each reference frame, with the
# identical reduction -- as it is loaded.  Area-averaging rather than subsampling because a coarser
# sensor *integrates* the light falling on a larger pixel, and subsampling would alias the speckle.
#
# Sixteen runs, eight pairs.  Resumable: re-run it after an interruption.
#
#   scripts/study_conditioning/04_coarse_eighth.sh
#   GPUS=0-7 scripts/study_conditioning/04_coarse_eighth.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/study_conditioning/_common.sh

ensure_manifest
run_cell "$(coarse_target 3)"
