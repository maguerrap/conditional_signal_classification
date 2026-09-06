#!/usr/bin/env bash
#
# The control: same conditioned models, references drawn from *any* turbulence level.
#
# This is what separates "conditioning helps" from "extra images help".  The conditioned model
# still gets K reference frames, still pays for a reference encoder, still has the same parameter
# count -- but the references now carry no information about the channel the symbol travelled.  If
# the gain measured in 01-04 survives this, it was never about the channel.
#
# Eight runs, not sixteen: an unconditional model ignores the scope entirely, so its half of each
# pair is byte-identical to the one 01_native.sh already trained.  The report compares against it.
#
#   scripts/study_conditioning/05_control_global.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/study_conditioning/_common.sh

ensure_manifest
run_cell native global
