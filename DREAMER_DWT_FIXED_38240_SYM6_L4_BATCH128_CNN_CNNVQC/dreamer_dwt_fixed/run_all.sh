#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/sparc/workdir/sonnguyen/EEGMotion"
cd "$PROJECT_ROOT"

python -m dreamer_dwt_fixed.inspect_dreamer --mat-file data/DREAMER.mat

python -m dreamer_dwt_fixed.build_cache \
  --mat-file data/DREAMER.mat \
  --cache-dir .cache/dreamer_dwt_fixed_38240_sym6_l4_no_ica \
  --lowcut 0.5 \
  --highcut 45 \
  --normalization trial_channel \
  --target-fullband-length 38240 \
  --length-mode crop_or_interpolate \
  --storage-dtype float16

bash dreamer_dwt_fixed/run_all_bands_four_cases.sh
