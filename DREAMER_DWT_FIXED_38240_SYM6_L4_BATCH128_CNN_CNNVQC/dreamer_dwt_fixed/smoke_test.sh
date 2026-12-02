#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/sparc/workdir/sonnguyen/EEGMotion"
cd "$PROJECT_ROOT"

python -m dreamer_dwt_fixed.validate_install \
  --cache-dir .cache/dreamer_dwt_fixed_38240_sym6_l4_no_ica

python -m dreamer_dwt_fixed.train_loso \
  --model baseline \
  --band cA4 \
  --task arousal \
  --fold S01 \
  --cache-dir .cache/dreamer_dwt_fixed_38240_sym6_l4_no_ica \
  --results-root results/dreamer_dwt_fixed_38240_smoke \
  --epochs 2 \
  --batch-size 128 \
  --balance-mode none \
  --seed 42 \
  --amp \
  --resume \
  --skip-completed \
  --log-every 0
