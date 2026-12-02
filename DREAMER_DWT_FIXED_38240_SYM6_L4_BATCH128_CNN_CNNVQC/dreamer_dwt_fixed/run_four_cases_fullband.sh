#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/sparc/workdir/sonnguyen/EEGMotion"
cd "$PROJECT_ROOT"

python -m dreamer_dwt_fixed.train_loso \
  --model all \
  --band fullband \
  --task all \
  --fold all \
  --cache-dir .cache/dreamer_dwt_fixed_38240_sym6_l4_no_ica \
  --results-root results/dreamer_dwt_fixed_38240_sym6_l4_channel_vote \
  --epochs 100 \
  --lr 1e-3 \
  --dropout 0.15 \
  --batch-size 128 \
  --balance-mode none \
  --seed 42 \
  --amp \
  --resume \
  --skip-completed \
  --log-every 0
