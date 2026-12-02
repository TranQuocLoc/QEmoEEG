#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/sparc/workdir/sonnguyen/EEGMotion"
cd "$ROOT"

source /home/sparc/miniconda3/bin/activate
conda activate pytorch_py3.14

python scripts/inspect_gameemo.py --data-root "$ROOT/GAMEEMO"
python scripts/build_cache.py --data-root "$ROOT/GAMEEMO"

# One full 28-fold LOSO run per model, seed 42.
python scripts/train_loso.py --model baseline --seed 42 --epochs 80 --batch-size 64
python scripts/train_loso.py --model vqc      --seed 42 --epochs 80 --batch-size 64

python scripts/summarize_results.py
