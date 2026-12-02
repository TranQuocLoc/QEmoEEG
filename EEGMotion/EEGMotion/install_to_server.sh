#!/usr/bin/env bash
set -euo pipefail
ROOT="/home/sparc/workdir/sonnguyen/EEGMotion"
mkdir -p "$ROOT"
# Run this script only after its project files have been extracted into $ROOT.
cd "$ROOT"
source /home/sparc/miniconda3/bin/activate
conda activate pytorch_py3.14
python -m pip install -r requirements.txt
python scripts/inspect_gameemo.py --data-root "$ROOT/GAMEEMO"
python scripts/build_cache.py --data-root "$ROOT/GAMEEMO"
python scripts/model_info.py
