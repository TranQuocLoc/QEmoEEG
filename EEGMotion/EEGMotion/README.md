# GAMEEMO: Lightweight CNN vs CNN + 6-qubit VQC

This project keeps the evaluation protocol of Elrefaiy et al. (Pattern Analysis and Applications, 2025) for GAMEEMO while replacing WST+handcrafted features+LDA+kNN with two trainable lightweight models.

## Protocol retained from the paper

- GAMEEMO preprocessed EEG.
- 28 subjects.
- 4 game/emotion classes: `G1=boring`, `G2=calm`, `G3=horror`, `G4=funny`.
- 4 trials per subject.
- 14 EEG channels per trial.
- 38,252 samples per channel (~5 min at 128 Hz).
- **No temporal segmentation**: each full channel signal is one model input, matching the paper's whole-signal philosophy.
- **28-fold LOSO**: train on 27 subjects, test on the remaining unseen subject.
- Channel-level prediction first, then **mode/majority vote over 14 channels** for each test trial.
- Report channel-level and voted trial-level Accuracy, macro Precision, macro Recall, and macro F1.

The paper's original WST/LDA/kNN feature hyperparameters are not reused because the requested model is different. Neural optimization settings below are project choices, not values claimed by the paper.

## Models

### Baseline

`full 1-D EEG channel -> token stem -> Lite ResBlock x3 -> global pool -> 64-D -> Linear(64,4)`

### Proposed CNN-VQC

`full 1-D EEG channel -> token stem -> Lite ResBlock x3 -> global pool -> 64-D -> amplitude encoding -> 6 qubits -> VQC x2 -> <Z> x6 -> Linear(6,4)`

Since `2^6 = 64`, the CNN feature vector maps exactly to a six-qubit amplitude-encoded state.

Each VQC layer contains trainable `RY` and `RZ` rotations on all six qubits followed by a CNOT ring. The VQC is a differentiable 64-amplitude statevector simulator written directly in PyTorch, so the project does **not** depend on PennyLane/Qiskit.

## Expected project/data location

```text
/home/sparc/workdir/sonnguyen/EEGMotion/
├── GAMEEMO/
│   └── [possibly another GAMEEMO/] 
│       ├── S01/
│       │   ├── Preprocessed EEG Data/
│       │   ├── Raw EEG Data/
│       │   └── SAM Ratings/
│       ├── ...
│       └── S28/
├── scripts/
├── src/
├── tests/
└── results/
```

The loader automatically resolves one extra nested `GAMEEMO/` directory and prefers the preprocessed `*AllChannels.csv` files, with `.mat` fallback.

## Environment

```bash
cd /home/sparc/workdir/sonnguyen/EEGMotion
source /home/sparc/miniconda3/bin/activate
conda activate pytorch_py3.14
pip install -r requirements.txt
```

Check PyTorch/GPU:

```bash
python - <<'PY'
import torch
print(torch.__version__)
print('cuda:', torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
PY
```

## 1. Inspect dataset before training

```bash
python scripts/inspect_gameemo.py
```

Expected: 112 subject/game recordings and first loaded array approximately `(14, 38252)`.

## 2. Build cache once

```bash
python scripts/build_cache.py
```

Creates:

```text
/home/sparc/workdir/sonnguyen/EEGMotion/.cache/gameemo_preprocessed_38252.npy
```

shape = `[28, 4, 14, 38252]`, float32. This avoids re-reading CSV files in every LOSO fold.

## 3. Smoke test one fold

Baseline:

```bash
python scripts/train_loso.py --model baseline --fold S01 --epochs 2 --batch-size 64
```

VQC:

```bash
python scripts/train_loso.py --model vqc --fold S01 --epochs 2 --batch-size 64
```

## 4. Full 28-fold LOSO

Baseline:

```bash
python scripts/train_loso.py --model baseline --seed 42 --epochs 80 --batch-size 64
```

Proposed CNN+VQC:

```bash
python scripts/train_loso.py --model vqc --seed 42 --epochs 80 --batch-size 64
```

Or run all:

```bash
bash scripts/run_all.sh
```

## 5. Multiple seeds for paper-quality reporting

```bash
for seed in 42 43 44; do
  python scripts/train_loso.py --model baseline --seed $seed --epochs 80 --batch-size 64
  python scripts/train_loso.py --model vqc      --seed $seed --epochs 80 --batch-size 64
done
python scripts/summarize_results.py
```

This is 28 folds x 3 seeds = 84 training runs per model.

## Output

```text
results/
├── baseline/
│   └── seed_42/
│       ├── config.json
│       ├── aggregate_metrics.json
│       ├── fold_S01/
│       │   ├── model.pt
│       │   ├── metrics.json
│       │   ├── train_history.csv
│       │   ├── channel_predictions.csv
│       │   └── trial_vote_predictions.csv
│       └── ... fold_S28/
└── vqc/
    └── ...
```

`aggregate_metrics.json` aggregates all 1,568 channel predictions and all 112 trial-level majority-vote predictions when all 28 folds are complete.

## Default neural hyperparameters

- optimizer: AdamW
- LR: `1e-3`
- weight decay: `1e-4`
- epochs: `80`
- batch size: `64`
- loss: cross entropy
- normalization: per-signal z-score
- gradient clipping: `1.0`
- LR scheduler: cosine annealing
- seed: `42`

Per-signal z-score uses only the signal itself and does not mix test-subject information with training subjects. Set `--normalization none` for an even stricter raw/preprocessed-signal comparison.

## Important methodological note

The 2025 paper trains on all 27 non-test subjects and tests on one unseen subject. This code preserves that. It deliberately does not select epochs by repeatedly looking at the held-out LOSO subject. Therefore epochs are fixed before the LOSO experiment. For a final paper, tune neural hyperparameters in a separate development protocol or nested subject-level validation, then freeze them before reporting LOSO test results.
