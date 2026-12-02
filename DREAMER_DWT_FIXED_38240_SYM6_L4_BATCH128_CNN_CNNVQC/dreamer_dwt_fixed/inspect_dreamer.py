#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

from .config import DEFAULT_MAT_FILE, SAMPLING_RATE
from .dreamer_io import dreamer_metadata, iter_dreamer_trials, load_dreamer_variable


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the DREAMER.mat structure and labels")
    parser.add_argument("--mat-file", type=str, default=str(DEFAULT_MAT_FILE))
    args = parser.parse_args()
    dreamer = load_dreamer_variable(args.mat_file)
    metadata = dreamer_metadata(dreamer)
    trials = list(iter_dreamer_trials(dreamer))
    lengths = np.asarray([t.eeg.shape[0] for t in trials], dtype=np.int64)
    print("DREAMER metadata:", metadata)
    print(f"Trials: {len(trials)} (expected 23 x 18 = 414)")
    print(
        "EEG duration seconds: "
        f"min={lengths.min()/SAMPLING_RATE:.2f}, "
        f"mean={lengths.mean()/SAMPLING_RATE:.2f}, "
        f"max={lengths.max()/SAMPLING_RATE:.2f}"
    )
    for task in ("arousal", "valence", "dominance"):
        score = np.asarray([getattr(t, task) for t in trials])
        binary = (score >= 3).astype(int)
        print(
            f"{task:9s}: scores={dict(sorted(Counter(score).items()))}; "
            f"binary(score>=3)={dict(sorted(Counter(binary).items()))}"
        )
    first = trials[0]
    print(
        f"First: S{first.subject_idx+1:02d}/trial={first.trial_idx+1:02d} "
        f"shape={first.eeg.shape} V/A/D={first.valence}/{first.arousal}/{first.dominance}"
    )


if __name__ == "__main__":
    main()
