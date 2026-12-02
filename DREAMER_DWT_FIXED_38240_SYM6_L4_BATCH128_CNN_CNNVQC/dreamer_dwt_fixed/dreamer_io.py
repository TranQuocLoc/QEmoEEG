from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from scipy.io import loadmat

from .config import N_CHANNELS, N_SUBJECTS, N_TRIALS


@dataclass(frozen=True)
class DreamerTrial:
    subject_idx: int
    trial_idx: int
    eeg: np.ndarray  # [time, 14]
    valence: int
    arousal: int
    dominance: int


def load_dreamer_variable(mat_file: Path):
    """Load DREAMER.mat (MATLAB v5/v7, non-HDF5) with squeezed structs."""
    mat_file = Path(mat_file).expanduser().resolve()
    if not mat_file.is_file():
        raise FileNotFoundError(f"DREAMER.mat not found: {mat_file}")
    try:
        payload = loadmat(
            mat_file,
            squeeze_me=True,
            struct_as_record=False,
            verify_compressed_data_integrity=True,
        )
    except NotImplementedError as exc:
        raise RuntimeError(
            "This DREAMER.mat appears to use MATLAB v7.3/HDF5. "
            "Convert it to MATLAB v7 or add an h5py loader."
        ) from exc
    if "DREAMER" not in payload:
        visible = sorted(k for k in payload if not k.startswith("__"))
        raise KeyError(f"Variable 'DREAMER' not found; variables={visible}")
    return payload["DREAMER"]


def _object_vector(value) -> list:
    arr = np.asarray(value, dtype=object)
    return list(arr.reshape(-1))


def _score_vector(subject, field: str) -> np.ndarray:
    if not hasattr(subject, field):
        raise AttributeError(f"DREAMER subject has no field {field}")
    score = np.asarray(getattr(subject, field)).reshape(-1)
    if score.size != N_TRIALS:
        raise ValueError(f"{field}: expected {N_TRIALS} scores, found {score.size}")
    if not np.all(np.isfinite(score)):
        raise ValueError(f"{field} contains NaN/Inf")
    rounded = np.rint(score).astype(np.int16)
    if not np.allclose(score, rounded) or np.any((rounded < 1) | (rounded > 5)):
        raise ValueError(f"{field} must contain integer ratings from 1 to 5: {score}")
    return rounded


def _orient_eeg(value, subject_idx: int, trial_idx: int) -> np.ndarray:
    eeg = np.asarray(value, dtype=np.float64)
    if eeg.ndim != 2:
        raise ValueError(
            f"S{subject_idx + 1:02d}/trial {trial_idx + 1}: expected 2-D EEG, got {eeg.shape}"
        )
    if eeg.shape[1] == N_CHANNELS:
        out = eeg
    elif eeg.shape[0] == N_CHANNELS:
        out = eeg.T
    else:
        raise ValueError(
            f"S{subject_idx + 1:02d}/trial {trial_idx + 1}: "
            f"cannot find {N_CHANNELS} EEG channels in shape {eeg.shape}"
        )
    if out.shape[0] < 128:
        raise ValueError(f"EEG trial is shorter than one second: {out.shape}")
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def dreamer_metadata(dreamer) -> dict:
    data = _object_vector(dreamer.Data)
    return {
        "n_subjects": len(data),
        "n_trials_expected": N_TRIALS,
        "eeg_sampling_rate": int(np.asarray(dreamer.EEG_SamplingRate).item()),
        "ecg_sampling_rate": int(np.asarray(dreamer.ECG_SamplingRate).item()),
        "declared_subjects": int(np.asarray(dreamer.noOfSubjects).item()),
        "declared_trials": int(np.asarray(dreamer.noOfVideoSequences).item()),
    }


def iter_dreamer_trials(dreamer) -> Iterator[DreamerTrial]:
    subjects = _object_vector(dreamer.Data)
    if len(subjects) != N_SUBJECTS:
        raise ValueError(f"Expected {N_SUBJECTS} DREAMER subjects, found {len(subjects)}")

    for si, subject in enumerate(subjects):
        if not hasattr(subject, "EEG") or not hasattr(subject.EEG, "stimuli"):
            raise AttributeError(f"S{si + 1:02d}: missing EEG.stimuli")
        stimuli = _object_vector(subject.EEG.stimuli)
        if len(stimuli) != N_TRIALS:
            raise ValueError(
                f"S{si + 1:02d}: expected {N_TRIALS} EEG stimuli, found {len(stimuli)}"
            )
        valence = _score_vector(subject, "ScoreValence")
        arousal = _score_vector(subject, "ScoreArousal")
        dominance = _score_vector(subject, "ScoreDominance")
        for ti, raw in enumerate(stimuli):
            yield DreamerTrial(
                subject_idx=si,
                trial_idx=ti,
                eeg=_orient_eeg(raw, si, ti),
                valence=int(valence[ti]),
                arousal=int(arousal[ti]),
                dominance=int(dominance[ti]),
            )
