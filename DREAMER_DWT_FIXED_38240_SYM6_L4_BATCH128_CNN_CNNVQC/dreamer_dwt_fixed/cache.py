from __future__ import annotations

import csv
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np

from .config import (
    BAND_CHOICES,
    DWT_BAND_NAMES,
    DWT_NOMINAL_BANDS_HZ,
    ELECTRODES,
    N_SUBJECTS,
    N_TRIALS,
)
from .dreamer_io import dreamer_metadata, iter_dreamer_trials, load_dreamer_variable
from .preprocessing import PreprocessConfig, preprocess_record, validate_config


RECORD_FILE = "records.h5"
INDEX_FILE = "index.npz"
MANIFEST_FILE = "manifest.json"
TRIAL_REPORT_FILE = "trials.csv"


def _write_json(value: dict, path: Path) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def record_group(index_zero_based: int) -> str:
    return f"records/{index_zero_based:04d}"


def build_dreamer_cache(
    mat_file: Path,
    cache_dir: Path,
    cfg: PreprocessConfig,
    storage_dtype: str = "float16",
    force: bool = False,
) -> Path:
    """Store all 414 full records after linear interpolation to a shared length."""
    validate_config(cfg)
    if storage_dtype not in {"float16", "float32"}:
        raise ValueError("storage_dtype must be float16 or float32")
    mat_file = Path(mat_file).expanduser().resolve()
    cache_dir = Path(cache_dir).expanduser().resolve()
    manifest_path = cache_dir / MANIFEST_FILE
    if manifest_path.is_file() and not force:
        print(f"Cache already complete: {cache_dir}")
        return cache_dir
    if cache_dir.exists():
        if not force:
            raise FileExistsError(
                f"Incomplete cache directory exists: {cache_dir}. Use --force to rebuild."
            )
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=False)

    dreamer = load_dreamer_variable(mat_file)
    metadata = dreamer_metadata(dreamer)
    if metadata["eeg_sampling_rate"] != cfg.sampling_rate:
        raise ValueError(
            f"DREAMER fs={metadata['eeg_sampling_rate']}, configured fs={cfg.sampling_rate}"
        )
    trials = list(iter_dreamer_trials(dreamer))
    expected = N_SUBJECTS * N_TRIALS
    if len(trials) != expected:
        raise ValueError(f"Expected {expected} trials, found {len(trials)}")

    subject_idx = np.empty(expected, dtype=np.int16)
    trial_idx = np.empty(expected, dtype=np.int16)
    valence = np.empty(expected, dtype=np.int8)
    arousal = np.empty(expected, dtype=np.int8)
    dominance = np.empty(expected, dtype=np.int8)
    lengths = {band: np.empty(expected, dtype=np.int32) for band in BAND_CHOICES}
    rows: list[dict] = []

    h5_path = cache_dir / RECORD_FILE
    with h5py.File(h5_path, "w") as h5:
        h5.attrs["status"] = "building"
        for ordinal, trial in enumerate(trials):
            values = preprocess_record(trial.eeg, cfg)
            if trial.eeg.shape[0] == cfg.target_fullband_length:
                length_action = "unchanged"
            elif cfg.length_mode == "crop_or_interpolate" and trial.eeg.shape[0] > cfg.target_fullband_length:
                length_action = "center_crop"
            else:
                length_action = "linear_interpolation"
            group = h5.create_group(record_group(ordinal))
            group.attrs["subject_idx"] = trial.subject_idx
            group.attrs["trial_idx"] = trial.trial_idx
            for band in BAND_CHOICES:
                array = values[band].astype(storage_dtype, copy=False)
                group.create_dataset(
                    band,
                    data=array,
                    dtype=storage_dtype,
                    chunks=(1, min(8192, array.shape[1])),
                    compression="lzf",
                    shuffle=True,
                )
                lengths[band][ordinal] = array.shape[1]
            subject_idx[ordinal] = trial.subject_idx
            trial_idx[ordinal] = trial.trial_idx
            valence[ordinal] = trial.valence
            arousal[ordinal] = trial.arousal
            dominance[ordinal] = trial.dominance
            rows.append(
                {
                    "record_idx": ordinal,
                    "subject": f"S{trial.subject_idx + 1:02d}",
                    "trial": trial.trial_idx + 1,
                    "source_samples": trial.eeg.shape[0],
                    "length_action": length_action,
                    "fullband_samples": lengths["fullband"][ordinal],
                    "source_duration_seconds": trial.eeg.shape[0] / cfg.sampling_rate,
                    **{f"{band}_samples": lengths[band][ordinal] for band in BAND_CHOICES if band != "fullband"},
                    "valence": trial.valence,
                    "arousal": trial.arousal,
                    "dominance": trial.dominance,
                }
            )
            print(
                f"[{ordinal + 1:03d}/{expected}] S{trial.subject_idx + 1:02d} "
                f"trial={trial.trial_idx + 1:02d} fullband={values['fullband'].shape[0]}ch x "
                f"{lengths['fullband'][ordinal]} interpolated samples"
            )
        h5.attrs["status"] = "complete"
        h5.flush()

    np.savez(
        cache_dir / INDEX_FILE,
        subject_idx=subject_idx,
        trial_idx=trial_idx,
        valence=valence,
        arousal=arousal,
        dominance=dominance,
        **{f"length_{band}": value for band, value in lengths.items()},
    )
    with (cache_dir / TRIAL_REPORT_FILE).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "status": "complete",
        "source_mat_file": str(mat_file),
        "source_size_bytes": mat_file.stat().st_size,
        "dreamer_metadata": metadata,
        "preprocessing": asdict(cfg),
        "feature_order": list(BAND_CHOICES),
        "nominal_band_names": DWT_BAND_NAMES,
        "nominal_dyadic_intervals_hz": {
            name: list(value) for name, value in DWT_NOMINAL_BANDS_HZ.items()
        },
        "fullband_definition": "complete filtered and normalized trial immediately before DWT",
        "record_policy": (
            f"no temporal segmentation; {cfg.length_mode} to fixed fullband length "
            f"{cfg.target_fullband_length}; no zero-padding"
        ),
        "electrodes": list(ELECTRODES),
        "storage_dtype": storage_dtype,
        "total_records": expected,
        "total_channel_records": expected * len(ELECTRODES),
        "length_ranges": {
            band: [int(value.min()), int(value.max())] for band, value in lengths.items()
        },
        "label_rule": "score >= 3 -> class 1; score < 3 -> class 0",
        "ica": "disabled",
    }
    _write_json(manifest, manifest_path)
    print(
        f"Cache complete: {cache_dir} ({expected} full records, no segmentation, "
        f"fullband length={cfg.target_fullband_length})"
    )
    return cache_dir


def load_cache_manifest(cache_dir: Path) -> dict:
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / MANIFEST_FILE
    h5_path = cache_dir / RECORD_FILE
    index_path = cache_dir / INDEX_FILE
    if not manifest_path.is_file() or not h5_path.is_file() or not index_path.is_file():
        raise FileNotFoundError(f"Completed full-record cache not found: {cache_dir}")
    value = json.loads(manifest_path.read_text(encoding="utf-8"))
    if value.get("status") != "complete":
        raise RuntimeError(f"Cache is not complete: {cache_dir}")
    return value
