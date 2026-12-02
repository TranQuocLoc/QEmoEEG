from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pywt
from scipy.signal import butter, sosfiltfilt

from .config import DWT_FEATURES, N_CHANNELS, SAMPLING_RATE, TARGET_FULLBAND_LENGTH


@dataclass(frozen=True)
class PreprocessConfig:
    sampling_rate: int = SAMPLING_RATE
    lowcut: float = 0.5
    highcut: float = 45.0
    filter_order: int = 4
    normalization: str = "trial_channel"  # trial_channel or none
    wavelet: str = "sym6"
    dwt_level: int = 4
    dwt_mode: str = "periodization"
    target_fullband_length: int = TARGET_FULLBAND_LENGTH
    length_mode: str = "crop_or_interpolate"


def validate_config(cfg: PreprocessConfig) -> None:
    nyquist = cfg.sampling_rate / 2.0
    if not 0 < cfg.lowcut < cfg.highcut < nyquist:
        raise ValueError(
            f"Require 0 < lowcut < highcut < Nyquist ({nyquist}); "
            f"got {cfg.lowcut}, {cfg.highcut}"
        )
    if cfg.normalization not in {"trial_channel", "none"}:
        raise ValueError("normalization must be trial_channel or none")
    if cfg.dwt_level != 4:
        raise ValueError("This package fixes DWT level to 4")
    if cfg.dwt_mode != "periodization":
        raise ValueError("This package fixes DWT mode to periodization")
    if cfg.target_fullband_length < 128:
        raise ValueError("target_fullband_length must be at least 128")
    if cfg.target_fullband_length % (2**cfg.dwt_level) != 0:
        raise ValueError("target_fullband_length must be divisible by 16 for exact level-4 lengths")
    if cfg.length_mode not in {"interpolate", "crop_or_interpolate"}:
        raise ValueError("length_mode must be interpolate or crop_or_interpolate")
    pywt.Wavelet(cfg.wavelet)


def bandpass_filter(eeg: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    sos = butter(
        cfg.filter_order,
        [cfg.lowcut, cfg.highcut],
        btype="bandpass",
        fs=cfg.sampling_rate,
        output="sos",
    )
    return sosfiltfilt(sos, eeg, axis=0)


def normalize_trial_channels(eeg: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    if cfg.normalization == "none":
        return eeg
    mean = eeg.mean(axis=0, keepdims=True)
    std = eeg.std(axis=0, keepdims=True)
    return (eeg - mean) / np.maximum(std, 1e-6)


def interpolate_full_record(eeg: np.ndarray, target_length: int) -> np.ndarray:
    """Linearly map every complete channel record onto one common time grid."""
    if eeg.shape[0] == target_length:
        return eeg
    source = np.linspace(0.0, 1.0, eeg.shape[0], dtype=np.float64)
    target = np.linspace(0.0, 1.0, target_length, dtype=np.float64)
    output = np.empty((target_length, eeg.shape[1]), dtype=np.float64)
    for channel in range(eeg.shape[1]):
        output[:, channel] = np.interp(target, source, eeg[:, channel])
    return output


def fit_full_record_length(eeg: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Use every sample, or center-crop long trials and interpolate short trials."""
    if eeg.shape[0] == cfg.target_fullband_length:
        return eeg
    if cfg.length_mode == "crop_or_interpolate" and eeg.shape[0] > cfg.target_fullband_length:
        start = (eeg.shape[0] - cfg.target_fullband_length) // 2
        return eeg[start : start + cfg.target_fullband_length]
    return interpolate_full_record(eeg, cfg.target_fullband_length)


def preprocess_record(eeg: np.ndarray, cfg: PreprocessConfig) -> dict[str, np.ndarray]:
    """Return six fixed-length full-record arrays [14,time], without segmentation."""
    validate_config(cfg)
    eeg = np.asarray(eeg, dtype=np.float64)
    if eeg.ndim != 2 or eeg.shape[1] != N_CHANNELS:
        raise ValueError(f"Expected DREAMER EEG [time,{N_CHANNELS}], got {eeg.shape}")
    filtered = bandpass_filter(eeg, cfg)
    normalized = normalize_trial_channels(filtered, cfg)
    normalized = fit_full_record_length(normalized, cfg)
    coeffs = pywt.wavedec(
        normalized,
        wavelet=cfg.wavelet,
        mode=cfg.dwt_mode,
        level=cfg.dwt_level,
        axis=0,
    )
    if len(coeffs) != len(DWT_FEATURES):
        raise RuntimeError(f"Expected five DWT arrays, got {len(coeffs)}")
    output = {
        "fullband": normalized.T.astype(np.float32, copy=False),
        **{
            name: coefficient.T.astype(np.float32, copy=False)
            for name, coefficient in zip(DWT_FEATURES, coeffs)
        },
    }
    return {
        name: np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        for name, value in output.items()
    }
