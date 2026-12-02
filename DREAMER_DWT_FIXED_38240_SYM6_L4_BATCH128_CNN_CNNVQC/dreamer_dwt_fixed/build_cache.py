#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from .cache import build_dreamer_cache
from .config import DEFAULT_CACHE_DIR, DEFAULT_MAT_FILE, TARGET_FULLBAND_LENGTH
from .preprocessing import PreprocessConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Build fixed-length interpolated full-record DREAMER DWT cache")
    parser.add_argument("--mat-file", type=Path, default=DEFAULT_MAT_FILE)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--lowcut", type=float, default=0.5)
    parser.add_argument("--highcut", type=float, default=45.0)
    parser.add_argument("--normalization", choices=["trial_channel", "none"], default="trial_channel")
    parser.add_argument("--storage-dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--target-fullband-length", type=int, default=TARGET_FULLBAND_LENGTH)
    parser.add_argument(
        "--length-mode",
        choices=["interpolate", "crop_or_interpolate"],
        default="crop_or_interpolate",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cfg = replace(
        PreprocessConfig(),
        lowcut=args.lowcut,
        highcut=args.highcut,
        normalization=args.normalization,
        target_fullband_length=args.target_fullband_length,
        length_mode=args.length_mode,
    )
    build_dreamer_cache(
        mat_file=args.mat_file,
        cache_dir=args.cache_dir,
        cfg=cfg,
        storage_dtype=args.storage_dtype,
        force=args.force,
    )


if __name__ == "__main__":
    main()
