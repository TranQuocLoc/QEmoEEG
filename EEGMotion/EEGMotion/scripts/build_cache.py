#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eegmotion.config import DEFAULT_DATA_ROOT, DEFAULT_PROJECT_ROOT, TARGET_LENGTH  # noqa: E402
from eegmotion.data import build_cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument(
        "--cache",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / ".cache" / "gameemo_preprocessed_38252.npy",
    )
    ap.add_argument("--target-length", type=int, default=TARGET_LENGTH)
    ap.add_argument("--prefer", choices=["csv", "mat"], default="csv")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = build_cache(
        args.data_root,
        args.cache,
        target_length=args.target_length,
        prefer_csv=args.prefer == "csv",
        force=args.force,
    )
    print(f"Cache ready: {out}")


if __name__ == "__main__":
    main()
