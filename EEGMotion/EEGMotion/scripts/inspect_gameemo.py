#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eegmotion.data import discover_records, load_record, resolve_gameemo_root  # noqa: E402
from eegmotion.config import DEFAULT_DATA_ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--prefer", choices=["csv", "mat"], default="csv")
    args = ap.parse_args()

    root = resolve_gameemo_root(args.data_root)
    print(f"Resolved GAMEEMO root: {root}")
    recs = discover_records(root, prefer_csv=args.prefer == "csv")
    print(f"Found {len(recs)} subject/game recordings (expected 112).")
    for r in recs[:12]:
        print(r.subject, r.game, r.path)
    x = load_record(recs[0].path)
    print(f"First recording loaded as shape={x.shape}, dtype={x.dtype}")
    print(f"min={x.min():.6g} max={x.max():.6g} mean={x.mean():.6g} std={x.std():.6g}")


if __name__ == "__main__":
    main()
