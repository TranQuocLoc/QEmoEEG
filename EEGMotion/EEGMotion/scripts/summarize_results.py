#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", type=Path, default=Path("/home/sparc/workdir/sonnguyen/EEGMotion/results"))
    args = ap.parse_args()
    rows = []
    for model in ["baseline", "vqc"]:
        for seed_dir in sorted((args.results_root / model).glob("seed_*")):
            agg = seed_dir / "aggregate_metrics.json"
            if not agg.exists():
                continue
            d = json.loads(agg.read_text())
            rows.append({
                "model": model,
                "seed": int(seed_dir.name.split("_")[-1]),
                "channel_acc": d["channel"]["accuracy"],
                "channel_f1": d["channel"]["f1_macro"],
                "vote_acc": d["vote"]["accuracy"],
                "vote_f1": d["vote"]["f1_macro"],
                "n_channel_samples": d["n_channel_samples"],
                "n_trial_votes": d["n_trial_votes"],
            })
    if not rows:
        print("No aggregate_metrics.json files found.")
        return

    out = args.results_root / "comparison.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f"Wrote {out}")

    for model in sorted(set(r["model"] for r in rows)):
        sub = [r for r in rows if r["model"] == model and r["n_trial_votes"] == 112]
        if not sub:
            sub = [r for r in rows if r["model"] == model]
        for key in ["channel_acc", "channel_f1", "vote_acc", "vote_f1"]:
            x = np.array([r[key] for r in sub], dtype=float)
            print(f"{model:8s} {key:12s}: {x.mean():.4f} ± {x.std(ddof=1) if len(x)>1 else 0:.4f} (n_seeds={len(x)})")


if __name__ == "__main__":
    main()
