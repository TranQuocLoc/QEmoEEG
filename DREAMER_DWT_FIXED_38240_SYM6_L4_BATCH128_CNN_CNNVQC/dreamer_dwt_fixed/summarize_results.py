#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .config import DEFAULT_RESULTS_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize full-record channel-vote runs")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.results_root.glob("*/*/*/seed_*/aggregate_metrics.json")):
        model, band, task, seed_dir, _ = path.relative_to(args.results_root).parts
        value = json.loads(path.read_text(encoding="utf-8"))
        for level in ("channel", "trial_vote"):
            metric = value["micro_over_all_predictions"][level]
            rows.append(
                {
                    "model": model,
                    "band": band,
                    "task": task,
                    "seed": int(seed_dir.removeprefix("seed_")),
                    "level": level,
                    "completed_folds": value["n_completed_folds"],
                    "accuracy": metric["accuracy"],
                    "balanced_accuracy": metric["balanced_accuracy"],
                    "precision_macro": metric["precision_macro"],
                    "recall_macro": metric["recall_macro"],
                    "f1_macro": metric["f1_macro"],
                    "mcc": metric["mcc"],
                    "roc_auc": metric["roc_auc"],
                    "pr_auc": metric["pr_auc"],
                }
            )
    if not rows:
        print(f"No aggregate metrics found under {args.results_root}")
        return
    output = args.results_root / "comparison.csv"
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {output} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
