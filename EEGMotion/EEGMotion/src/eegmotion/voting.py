from __future__ import annotations

from collections import defaultdict

import numpy as np


def majority_vote_trials(rows: list[dict], n_classes: int = 4) -> list[dict]:
    """Paper-style mode across 14 channel predictions for each subject/game trial.

    Ties use np.argmax on class counts, i.e. the lowest class id among tied maxima.
    """
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["subject"], r["game"])].append(r)

    voted = []
    for (subject, game), rs in sorted(groups.items()):
        preds = np.array([int(r["pred"]) for r in rs], dtype=int)
        counts = np.bincount(preds, minlength=n_classes)
        pred = int(np.argmax(counts))
        true_values = {int(r["true"]) for r in rs}
        if len(true_values) != 1:
            raise ValueError(f"Inconsistent true labels for {subject}/{game}: {true_values}")
        voted.append(
            {
                "subject": subject,
                "game": game,
                "true": int(next(iter(true_values))),
                "pred": pred,
                "votes": counts.tolist(),
                "n_channels": len(rs),
            }
        )
    return voted
