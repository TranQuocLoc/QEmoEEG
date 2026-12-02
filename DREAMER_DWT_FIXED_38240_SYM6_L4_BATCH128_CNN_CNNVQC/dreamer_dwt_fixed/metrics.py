from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)


def binary_metrics(y_true, y_pred, p1=None) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    p, r, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1],
        average=None,
        zero_division=0,
    )
    pm, rm, fm, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1],
        average="macro",
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    result = {
        "n_samples": int(y_true.size),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(pm),
        "recall_macro": float(rm),
        "f1_macro": float(fm),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "class_precision": [float(x) for x in p],
        "class_recall": [float(x) for x in r],
        "class_f1": [float(x) for x in f1],
        "class_support": [int(x) for x in support],
        "confusion_matrix": cm.tolist(),
        "roc_auc": None,
        "pr_auc": None,
    }
    if p1 is not None and np.unique(y_true).size == 2:
        p1 = np.asarray(p1, dtype=np.float64)
        result["roc_auc"] = float(roc_auc_score(y_true, p1))
        result["pr_auc"] = float(average_precision_score(y_true, p1))
    return result


def mean_std_metrics(fold_metrics: list[dict]) -> dict:
    keys = (
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "mcc",
        "roc_auc",
        "pr_auc",
    )
    out = {}
    for key in keys:
        values = np.asarray(
            [m[key] for m in fold_metrics if m.get(key) is not None], dtype=np.float64
        )
        out[key] = {
            "mean": float(values.mean()) if values.size else None,
            "std": float(values.std(ddof=1)) if values.size > 1 else 0.0 if values.size else None,
            "n_folds": int(values.size),
        }
    return out
