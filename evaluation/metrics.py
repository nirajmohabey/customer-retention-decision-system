"""Classification metrics and optional calibration summaries."""

from __future__ import annotations

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def classification_metrics_at_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict:
    y_pred = (y_score >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def compute_calibration_bins(
    y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10
) -> dict:
    """Mean predicted vs fraction of positives per bin (reliability diagram data)."""
    prob_true, prob_pred = calibration_curve(y_true, y_score, n_bins=n_bins, strategy="uniform")
    return {
        "n_bins": n_bins,
        "mean_predicted_prob": prob_pred.tolist(),
        "fraction_positives": prob_true.tolist(),
    }


def roc_pr_scalar_summary(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    """Scalar AUCs only (full curves bloat metrics.json without adding review value)."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return {
        "roc_auc": float(auc(fpr, tpr)),
        "average_precision": float(average_precision_score(y_true, y_score)),
    }
