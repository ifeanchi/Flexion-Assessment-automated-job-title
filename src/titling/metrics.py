"""Evaluation metrics.

The levels are ordered, so accuracy alone is the wrong lens: rating a master as
expert is a small miss and rating them as novice is a serious one. Quadratic
weighted kappa and the severe-error rate both reflect that.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score


def level_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    """`y_true` holds level ranks 0..3; `probabilities` has shape (n, 4)."""
    y_pred = probabilities.argmax(axis=1)
    error = np.abs(y_pred - y_true)
    return {
        "accuracy": float((error == 0).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2, 3], zero_division=0)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=[0, 1, 2, 3])),
        "mae": float(error.mean()),
        # Off by two or more levels, e.g. an expert rated novice.
        "severe_error_rate": float((error >= 2).mean()),
        "ece": expected_calibration_error(y_true, probabilities),
    }


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    """Gap between stated confidence and observed accuracy, averaged over bins.

    0.0 means that of the predictions made with 80% confidence, 80% are right.
    """
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == y_true
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > low) & (confidence <= high)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def sufficiency_metrics(sufficient: np.ndarray, p_sufficient: np.ndarray) -> dict[str, float]:
    predicted = p_sufficient >= 0.5
    return {
        "sufficiency_accuracy": float((predicted == sufficient).mean()),
        # F1 for the rare class we care about: narratives that cannot be rated.
        "unrateable_f1": float(f1_score(~sufficient, ~predicted, zero_division=0)),
    }


def confusion(y_true: np.ndarray, y_pred: np.ndarray, size: int = 4) -> list[list[int]]:
    matrix = np.zeros((size, size), dtype=int)
    for t, p in zip(y_true, y_pred):
        matrix[t, p] += 1
    return matrix.tolist()
