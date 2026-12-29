"""Binary classification metrics with one explicit positive-class convention."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def validate_binary_vectors(
    y_true: NDArray[np.integer[Any]],
    values: NDArray[np.floating[Any]] | NDArray[np.integer[Any]],
    name: str,
) -> None:
    """Validate a one-dimensional binary vector and its length."""
    if y_true.ndim != 1 or values.ndim != 1:
        raise ValueError("y_true and predicted values must be one-dimensional")
    if y_true.shape[0] != values.shape[0]:
        raise ValueError("y_true and predicted values must have the same length")
    if y_true.shape[0] == 0:
        raise ValueError("Metric inputs must not be empty")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true must contain only binary labels 0 and 1")
    if name == "y_pred" and not np.isin(values, [0, 1]).all():
        raise ValueError("y_pred must contain only binary labels 0 and 1")


def binary_classification_metrics(
    y_true: NDArray[np.integer[Any]],
    y_pred: NDArray[np.integer[Any]],
    y_score: NDArray[np.floating[Any]],
) -> dict[str, float | int]:
    """Compute primary and diagnostic metrics for binary classification.

    Positive label is 1. F1 uses hard predictions; ROC-AUC uses continuous
    scores. Standard deviations are not computed here.
    """
    y_true_array = np.asarray(y_true, dtype=int)
    pred_array = np.asarray(y_pred, dtype=int)
    score_array = np.asarray(y_score, dtype=float)
    validate_binary_vectors(y_true_array, pred_array, "y_pred")
    validate_binary_vectors(y_true_array, score_array, "y_score")
    if not np.isfinite(score_array).all():
        raise ValueError("y_score must contain only finite values")
    if np.unique(y_true_array).size != 2:
        raise ValueError("ROC-AUC requires both binary classes in y_true")
    matrix = confusion_matrix(y_true_array, pred_array, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    return {
        "f1_macro": float(
            f1_score(y_true_array, pred_array, labels=[0, 1], average="macro")
        ),
        "roc_auc": float(roc_auc_score(y_true_array, score_array)),
        "f1_positive": float(
            f1_score(y_true_array, pred_array, pos_label=1, zero_division=0)
        ),
        "precision_positive": float(
            precision_score(y_true_array, pred_array, pos_label=1, zero_division=0)
        ),
        "recall_positive": float(
            recall_score(y_true_array, pred_array, pos_label=1, zero_division=0)
        ),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
    }


def mean_and_sample_std(values: list[float]) -> tuple[float, float]:
    """Return mean and sample standard deviation (ddof=1), never population std."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("At least one value is required")
    mean = float(np.mean(array))
    std = float(np.std(array, ddof=1)) if array.size > 1 else float("nan")
    return mean, std
