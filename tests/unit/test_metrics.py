from __future__ import annotations

import numpy as np
import pytest

from tabular_compare.metrics import (
    binary_classification_metrics,
    mean_and_sample_std,
)


def test_perfect_predictions_give_unit_scores() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    metrics = binary_classification_metrics(y_true, y_pred, scores)
    assert metrics["f1_macro"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["f1_positive"] == pytest.approx(1.0)
    assert (metrics["true_positive"], metrics["false_positive"]) == (2, 0)


def test_confusion_metrics_match_hand_calculation() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 0])
    scores = np.array([0.1, 0.4, 0.8, 0.3])
    metrics = binary_classification_metrics(y_true, y_pred, scores)
    assert metrics["f1_macro"] == pytest.approx(0.5)
    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["precision_positive"] == pytest.approx(0.5)
    assert metrics["recall_positive"] == pytest.approx(0.5)
    assert metrics["true_negative"] == 1
    assert metrics["false_positive"] == 1
    assert metrics["false_negative"] == 1
    assert metrics["true_positive"] == 1


@pytest.mark.parametrize(
    ("truth", "prediction", "message"),
    [
        (np.array([]), np.array([]), "must not be empty"),
        (np.array([0, 1]), np.array([0]), "same length"),
        (np.array([0, 2]), np.array([0, 1]), "binary labels"),
        (np.array([0, 1]), np.array([0, 2]), "binary labels"),
    ],
)
def test_invalid_vectors_are_rejected(
    truth: np.ndarray, prediction: np.ndarray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        binary_classification_metrics(truth, prediction, prediction.astype(float))


def test_auc_rejects_single_class_truth() -> None:
    with pytest.raises(ValueError, match="both binary classes"):
        binary_classification_metrics(
            np.array([1, 1, 1]), np.array([1, 0, 1]), np.array([0.9, 0.2, 0.8])
        )


def test_mean_and_sample_standard_deviation_use_ddof_one() -> None:
    mean, std = mean_and_sample_std([1.0, 2.0, 3.0])
    assert mean == pytest.approx(2.0)
    assert std == pytest.approx(1.0)
    with pytest.raises(ValueError, match="At least one"):
        mean_and_sample_std([])
