"""Model factory and prediction-score extraction for the registered methods."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from tabular_compare.knn import StudentKNN

MODEL_LABELS = {
    "decision_tree": "Decision Tree",
    "knn": "Student KNN",
    "svm": "SVM (RBF)",
    "bp_mlp": "BP-MLP",
}


def _gamma(value: Any) -> str | float:
    if isinstance(value, str):
        if value != "scale":
            raise ValueError(f"Unsupported gamma string: {value}")
        return value
    return float(value)


def build_estimator(
    kind: str, params: dict[str, Any], fixed: dict[str, Any], seed: int
) -> BaseEstimator:
    """Build an unfitted estimator from a registered candidate and fixed config."""
    if kind == "decision_tree":
        return DecisionTreeClassifier(
            criterion=str(fixed["criterion"]),
            splitter=str(fixed["splitter"]),
            max_depth=params["max_depth"],
            random_state=seed,
        )
    if kind == "student_knn":
        return StudentKNN(n_neighbors=int(params["n_neighbors"]))
    if kind == "svm":
        if bool(fixed.get("probability", False)):
            raise ValueError(
                "probability=True is outside the confirmed protocol; "
                "use the default SVC decision_function for ROC-AUC"
            )
        return SVC(
            kernel=str(fixed["kernel"]),
            C=float(params["C"]),
            gamma=_gamma(params["gamma"]),
            shrinking=bool(fixed["shrinking"]),
            cache_size=float(fixed["cache_size"]),
            random_state=seed,
        )
    if kind == "bp_mlp":
        return MLPClassifier(
            hidden_layer_sizes=(int(params["hidden_size"]),),
            activation=str(fixed["activation"]),
            solver=str(fixed["solver"]),
            alpha=float(params["alpha"]),
            batch_size=int(fixed["batch_size"]),
            learning_rate_init=float(fixed["learning_rate_init"]),
            max_iter=int(fixed["max_iter"]),
            shuffle=bool(fixed["shuffle"]),
            random_state=seed,
            tol=float(fixed["tol"]),
            early_stopping=bool(fixed["early_stopping"]),
            validation_fraction=float(fixed["validation_fraction"]),
            n_iter_no_change=int(fixed["n_iter_no_change"]),
        )
    raise ValueError(f"Unknown model kind: {kind}")


def build_pipeline(
    kind: str, params: dict[str, Any], fixed: dict[str, Any], seed: int
) -> Pipeline:
    """Wrap the estimator in a scaler fitted only on the supplied training data."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", build_estimator(kind, params, fixed, seed)),
        ]
    )


def _check_binary_scores(scores: NDArray[np.floating]) -> NDArray[np.float64]:
    result = np.asarray(scores, dtype=np.float64).reshape(-1)
    if not np.isfinite(result).all():
        raise ValueError("Prediction scores must be finite")
    return result


def scores_from_estimator(
    estimator: BaseEstimator, features: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return a positive-class score: probability if available, else margin."""
    if hasattr(estimator, "predict_proba"):
        probabilities = np.asarray(estimator.predict_proba(features))
        if probabilities.ndim != 2 or probabilities.shape[1] != 2:
            raise ValueError("Binary predict_proba must have shape (n_samples, 2)")
        return _check_binary_scores(probabilities[:, 1])
    if hasattr(estimator, "decision_function"):
        margins = np.asarray(estimator.decision_function(features))
        return _check_binary_scores(margins)
    raise TypeError(
        f"{type(estimator).__name__} exposes neither predict_proba nor "
        "decision_function"
    )


def scores_from_pipeline(
    pipeline: Pipeline, raw_features: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return positive-class scores through the fitted preprocessing pipeline."""
    return scores_from_estimator(pipeline, raw_features)


def json_safe_parameters(estimator: BaseEstimator) -> dict[str, Any]:
    """Serialize effective estimator parameters without losing tuple structure."""

    def convert(value: Any) -> Any:
        if isinstance(value, tuple):
            return [convert(item) for item in value]
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {str(key): convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        return value

    return {
        key: convert(value) for key, value in estimator.get_params(deep=False).items()
    }
