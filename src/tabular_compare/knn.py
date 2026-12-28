"""Student-owned KNN interface.

D5 of the confirmed plan assigns the KNN core implementation to the student.
AI assistance must not fill in this algorithm and then describe it as the
student's independent work. The stub exists only so the experiment registry and
conformance tests can be prepared before the student implements the class.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, ClassifierMixin


class StudentKNN(ClassifierMixin, BaseEstimator):
    """KNN classifier to be implemented by the student under the D5 contract."""

    def __init__(self, n_neighbors: int = 5) -> None:
        self.n_neighbors = n_neighbors

    def fit(self, X: NDArray[np.float64], y: NDArray[np.integer[Any]]) -> StudentKNN:
        """Store validated training data under the D5 behaviour contract."""
        raise NotImplementedError(
            "D5: the student must implement the KNN core personally; "
            "see docs/knn_contract.md and tests/student/test_knn_contract.py"
        )

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.integer[Any]]:
        """Predict binary labels by equal-weight majority vote."""
        raise NotImplementedError(
            "D5: StudentKNN.predict is intentionally left for the student"
        )

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return class proportions among the selected neighbours."""
        raise NotImplementedError(
            "D5: StudentKNN.predict_proba is intentionally left for the student"
        )
