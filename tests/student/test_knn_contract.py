"""D5 conformance checks for the student-owned KNN core.

These checks deliberately skip while StudentKNN is the unimplemented AI-prepared
stub. After the student writes the core, every test here must run and pass.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from tabular_compare.knn import StudentKNN

pytestmark = pytest.mark.student_contract


@pytest.fixture
def require_student_implementation() -> None:
    try:
        StudentKNN(n_neighbors=1).fit(np.zeros((4, 1)), np.array([0, 0, 1, 1]))
    except NotImplementedError:
        pytest.skip(
            "D5: StudentKNN is still the AI-prepared stub; the student must "
            "implement the KNN core personally, then rerun tests/student."
        )


def test_hand_computable_k1_and_k3_neighbour_votes(
    require_student_implementation: None,
) -> None:
    train_x = np.array([[0.0], [1.0], [2.0], [10.0]])
    train_y = np.array([0, 0, 1, 1])
    query = np.array([[0.9], [8.0]])
    k1 = StudentKNN(n_neighbors=1).fit(train_x, train_y)
    assert k1.predict(query).tolist() == [0, 1]
    k3 = StudentKNN(n_neighbors=3).fit(train_x, train_y)
    assert k3.predict(query).tolist() == [0, 1]
    probabilities = k3.predict_proba(query)
    assert probabilities.shape == (2, 2)
    assert np.allclose(probabilities, np.array([[2 / 3, 1 / 3], [1 / 3, 2 / 3]]))
    assert np.allclose(probabilities.sum(axis=1), 1.0)


@pytest.mark.parametrize("k", [1, 3, 5, 7])
def test_matches_sklearn_reference_for_continuous_euclidean_features(
    k: int, require_student_implementation: None
) -> None:
    rng = np.random.default_rng(2026 + k)
    x_train = rng.normal(size=(80, 3))
    x_query = rng.normal(size=(25, 3))
    y_train = (x_train[:, 0] - 0.4 * x_train[:, 2] > 0).astype(int)
    scaler = StandardScaler().fit(x_train)
    train_scaled = scaler.transform(x_train)
    query_scaled = scaler.transform(x_query)
    student = StudentKNN(n_neighbors=k).fit(train_scaled, y_train)
    reference = KNeighborsClassifier(
        n_neighbors=k,
        weights="uniform",
        metric="euclidean",
        algorithm="brute",
    ).fit(train_scaled, y_train)
    assert np.array_equal(
        student.predict(query_scaled), reference.predict(query_scaled)
    )
    assert np.allclose(
        student.predict_proba(query_scaled),
        reference.predict_proba(query_scaled),
        atol=1e-12,
        rtol=0.0,
    )


def test_training_row_permutation_does_not_change_predictions_without_ties(
    require_student_implementation: None,
) -> None:
    rng = np.random.default_rng(3407)
    x_train = rng.normal(size=(60, 2))
    y_train = (x_train[:, 0] > 0).astype(int)
    query = rng.normal(size=(15, 2))
    order = rng.permutation(len(x_train))
    original = StudentKNN(n_neighbors=3).fit(x_train, y_train)
    permuted = StudentKNN(n_neighbors=3).fit(x_train[order], y_train[order])
    assert np.array_equal(original.predict(query), permuted.predict(query))
    assert np.allclose(original.predict_proba(query), permuted.predict_proba(query))


@pytest.mark.parametrize("bad_k", [0, -1, 2, 5])
def test_invalid_k_is_rejected(
    bad_k: int, require_student_implementation: None
) -> None:
    train_x = np.array([[0.0], [1.0], [2.0], [3.0]])
    train_y = np.array([0, 0, 1, 1])
    with pytest.raises(ValueError):
        StudentKNN(n_neighbors=bad_k).fit(train_x, train_y)


@pytest.mark.parametrize(
    "bad_x",
    [
        np.array([1.0, 2.0]),
        np.array([[1.0, np.nan], [2.0, 3.0]]),
    ],
)
def test_invalid_training_features_are_rejected(
    bad_x: np.ndarray, require_student_implementation: None
) -> None:
    with pytest.raises(ValueError):
        StudentKNN(n_neighbors=1).fit(bad_x, np.array([0, 1]))
