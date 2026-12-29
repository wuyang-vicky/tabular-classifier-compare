from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from tabular_compare.config import load_config
from tabular_compare.knn import KNN
from tabular_compare.models import (
    build_estimator,
    build_pipeline,
    json_safe_parameters,
    scores_from_pipeline,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_registered_sklearn_estimators_are_built_from_config() -> None:
    config = load_config(PROJECT_ROOT / "configs" / "main.yaml")
    tree_cfg = config["models"]["decision_tree"]
    tree = build_estimator(tree_cfg["kind"], {"max_depth": 4}, tree_cfg["fixed"], 42)
    assert isinstance(tree, DecisionTreeClassifier)
    assert tree.max_depth == 4
    svm_cfg = config["models"]["svm"]
    svm = build_estimator(
        svm_cfg["kind"], {"C": 1.0, "gamma": "scale"}, svm_cfg["fixed"], 42
    )
    assert isinstance(svm, SVC)
    assert svm.probability is not True
    mlp_cfg = config["models"]["bp_mlp"]
    mlp = build_estimator(
        mlp_cfg["kind"], {"hidden_size": 32, "alpha": 0.01}, mlp_cfg["fixed"], 42
    )
    assert mlp.hidden_layer_sizes == (32,)
    assert mlp.early_stopping is True
    assert json_safe_parameters(mlp)["hidden_layer_sizes"] == [32]


def test_pipeline_uses_scaler_and_returns_positive_score() -> None:
    config = load_config(PROJECT_ROOT / "configs" / "main.yaml")
    cfg = config["models"]["decision_tree"]
    pipeline = build_pipeline(cfg["kind"], {"max_depth": 2}, cfg["fixed"], 42)
    features = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    labels = np.array([0, 0, 1, 1])
    pipeline.fit(features, labels)
    assert isinstance(pipeline.named_steps["scaler"], StandardScaler)
    scores = scores_from_pipeline(pipeline, features)
    assert scores.shape == (4,)
    assert np.isfinite(scores).all()


def test_knn_preserves_sklearn_base_and_fits_on_small_data() -> None:
    model = KNN(n_neighbors=3)
    assert isinstance(model, BaseEstimator)
    assert isinstance(model, ClassifierMixin)
    assert clone(model).get_params() == {"n_neighbors": 3}

    features = np.array([[-2.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    labels = np.array([0, 0, 1, 1])
    assert model.fit(features, labels) is model
    assert model.predict(features).tolist() == [0, 0, 1, 1]
    proba = model.predict_proba(features)
    assert proba.shape == (4, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
