from __future__ import annotations

import copy
from pathlib import Path

import pytest

from tabular_compare.config import ConfigError, load_config, validate_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_main_config_enables_four_methods_with_six_candidates_each() -> None:
    config = load_config(PROJECT_ROOT / "configs" / "main.yaml")
    for name in ("decision_tree", "knn", "svm", "bp_mlp"):
        assert config["models"][name]["enabled"] is True
        assert len(config["models"][name]["candidates"]) == 6
    assert config["split"]["seeds"] == [42, 2026, 3407]
    assert config["robustness"]["sigmas"] == [0.10, 0.25, 0.50]


def test_validate_config_rejects_bad_fraction_sum() -> None:
    config = copy.deepcopy(load_config(PROJECT_ROOT / "configs" / "main.yaml"))
    config["split"]["train_fraction"] = 0.80
    with pytest.raises(ConfigError, match="sum to 1"):
        validate_config(config)


def test_validate_config_rejects_more_than_six_candidates() -> None:
    config = copy.deepcopy(load_config(PROJECT_ROOT / "configs" / "main.yaml"))
    candidates = config["models"]["decision_tree"]["candidates"]
    config["models"]["decision_tree"]["candidates"] = [
        {"max_depth": depth} for depth in range(2, 10)
    ]
    assert len(candidates) == 6
    with pytest.raises(ConfigError, match="six-candidate"):
        validate_config(config)


def test_validate_config_rejects_duplicate_seeds() -> None:
    config = copy.deepcopy(load_config(PROJECT_ROOT / "configs" / "main.yaml"))
    config["split"]["seeds"] = [42, 42, 3407]
    with pytest.raises(ConfigError, match="distinct integer seeds"):
        validate_config(config)
