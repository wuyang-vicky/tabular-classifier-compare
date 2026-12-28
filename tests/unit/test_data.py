from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tabular_compare.config import load_config
from tabular_compare.data import DataError, load_features_and_labels, make_splits

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_splits_are_deterministic_disjoint_and_stratified() -> None:
    labels = np.array([0] * 600 + [1] * 400)
    splits = make_splits(labels, 42, 0.70, 0.15, 0.15)
    again = make_splits(labels, 42, 0.70, 0.15, 0.15)
    for part in ("train", "validation", "test"):
        assert np.array_equal(splits[part], again[part])
    assert len(splits["train"]) == 700
    assert len(splits["validation"]) == 150
    assert len(splits["test"]) == 150
    combined = np.concatenate(list(splits.values()))
    assert np.array_equal(np.sort(combined), np.arange(1000))
    for indices in splits.values():
        positive_rate = float(labels[indices].mean())
        assert positive_rate == pytest.approx(0.4, abs=0.03)


def test_different_seed_changes_partition() -> None:
    labels = np.array([0, 1] * 100)
    first = make_splits(labels, 42, 0.70, 0.15, 0.15)
    second = make_splits(labels, 2026, 0.70, 0.15, 0.15)
    assert not np.array_equal(first["test"], second["test"])


def test_load_features_maps_gamma_to_one_and_hadron_to_zero(
    tmp_path: Path,
) -> None:
    config = load_config(PROJECT_ROOT / "configs" / "main.yaml")
    config["data"]["raw_dir"] = str(tmp_path)
    config["data"]["data_file"] = "toy.data"
    frame = pd.DataFrame(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, " h "],
            [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, "g"],
        ]
    )
    frame.to_csv(tmp_path / "toy.data", header=False, index=False)
    features, labels = load_features_and_labels(config, PROJECT_ROOT)
    assert features.shape == (2, 10)
    assert features.dtype == np.float64
    assert labels.tolist() == [0, 1]


def test_load_features_rejects_missing_values(tmp_path: Path) -> None:
    config = load_config(PROJECT_ROOT / "configs" / "main.yaml")
    config["data"]["raw_dir"] = str(tmp_path)
    config["data"]["data_file"] = "bad.data"
    frame = pd.DataFrame([[1.0] * 10 + ["g"], [2.0] * 9 + [None, "h"]])
    frame.to_csv(tmp_path / "bad.data", header=False, index=False)
    with pytest.raises(DataError, match="missing"):
        load_features_and_labels(config, PROJECT_ROOT)
