from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from tabular_compare.config import load_config
from tabular_compare.experiments import ExperimentRunner
from tabular_compare.reporting import summarize_run

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_tiny_tree_experiment_is_end_to_end_and_uses_real_records(
    tmp_path: Path,
) -> None:
    """Fast synthetic smoke test: data -> split -> tune -> test -> noise -> report."""
    config = copy.deepcopy(load_config(PROJECT_ROOT / "configs" / "main.yaml"))
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    rng = np.random.default_rng(7)
    features = rng.normal(size=(150, 4))
    labels = (
        features[:, 0] + 0.5 * features[:, 1] + rng.normal(scale=0.3, size=150) > 0
    ).astype(int)
    frame = pd.DataFrame(features, columns=["f1", "f2", "f3", "f4"])
    frame["class"] = np.where(labels == 1, "g", "h")
    frame.to_csv(raw_dir / "toy.data", header=False, index=False)
    config["data"]["raw_dir"] = str(raw_dir)
    config["data"]["data_file"] = "toy.data"
    config["data"]["feature_names"] = ["f1", "f2", "f3", "f4"]
    for name in ("knn", "svm", "bp_mlp"):
        config["models"][name]["enabled"] = False
    config["models"]["decision_tree"]["candidates"] = [
        {"max_depth": 1},
        {"max_depth": 3},
    ]
    config["robustness"]["sigmas"] = [0.10]
    config["evaluation"]["inference_repeats"] = 1
    config["runtime"]["results_root"] = str(tmp_path / "results")
    runner = ExperimentRunner(
        config,
        PROJECT_ROOT,
        "tiny_smoke",
        ["decision_tree"],
        scope="provisional",
    )
    manifest = runner.run()
    assert manifest["status"] == "complete"
    run_dir = runner.run_dir
    selected = list((run_dir / "raw").glob("*/seed_*/selected.json"))
    assert len(selected) == 3
    noise_records = list((run_dir / "robustness").glob("*/seed_*/sigma_*.json"))
    assert len(noise_records) == 3
    outputs = summarize_run(run_dir)
    assert outputs["results_summary.md"].is_file()
    assert outputs["model_summary.csv"].is_file()
    assert outputs["robustness_summary.csv"].is_file()
    assert outputs["test_metrics.png"].is_file()
    assert outputs["robustness_f1_macro.png"].is_file()
