"""Leakage-safe tuning, frozen-test evaluation and paired noise evaluation."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import re
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import sklearn
import yaml

from tabular_compare.config import enabled_models, resolve_from_root
from tabular_compare.data import load_features_and_labels, make_splits
from tabular_compare.metrics import binary_classification_metrics
from tabular_compare.models import (
    build_pipeline,
    json_safe_parameters,
    scores_from_estimator,
    scores_from_pipeline,
)
from tabular_compare.robustness import gaussian_noise

logger = logging.getLogger(__name__)


def utc_now() -> str:
    """Return an ISO timestamp with the local timezone offset."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a readable JSON record atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def _git_commit(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            check=False,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def collect_environment(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Record software, hardware and thread settings alongside every run."""
    packages = {}
    for name in (
        "numpy",
        "pandas",
        "scikit-learn",
        "matplotlib",
        "PyYAML",
        "psutil",
        "pytest",
        "ruff",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    memory = psutil.virtual_memory()
    return {
        "timestamp": utc_now(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "python_executable": os.sys.executable,
        "cpu_logical_count": psutil.cpu_count(logical=True),
        "cpu_physical_count": psutil.cpu_count(logical=False),
        "cpu_model": platform.processor(),
        "memory_total_bytes": int(memory.total),
        "packages": packages,
        "thread_environment": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "PYTHONHASHSEED",
            )
        },
        "configured_threads": int(config["runtime"]["threads"]),
        "device": "cpu",
        "git_commit": _git_commit(root),
        "sklearn_version_runtime": sklearn.__version__,
        "run_timezone": datetime.now().astimezone().tzinfo.tzname(None),
    }


def _training_diagnostics(kind: str, estimator: Any) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {}
    for attribute in ("n_iter_", "n_support_", "best_validation_score_"):
        if hasattr(estimator, attribute):
            value = getattr(estimator, attribute)
            if isinstance(value, np.ndarray):
                diagnostics[attribute] = value.tolist()
            elif isinstance(value, np.generic):
                diagnostics[attribute] = value.item()
            else:
                diagnostics[attribute] = value
    return diagnostics


class ExperimentRunner:
    """Execute registered candidates without touching the test set during tuning."""

    def __init__(
        self,
        config: dict[str, Any],
        root: Path,
        run_name: str,
        requested_models: list[str],
        *,
        scope: str,
        resume: bool = False,
    ) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_name):
            raise ValueError("run_name must be a simple ASCII file-name token")
        available = enabled_models(config)
        unknown = [name for name in requested_models if name not in available]
        if unknown or not requested_models:
            raise ValueError(
                f"Requested models must be a non-empty subset of {available}; "
                f"got {requested_models}"
            )
        if len(set(requested_models)) != len(requested_models):
            raise ValueError("requested_models contains duplicates")
        self.config = config
        self.root = root
        self.run_name = run_name
        self.requested_models = list(requested_models)
        self.scope = scope
        self.results_root = resolve_from_root(root, config["runtime"]["results_root"])
        self.run_dir = self.results_root / run_name
        self.raw_dir = self.run_dir / "raw"
        self.robustness_dir = self.run_dir / "robustness"
        self.figure_dir = self.run_dir / "figures"
        self.summary_dir = self.run_dir / "summary"
        if self.run_dir.exists() and any(self.run_dir.iterdir()) and not resume:
            raise FileExistsError(
                f"Run directory already exists: {self.run_dir}. Use --resume or "
                "choose a new run name."
            )
        for directory in (
            self.raw_dir,
            self.robustness_dir,
            self.figure_dir,
            self.summary_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        manifest_path = self.run_dir / "manifest.json"
        if resume and manifest_path.is_file():
            self.manifest = read_json(manifest_path)
            if self.manifest["requested_models"] != self.requested_models:
                raise ValueError("Cannot resume with a different requested model list")
        else:
            self.manifest = {
                "run_name": run_name,
                "scope": scope,
                "status": "running",
                "created_at": utc_now(),
                "updated_at": utc_now(),
                "requested_models": self.requested_models,
                "enabled_models": available,
                "missing_from_run": [
                    name for name in available if name not in requested_models
                ],
                "completed_model_seed_runs": [],
                "failed_models": [],
                "config_file": str(
                    Path(config.get("_config_path", "configs/main.yaml"))
                ),
            }
            write_json(manifest_path, self.manifest)
            (self.run_dir / "config.snapshot.yaml").write_text(
                yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            write_json(
                self.run_dir / "environment.json",
                collect_environment(root, config),
            )
        self.manifest_path = manifest_path
        self._file_handler = logging.FileHandler(
            self.run_dir / "run.log", encoding="utf-8"
        )
        self._file_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
        logger.addHandler(self._file_handler)
        logger.setLevel(logging.INFO)

    def close(self) -> None:
        """Detach this run's log file."""
        logger.removeHandler(self._file_handler)
        self._file_handler.close()

    def _save_manifest(self) -> None:
        self.manifest["updated_at"] = utc_now()
        write_json(self.manifest_path, self.manifest)

    def run(self) -> dict[str, Any]:
        """Run all requested methods and seeds; failures are preserved as evidence."""
        try:
            return self._run_all()
        finally:
            self.close()

    def _run_all(self) -> dict[str, Any]:
        logger.info(
            "Starting run=%s scope=%s models=%s",
            self.run_name,
            self.scope,
            self.requested_models,
        )
        features, labels = load_features_and_labels(self.config, self.root)
        seeds = [int(seed) for seed in self.config["split"]["seeds"]]
        split_cfg = self.config["split"]
        successful: set[str] = set()
        for seed in seeds:
            splits = make_splits(
                labels,
                seed,
                float(split_cfg["train_fraction"]),
                float(split_cfg["validation_fraction"]),
                float(split_cfg["test_fraction"]),
            )
            split_dir = self.run_dir / "splits"
            split_dir.mkdir(parents=True, exist_ok=True)
            for part, indices in splits.items():
                np.save(split_dir / f"seed_{seed}_{part}.npy", indices)
            train_x, train_y = features[splits["train"]], labels[splits["train"]]
            val_x, val_y = (
                features[splits["validation"]],
                labels[splits["validation"]],
            )
            test_x, test_y = (
                features[splits["test"]],
                labels[splits["test"]],
            )
            logger.info(
                "Seed %d split sizes: train=%d validation=%d test=%d",
                seed,
                train_y.size,
                val_y.size,
                test_y.size,
            )
            for name in self.requested_models:
                run_key = f"{name}/seed_{seed}"
                if run_key in self.manifest["completed_model_seed_runs"]:
                    selected_file = (
                        self.raw_dir / name / f"seed_{seed}" / "selected.json"
                    )
                    if selected_file.is_file():
                        successful.add(run_key)
                        logger.info("Already completed; skipping %s", run_key)
                        continue
                selected_path = self._run_model_seed(
                    name,
                    seed,
                    train_x,
                    train_y,
                    val_x,
                    val_y,
                    test_x,
                    test_y,
                    splits["test"],
                )
                if selected_path is not None:
                    successful.add(run_key)
                    if run_key not in self.manifest["completed_model_seed_runs"]:
                        self.manifest["completed_model_seed_runs"].append(run_key)
                elif name not in self.manifest["failed_models"]:
                    self.manifest["failed_models"].append(name)
                self._save_manifest()
        expected = {
            f"{name}/seed_{seed}" for name in self.requested_models for seed in seeds
        }
        complete_requested = expected <= successful
        missing_enabled = [
            name
            for name in enabled_models(self.config)
            if name not in self.requested_models
        ]
        if (
            complete_requested
            and not missing_enabled
            and not self.manifest["failed_models"]
        ):
            self.manifest["status"] = "complete"
        else:
            self.manifest["status"] = "partial"
        self.manifest["finished_at"] = utc_now()
        self._save_manifest()
        logger.info(
            "Finished status=%s completed=%d/%d failed_models=%s",
            self.manifest["status"],
            len(successful),
            len(expected),
            self.manifest["failed_models"],
        )
        return self.manifest

    def _run_model_seed(
        self,
        name: str,
        seed: int,
        train_x: np.ndarray,
        train_y: np.ndarray,
        val_x: np.ndarray,
        val_y: np.ndarray,
        test_x: np.ndarray,
        test_y: np.ndarray,
        test_indices: np.ndarray,
    ) -> Path | None:
        model_cfg = self.config["models"][name]
        kind = str(model_cfg["kind"])
        fixed = dict(model_cfg.get("fixed", {}))
        selection_metric = str(self.config["tuning"]["selection_metric"])
        model_raw_dir = self.raw_dir / name / f"seed_{seed}"
        model_raw_dir.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        fitted_pipelines: dict[int, Any] = {}
        for index, params in enumerate(model_cfg["candidates"]):
            candidate_path = model_raw_dir / f"candidate_{index:02d}.json"
            if candidate_path.is_file():
                records.append(read_json(candidate_path))
                continue
            logger.info(
                "Fitting %s seed=%d candidate=%d params=%s", name, seed, index, params
            )
            record: dict[str, Any] = {
                "model": name,
                "kind": kind,
                "seed": seed,
                "candidate_index": index,
                "params": dict(params),
                "started_at": utc_now(),
            }
            pipeline = build_pipeline(kind, dict(params), fixed, seed)
            record["actual_parameters"] = json_safe_parameters(
                pipeline.named_steps["model"]
            )
            start = time.perf_counter()
            try:
                pipeline.fit(train_x, train_y)
                fit_seconds = time.perf_counter() - start
                validation_pred = np.asarray(pipeline.predict(val_x), dtype=int)
                validation_scores = scores_from_pipeline(pipeline, val_x)
                validation_metrics = binary_classification_metrics(
                    val_y, validation_pred, validation_scores
                )
                record.update(
                    {
                        "status": "ok",
                        "fit_seconds": float(fit_seconds),
                        "validation_metrics": validation_metrics,
                        "training_diagnostics": _training_diagnostics(
                            kind, pipeline.named_steps["model"]
                        ),
                        "finished_at": utc_now(),
                    }
                )
            except Exception as exc:  # preserve every failed fit as evidence
                fit_seconds = time.perf_counter() - start
                logger.exception(
                    "Candidate failed %s seed=%d candidate=%d", name, seed, index
                )
                record.update(
                    {
                        "status": "failed",
                        "fit_seconds": float(fit_seconds),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "finished_at": utc_now(),
                    }
                )
                write_json(candidate_path, record)
                records.append(record)
                continue
            write_json(candidate_path, record)
            records.append(record)
            fitted_pipelines[index] = pipeline
        successful = [
            record
            for record in records
            if record.get("status") == "ok"
            and selection_metric in record.get("validation_metrics", {})
        ]
        if not successful:
            logger.error("No successful candidate for %s seed=%d", name, seed)
            return None
        # max() keeps the first record on exact ties; candidates run simple-to-complex.
        best = max(
            successful,
            key=lambda record: record["validation_metrics"][selection_metric],
        )
        logger.info(
            "Selected %s seed=%d candidate=%d validation_%s=%.6f",
            name,
            seed,
            best["candidate_index"],
            selection_metric,
            best["validation_metrics"][selection_metric],
        )
        best_index = best["candidate_index"]
        if best_index not in fitted_pipelines:
            raise RuntimeError(
                "Cannot restore the selected fitted model from a previous process; "
                "use a new run directory to preserve the no-refit protocol."
            )
        pipeline = fitted_pipelines[best_index]
        repeats = int(self.config["evaluation"]["inference_repeats"])
        inference_times: list[float] = []
        test_pred = None
        for _ in range(repeats):
            start = time.perf_counter()
            test_pred = np.asarray(pipeline.predict(test_x), dtype=int)
            inference_times.append(time.perf_counter() - start)
        if test_pred is None:
            raise RuntimeError("Inference repeats must be at least one")
        test_scores = scores_from_pipeline(pipeline, test_x)
        test_metrics = binary_classification_metrics(test_y, test_pred, test_scores)
        selected_record = {
            "model": name,
            "kind": kind,
            "seed": seed,
            "chosen_candidate_index": best["candidate_index"],
            "chosen_params": best["params"],
            "actual_parameters": best["actual_parameters"],
            "selection_metric": selection_metric,
            "validation_seconds_metric": best["validation_metrics"],
            "training_fit_seconds": best["fit_seconds"],
            "training_diagnostics": best.get("training_diagnostics", {}),
            "inference_repeats": repeats,
            "inference_times_seconds": inference_times,
            "inference_time_seconds": float(statistics.median(inference_times)),
            "test_metrics": test_metrics,
            "test_size": int(test_y.size),
            "timestamp": utc_now(),
        }
        selected_path = model_raw_dir / "selected.json"
        write_json(selected_path, selected_record)
        predictions_dir = self.raw_dir / "predictions"
        predictions_dir.mkdir(parents=True, exist_ok=True)
        prediction_path = predictions_dir / f"{name}_seed_{seed}.csv"
        prediction_frame = pd.DataFrame(
            {
                "sample_index": test_indices,
                "y_true": np.asarray(test_y, dtype=int),
                "y_pred": test_pred,
                "y_score": test_scores,
            }
        )
        prediction_frame.to_csv(prediction_path, index=False, encoding="utf-8")
        if bool(self.config["robustness"].get("enabled", False)):
            self._run_noise_evaluations(
                name,
                kind,
                seed,
                pipeline,
                test_x,
                test_y,
                test_metrics,
            )
        return selected_path

    def _run_noise_evaluations(
        self,
        name: str,
        kind: str,
        seed: int,
        pipeline: Any,
        test_x: np.ndarray,
        test_y: np.ndarray,
        clean_metrics: dict[str, Any],
    ) -> None:
        scaler = pipeline.named_steps["scaler"]
        estimator = pipeline.named_steps["model"]
        scaled_test = np.asarray(scaler.transform(test_x), dtype=np.float64)
        for sigma in self.config["robustness"]["sigmas"]:
            sigma_value = float(sigma)
            sigma_tag = f"{sigma_value:.2f}"
            noise_path = (
                self.robustness_dir / name / f"seed_{seed}" / f"sigma_{sigma_tag}.json"
            )
            if noise_path.is_file():
                continue
            logger.info("Noise evaluation %s seed=%d sigma=%s", name, seed, sigma_tag)
            noise = gaussian_noise(scaled_test.shape, sigma_value, seed)
            perturbed = scaled_test + noise
            noisy_pred = np.asarray(estimator.predict(perturbed), dtype=int)
            noisy_scores = scores_from_estimator(estimator, perturbed)
            noisy_metrics = binary_classification_metrics(
                test_y, noisy_pred, noisy_scores
            )
            write_json(
                noise_path,
                {
                    "model": name,
                    "kind": kind,
                    "seed": seed,
                    "sigma": sigma_value,
                    "noise_distribution": "gaussian",
                    "noise_location": "standardized_features_after_training_scaler",
                    "noise_unit": "training_standard_deviations",
                    "noise_matrix_sha256": hashlib.sha256(noise.tobytes()).hexdigest(),
                    "test_size": int(test_y.size),
                    "perturbed_predictions_saved": False,
                    "metrics": noisy_metrics,
                    "clean_metrics": clean_metrics,
                    "timestamp": utc_now(),
                },
            )
