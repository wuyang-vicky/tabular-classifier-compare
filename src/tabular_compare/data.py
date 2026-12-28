"""Dataset acquisition, integrity audit and leakage-safe index splits."""

from __future__ import annotations

import hashlib
import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import train_test_split

from tabular_compare.config import resolve_from_root

logger = logging.getLogger(__name__)


class DataError(RuntimeError):
    """Raised when the public dataset is missing, corrupt or unexpected."""


def sha256_file(path: Path) -> str:
    """Return the hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(
    config: dict[str, Any], root: Path, *, force: bool = False
) -> dict[str, Any]:
    """Download the official UCI archive and extract only its two named files."""
    data_cfg = config["data"]
    raw_dir = resolve_from_root(root, data_cfg["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / data_cfg["archive_name"]
    if force or not archive.is_file():
        partial = archive.with_suffix(archive.suffix + ".part")
        request = urllib.request.Request(
            data_cfg["archive_url"],
            headers={"User-Agent": "tabular-classifier-compare/0.1 (course project)"},
        )
        logger.info("Downloading official archive: %s", data_cfg["archive_url"])
        try:
            with (
                urllib.request.urlopen(request, timeout=90) as response,
                partial.open("wb") as output,
            ):
                shutil.copyfileobj(response, output)
            partial.replace(archive)
        except OSError as exc:
            partial.unlink(missing_ok=True)
            raise DataError(f"Failed to download official archive: {exc}") from exc
    archive_hash = sha256_file(archive)
    expected_hash = data_cfg.get("archive_sha256")
    if expected_hash is not None and archive_hash.lower() != expected_hash.lower():
        raise DataError(
            "Archive SHA-256 does not match pinned config: "
            f"expected {expected_hash}, got {archive_hash}"
        )
    wanted = [data_cfg["data_file"], data_cfg["documentation_file"]]
    try:
        with zipfile.ZipFile(archive) as bundle:
            names = bundle.namelist()
            for target_name in wanted:
                matches = [name for name in names if Path(name).name == target_name]
                if len(matches) != 1:
                    raise DataError(
                        f"Expected exactly one archive member {target_name}, "
                        f"found {len(matches)}"
                    )
                target = raw_dir / target_name
                with bundle.open(matches[0]) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
    except zipfile.BadZipFile as exc:
        raise DataError(f"Official archive is not a valid ZIP file: {exc}") from exc
    return {
        "archive_path": str(archive.relative_to(root)),
        "archive_size_bytes": archive.stat().st_size,
        "archive_sha256": archive_hash,
        "data_path": str((raw_dir / data_cfg["data_file"]).relative_to(root)),
        "data_sha256": sha256_file(raw_dir / data_cfg["data_file"]),
        "documentation_sha256": sha256_file(raw_dir / data_cfg["documentation_file"]),
        "source_url": data_cfg["archive_url"],
        "source_page": data_cfg["source_page"],
        "doi": data_cfg["doi"],
        "license": data_cfg["license"],
    }


def _read_raw_frame(config: dict[str, Any], root: Path) -> pd.DataFrame:
    data_cfg = config["data"]
    raw_dir = resolve_from_root(root, data_cfg["raw_dir"])
    data_path = raw_dir / data_cfg["data_file"]
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {data_path}. Run the download-data command first."
        )
    columns = [*data_cfg["feature_names"], "class"]
    try:
        frame = pd.read_csv(
            data_path,
            header=None,
            names=columns,
            skipinitialspace=True,
        )
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DataError(f"Could not parse dataset file {data_path}: {exc}") from exc
    return frame


def load_features_and_labels(
    config: dict[str, Any], root: Path
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Load validated numeric features and map hadron to 0, gamma to 1."""
    data_cfg = config["data"]
    frame = _read_raw_frame(config, root)
    feature_names = list(data_cfg["feature_names"])
    if frame.shape[1] != len(feature_names) + 1:
        raise DataError(
            f"Expected {len(feature_names) + 1} columns, got {frame.shape[1]}"
        )
    class_values = frame["class"].astype(str).str.strip()
    unknown = sorted(set(class_values) - {"g", "h"})
    if unknown:
        raise DataError(f"Unexpected class labels: {unknown}")
    try:
        features = frame[feature_names].astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise DataError(f"Feature columns must be numeric: {exc}") from exc
    if features.isna().any().any():
        raise DataError("Unexpected missing features; stop and review data protocol")
    array = features.to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(array).all():
        raise DataError("Feature matrix contains non-finite values")
    labels = np.where(class_values.to_numpy() == "g", 1, 0).astype(np.int64)
    if labels.shape[0] != array.shape[0]:
        raise DataError("Feature and label row counts differ")
    return array, labels


def audit_dataset(
    config: dict[str, Any], root: Path, download_info: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Compare observed structure with official page metadata and pin a digest."""
    data_cfg = config["data"]
    frame = _read_raw_frame(config, root)
    feature_names = list(data_cfg["feature_names"])
    class_values = frame["class"].astype(str).str.strip()
    numeric = frame[feature_names].apply(pd.to_numeric, errors="coerce")
    expected = data_cfg["expected"]
    counts = {key: int(value) for key, value in class_values.value_counts().items()}
    checks = {
        "row_count": int(frame.shape[0]) == int(expected["rows"]),
        "feature_count": len(feature_names) == int(expected["features"]),
        "positive_count_gamma": counts.get("g", 0) == int(expected["positive_count"]),
        "negative_count_hadron": counts.get("h", 0) == int(expected["negative_count"]),
        "no_missing_values": int(frame.isna().sum().sum()) == 0
        and int(numeric.isna().sum().sum()) == 0,
        "only_declared_labels": set(counts) <= {"g", "h"},
        "all_features_finite": bool(np.isfinite(numeric.to_numpy()).all()),
    }
    raw_dir = resolve_from_root(root, data_cfg["raw_dir"])
    archive_path = raw_dir / data_cfg["archive_name"]
    data_path = raw_dir / data_cfg["data_file"]
    info = download_info or {}
    duplicated_mask = numeric.duplicated(keep=False)
    if duplicated_mask.any():
        grouped_labels = (
            numeric.loc[duplicated_mask]
            .assign(_label=class_values.loc[duplicated_mask])
            .groupby(feature_names, dropna=False)["_label"]
            .nunique()
        )
        duplicate_group_count = int(grouped_labels.size)
        conflicting_duplicate_groups = int((grouped_labels > 1).sum())
    else:
        duplicate_group_count = 0
        conflicting_duplicate_groups = 0
    report: dict[str, Any] = {
        "dataset": data_cfg["name"],
        "uci_id": data_cfg["uci_id"],
        "source_page": data_cfg["source_page"],
        "doi": data_cfg["doi"],
        "license": data_cfg["license"],
        "archive_sha256": info.get(
            "archive_sha256",
            sha256_file(archive_path) if archive_path.is_file() else None,
        ),
        "data_sha256": info.get(
            "data_sha256", sha256_file(data_path) if data_path.is_file() else None
        ),
        "archive_size_bytes": info.get(
            "archive_size_bytes",
            archive_path.stat().st_size if archive_path.is_file() else None,
        ),
        "rows": int(frame.shape[0]),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "class_counts": counts,
        "missing_values_total": int(frame.isna().sum().sum()),
        "duplicate_feature_rows": int(numeric.duplicated().sum()),
        "duplicate_feature_groups": duplicate_group_count,
        "rows_in_duplicate_feature_groups": int(duplicated_mask.sum()),
        "duplicate_feature_groups_with_conflicting_labels": (
            conflicting_duplicate_groups
        ),
        "checks": checks,
        "passed": all(checks.values()),
        "feature_descriptive_stats": {
            name: {
                "min": float(numeric[name].min()),
                "max": float(numeric[name].max()),
                "mean": float(numeric[name].mean()),
                "std": float(numeric[name].std(ddof=0)),
            }
            for name in feature_names
        },
    }
    return report


def make_splits(
    labels: NDArray[np.integer[Any]],
    seed: int,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
) -> dict[str, NDArray[np.int64]]:
    """Create one deterministic stratified 70/15/15-style split."""
    y = np.asarray(labels, dtype=int)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("labels must be a non-empty one-dimensional vector")
    if abs(train_fraction + validation_fraction + test_fraction - 1.0) > 1e-9:
        raise ValueError("split fractions must sum to one")
    indices = np.arange(y.size, dtype=np.int64)
    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_fraction,
        random_state=seed,
        stratify=y,
        shuffle=True,
    )
    validation_relative = validation_fraction / (train_fraction + validation_fraction)
    train_idx, validation_idx = train_test_split(
        train_val_idx,
        test_size=validation_relative,
        random_state=seed,
        stratify=y[train_val_idx],
        shuffle=True,
    )
    result = {
        "train": np.sort(train_idx).astype(np.int64),
        "validation": np.sort(validation_idx).astype(np.int64),
        "test": np.sort(test_idx).astype(np.int64),
    }
    combined = np.concatenate([result["train"], result["validation"], result["test"]])
    if not np.array_equal(np.sort(combined), indices):
        raise RuntimeError("Split indices are not a disjoint partition")
    return result
