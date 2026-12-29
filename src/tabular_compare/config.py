"""Load and validate versioned experiment configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

MODEL_ORDER = ("decision_tree", "knn", "svm", "bp_mlp")


class ConfigError(ValueError):
    """Raised when a configuration file violates the experiment contract."""


def project_root() -> Path:
    """Return the repository root inferred from this source file."""
    return Path(__file__).resolve().parents[2]


def resolve_from_root(root: Path, value: str | Path) -> Path:
    """Resolve a configured relative path against the repository root."""
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML configuration and validate core invariants."""
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"Configuration file not found: {config_path}")
    try:
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ConfigError(f"Configuration root must be a mapping: {config_path}")
    validate_config(loaded)
    return loaded


def validate_config(config: dict[str, Any]) -> None:
    """Check the fixed protocol declared in the confirmed experiment plan."""
    for section in ("data", "split", "models", "tuning", "robustness"):
        if section not in config or not isinstance(config[section], dict):
            raise ConfigError(f"Missing mapping section: {section}")
    split = config["split"]
    fractions = [
        split.get("train_fraction"),
        split.get("validation_fraction"),
        split.get("test_fraction"),
    ]
    if any(not isinstance(value, (int, float)) for value in fractions):
        raise ConfigError("All split fractions must be numeric")
    if any(value <= 0 or value >= 1 for value in fractions):
        raise ConfigError("Each split fraction must lie strictly between 0 and 1")
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ConfigError(f"Split fractions must sum to 1, got {sum(fractions)}")
    seeds = split.get("seeds")
    if (
        not isinstance(seeds, list)
        or len(seeds) != 3
        or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ConfigError("Exactly three distinct integer seeds are required")
    models = config["models"]
    enabled = []
    for name in MODEL_ORDER:
        model = models.get(name)
        if not isinstance(model, dict):
            raise ConfigError(f"Missing model definition: {name}")
        if not model.get("enabled", False):
            continue
        candidates = model.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ConfigError(f"Model {name} has no candidate configurations")
        if len(candidates) > 6:
            raise ConfigError(f"Model {name} exceeds the six-candidate budget")
        serialized = [repr(sorted(candidate.items())) for candidate in candidates]
        if len(set(serialized)) != len(serialized):
            raise ConfigError(f"Model {name} repeats a candidate configuration")
        enabled.append(name)
    if not enabled:
        raise ConfigError("At least one model must be enabled")
    sigmas = config["robustness"].get("sigmas")
    if not isinstance(sigmas, list) or not sigmas:
        raise ConfigError("Robustness sigmas must be a non-empty list")
    if any(
        isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or sigma <= 0
        for sigma in sigmas
    ):
        raise ConfigError("Every robustness sigma must be a positive number")


def enabled_models(config: dict[str, Any]) -> list[str]:
    """Return enabled model names in their canonical order."""
    return [
        name for name in MODEL_ORDER if config["models"][name].get("enabled", False)
    ]
