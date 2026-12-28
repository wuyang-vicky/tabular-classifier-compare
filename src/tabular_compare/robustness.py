"""Test-time additive Gaussian feature noise on standardized inputs."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

NOISE_TAG = 20261228


def gaussian_noise(
    shape: tuple[int, int], sigma: float, seed: int
) -> NDArray[np.float64]:
    """Draw a reproducible noise matrix shared by every model for a seed/sigma."""
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError("shape must describe a non-empty matrix")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and strictly positive")
    tag = int(round(float(sigma) * 1000))
    if not np.isclose(tag / 1000.0, sigma, atol=1e-12):
        raise ValueError("sigma must be representable to three decimal places")
    sequence = np.random.SeedSequence([int(seed), tag, NOISE_TAG])
    rng = np.random.default_rng(sequence)
    return rng.normal(loc=0.0, scale=float(sigma), size=shape).astype(np.float64)


def perturb_standardized(
    x_scaled: NDArray[np.floating], sigma: float, seed: int
) -> NDArray[np.float64]:
    """Add independent zero-mean Gaussian noise to standardized features."""
    features = np.asarray(x_scaled, dtype=np.float64)
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("x_scaled must be a finite two-dimensional matrix")
    return features + gaussian_noise(
        (features.shape[0], features.shape[1]), sigma, seed
    )


def absolute_degradation(clean_value: float, perturbed_value: float) -> float:
    """Return clean minus perturbed score; larger degradation means less robust."""
    if not np.isfinite(clean_value) or not np.isfinite(perturbed_value):
        raise ValueError("Metric values must be finite")
    return float(clean_value - perturbed_value)
