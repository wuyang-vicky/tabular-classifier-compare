from __future__ import annotations

import numpy as np
import pytest

from tabular_compare.robustness import (
    absolute_degradation,
    gaussian_noise,
    perturb_standardized,
)


def test_noise_is_reproducible_for_a_seed() -> None:
    first = gaussian_noise((20, 3), 0.25, 42)
    second = gaussian_noise((20, 3), 0.25, 42)
    other_seed = gaussian_noise((20, 3), 0.25, 43)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other_seed)


def test_noise_has_expected_scale_on_a_large_sample() -> None:
    noise = gaussian_noise((100_000, 2), 0.25, 42)
    assert abs(float(noise.mean())) < 0.01
    assert abs(float(noise.std()) - 0.25) < 0.01


def test_perturbation_only_adds_the_same_reproducible_noise() -> None:
    features = np.arange(18, dtype=float).reshape(6, 3) / 10.0
    perturbed = perturb_standardized(features, 0.10, 2026)
    expected = features + gaussian_noise((6, 3), 0.10, 2026)
    assert np.allclose(perturbed, expected)
    assert np.allclose(perturbed - features, expected - features)


@pytest.mark.parametrize("sigma", [0.0, -0.1, float("nan")])
def test_invalid_sigma_is_rejected(sigma: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        gaussian_noise((4, 2), sigma, 42)


def test_degradation_is_clean_minus_perturbed() -> None:
    assert absolute_degradation(0.8, 0.65) == pytest.approx(0.15)
    assert absolute_degradation(0.65, 0.8) == pytest.approx(-0.15)
    with pytest.raises(ValueError, match="finite"):
        absolute_degradation(float("nan"), 0.5)
