from __future__ import annotations

import numpy as np

from titling.calibration import TemperatureCalibrator
from titling.metrics import expected_calibration_error, level_metrics


def overconfident(n=4000, seed=0):
    """Predictions that claim 97% confidence but are right 70% of the time."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, size=n)
    predicted = np.where(rng.random(n) < 0.7, y, (y + 1) % 4)
    probabilities = np.full((n, 4), 0.01)
    probabilities[np.arange(n), predicted] = 0.97
    return y, probabilities


def test_temperature_scaling_fixes_overconfidence_without_changing_predictions():
    y, probabilities = overconfident()
    calibrator = TemperatureCalibrator.fit(probabilities, y)
    scaled = calibrator(probabilities)
    assert calibrator.temperature > 1.5
    assert (scaled.argmax(axis=1) == probabilities.argmax(axis=1)).all()
    assert expected_calibration_error(y, probabilities) > 0.2
    assert expected_calibration_error(y, scaled) < 0.03
    assert np.allclose(scaled.sum(axis=1), 1.0)


def test_temperature_of_one_is_the_identity():
    _, probabilities = overconfident(n=50)
    assert np.allclose(TemperatureCalibrator(1.0)(probabilities), probabilities)


def test_ordinal_metrics_punish_distant_errors_more():
    y = np.array([0, 1, 2, 3] * 25)
    near = np.eye(4)[np.clip(y + (np.arange(100) % 4 == 0), 0, 3)]
    far = np.eye(4)[np.where(np.arange(100) % 4 == 0, 3 - y, y)]
    near_m, far_m = level_metrics(y, near), level_metrics(y, far)
    assert near_m["qwk"] > far_m["qwk"]
    assert near_m["severe_error_rate"] == 0.0
    assert far_m["severe_error_rate"] > 0.0


def test_perfect_predictions():
    y = np.array([0, 1, 2, 3] * 10)
    m = level_metrics(y, np.eye(4)[y])
    assert m["accuracy"] == 1.0 and m["qwk"] == 1.0 and m["mae"] == 0.0 and m["ece"] == 0.0
