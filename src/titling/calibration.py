"""Temperature scaling.

The review gate compares probabilities against thresholds, so a model that says
"0.9" must be right about nine times in ten. Fine-tuned transformers usually are
not: they are overconfident. Temperature scaling fixes most of that with one
parameter, fitted on held-out data, and never changes which level is predicted.

It works on probabilities rather than logits (p ** (1/T), renormalised), which is
the same operation for a softmax model and lets every classifier share it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class TemperatureCalibrator:
    temperature: float = 1.0

    def __call__(self, probabilities: np.ndarray) -> np.ndarray:
        log_p = np.log(np.clip(probabilities, 1e-9, 1.0)) / self.temperature
        log_p -= log_p.max(axis=1, keepdims=True)
        scaled = np.exp(log_p)
        return scaled / scaled.sum(axis=1, keepdims=True)

    @classmethod
    def fit(cls, probabilities: np.ndarray, y_true: np.ndarray) -> "TemperatureCalibrator":
        """Pick the temperature that minimises negative log-likelihood."""

        def nll(log_t: float) -> float:
            scaled = cls(float(np.exp(log_t)))(probabilities)
            return float(-np.log(scaled[np.arange(len(y_true)), y_true] + 1e-12).mean())

        best = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
        return cls(float(np.exp(best.x)))
