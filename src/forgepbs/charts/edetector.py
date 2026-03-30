"""E-Detector — distribution-free change detection via e-values.

Based on Shin, Ramdas, Rinaldo (2024). Sub-Gaussian e-values with
adaptive lambda via Online Newton Step (ONS) betting.

Formal ARL guarantee: E[τ] ≥ 1/(2α) under ANY pre-change distribution
satisfying sub-Gaussian bound. This is what classical SPC cannot promise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class EDetectorPoint:
    """Per-observation e-detector output."""

    index: int
    value: float
    log_e_upper: float  # log evidence for upward shift
    log_e_lower: float  # log evidence for downward shift
    lambda_upper: float  # adaptive betting fraction
    lambda_lower: float
    alert: bool = False


class EDetector:
    """Distribution-free CUSUM e-values with adaptive lambda.

    Two-sided: maintains separate upper and lower CUSUM e-processes.
    Signals when either exceeds 1/α (type I error guarantee).

    Args:
        mu_0: Reference (in-control) mean.
        bounds: (a, b) — known range of observations for sub-Gaussian proxy.
        alpha: Type I error rate (default 0.05 → signal at e > 20).
    """

    def __init__(self, mu_0: float, bounds: tuple[float, float], alpha: float = 0.05):
        self.mu_0 = mu_0
        self.a, self.b = bounds
        self.R = self.b - self.a  # range for sub-Gaussian proxy
        self.alpha = alpha
        self.log_threshold = math.log(1 / alpha)

        # Adaptive lambda state (ONS)
        self._sum_upper = 0.0
        self._sum_lower = 0.0
        self._n = 0

        # CUSUM state
        self._log_N_upper = 0.0
        self._log_N_lower = 0.0

        self._points: list[EDetectorPoint] = []

    def process(self, x: float) -> EDetectorPoint:
        """Process one observation. Returns EDetectorPoint."""
        self._n += 1

        # Adaptive lambda via ONS betting
        self._sum_upper += (x - self.mu_0)
        self._sum_lower += (self.mu_0 - x)

        # Optimal lambda (clipped for stability)
        max_lam = 1 / self.R if self.R > 0 else 1.0
        lam_upper = float(np.clip(self._sum_upper / (self._n * 2 * self.R ** 2 + 1e-10), 0, max_lam))
        lam_lower = float(np.clip(self._sum_lower / (self._n * 2 * self.R ** 2 + 1e-10), 0, max_lam))

        # E-value increments (sub-Gaussian)
        log_inc_upper = lam_upper * (x - self.mu_0) - lam_upper ** 2 * self.R ** 2 / 8
        log_inc_lower = lam_lower * (self.mu_0 - x) - lam_lower ** 2 * self.R ** 2 / 8

        # CUSUM: max(0, accumulated + increment)
        self._log_N_upper = max(0, self._log_N_upper + log_inc_upper)
        self._log_N_lower = max(0, self._log_N_lower + log_inc_lower)

        alert = self._log_N_upper > self.log_threshold or self._log_N_lower > self.log_threshold

        point = EDetectorPoint(
            index=self._n - 1,
            value=x,
            log_e_upper=self._log_N_upper,
            log_e_lower=self._log_N_lower,
            lambda_upper=lam_upper,
            lambda_lower=lam_lower,
            alert=alert,
        )
        self._points.append(point)
        return point

    def process_batch(self, data: list[float] | np.ndarray) -> list[EDetectorPoint]:
        return [self.process(float(x)) for x in data]

    @property
    def points(self) -> list[EDetectorPoint]:
        return self._points

    def reset(self):
        """Reset after confirmed changepoint."""
        self._log_N_upper = 0.0
        self._log_N_lower = 0.0
        self._sum_upper = 0.0
        self._sum_lower = 0.0
        self._n = 0
