"""Anomaly scoring — per-observation surprise score using the predictive distribution.

Not binary "in/out of control." A continuous score: how surprising is this
observation given everything we know?

Score = -log p(x | posterior predictive)

Higher score = more surprising. The score has natural units (nats).
Threshold-free — downstream consumers decide what's "too surprising."
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

from .posterior import NormalGammaPosterior


@dataclass
class AnomalyPoint:
    """Per-observation anomaly assessment."""

    index: int
    value: float
    score: float  # -log p(x | predictive). Higher = more surprising
    z_equiv: float  # equivalent z-score (Mahalanobis-like)
    percentile: float  # where this observation falls in the predictive CDF
    regime_mean: float  # posterior mean at this point
    regime_std: float  # posterior std at this point


class AnomalyScorer:
    """Streaming anomaly scorer using posterior predictive.

    For each observation:
    1. Compute the predictive t-distribution from the current posterior
    2. Score = -log p(x | predictive) — the "surprise" in nats
    3. z_equiv = |x - μ| / scale — equivalent Mahalanobis distance
    4. Update the posterior with the observation

    The score naturally adapts: early observations (wide predictive)
    produce lower scores; after convergence, the same deviation
    produces higher scores because the model is more certain.

    Args:
        prior: Starting belief. Default: weak uninformative.
        min_observations: Don't score until this many observations seen (warm-up).
    """

    def __init__(self, prior: NormalGammaPosterior | None = None,
                 min_observations: int = 5):
        self.posterior = prior.copy() if prior else NormalGammaPosterior()
        self.min_obs = min_observations
        self._points: list[AnomalyPoint] = []
        self._n = 0

    def process(self, x: float) -> AnomalyPoint:
        """Score one observation, then update belief."""
        self._n += 1

        df, loc, scale = self.posterior.predictive()

        if self._n <= self.min_obs or scale <= 0 or df <= 0:
            score = 0.0
            z_equiv = 0.0
            percentile = 0.5
        else:
            score = -float(stats.t.logpdf(x, df, loc=loc, scale=scale))
            z_equiv = abs(x - loc) / scale
            percentile = float(stats.t.cdf(x, df, loc=loc, scale=scale))

        point = AnomalyPoint(
            index=self._n - 1,
            value=x,
            score=score,
            z_equiv=z_equiv,
            percentile=percentile,
            regime_mean=self.posterior.mu,
            regime_std=self.posterior.std_estimate,
        )
        self._points.append(point)

        # Update posterior AFTER scoring (score against prior belief)
        self.posterior.update_single(x)
        return point

    def process_batch(self, data) -> list[AnomalyPoint]:
        return [self.process(float(x)) for x in data]

    @property
    def points(self) -> list[AnomalyPoint]:
        return self._points

    def top_anomalies(self, n: int = 5) -> list[AnomalyPoint]:
        """Return the n most surprising observations."""
        scored = [p for p in self._points if p.score > 0]
        return sorted(scored, key=lambda p: p.score, reverse=True)[:n]
