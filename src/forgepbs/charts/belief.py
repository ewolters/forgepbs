"""Belief Chart — Bayesian Online Changepoint Detection (Adams & MacKay 2007).

Maintains posterior over run lengths. At each observation, computes
P(shift just occurred | data). When this exceeds threshold → signal.

Optional Dm-BOCD robustness (Altamirano, Briol & Knoblauch, ICML 2023):
density power divergence weighting to downweight outliers in the filtering step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.posterior import NormalGammaPosterior


@dataclass
class BeliefPoint:
    """Per-observation belief chart output."""

    index: int
    value: float
    shift_probability: float  # P(shift just occurred | data_1:t)
    run_length: int  # MAP run length
    regime_mean: float  # posterior mean of current regime
    regime_std: float  # posterior std of current regime
    alert_level: str = "none"  # "none", "caution", "signal"


@dataclass
class ChangePoint:
    """A detected change point."""

    index: int
    shift_probability: float
    mean_before: float
    mean_after: float
    confirmed_by: int = 0  # number of independent detectors that agree


class BeliefChart:
    """BOCPD belief chart — streaming changepoint detection.

    For each new observation, updates the run-length distribution
    and emits shift probability. Threshold for signal is configurable.

    Args:
        hazard_rate: Prior probability of changepoint per observation (1/expected_run).
        prior: Initial NormalGammaPosterior (weak by default).
        signal_threshold: P(shift) above this → signal.
        caution_threshold: P(shift) above this → caution.
        max_run: Maximum tracked run length (memory limit).
        beta_robustness: DPD robustness parameter (0=standard, >0=robust).
        max_neff: Cap on effective sample size per run length (prevents ossification).
    """

    def __init__(
        self,
        hazard_rate: float = 1 / 200,
        prior: NormalGammaPosterior | None = None,
        signal_threshold: float = 0.5,
        caution_threshold: float = 0.2,
        max_run: int = 500,
        beta_robustness: float = 0.0,
        max_neff: float = 50,
    ):
        self.hazard = hazard_rate
        self.signal_threshold = signal_threshold
        self.caution_threshold = caution_threshold
        self.max_run = max_run
        self.beta_robustness = beta_robustness
        self.max_neff = max_neff

        base = prior or NormalGammaPosterior(mu=0, kappa=0.01, alpha=0.01, beta=0.01)
        self._suff_stats: list[NormalGammaPosterior] = [base.copy()]
        self._log_R: list[float] = [0.0]  # log P(r_t | x_1:t)
        self._t = 0
        self._points: list[BeliefPoint] = []
        self._changepoints: list[ChangePoint] = []

    def process(self, x: float) -> BeliefPoint:
        """Process one observation. Returns BeliefPoint."""
        t = self._t
        n_runs = len(self._log_R)

        # Predictive log-density for each run length
        log_pred = np.array([self._suff_stats[r].predictive_logpdf(x) for r in range(n_runs)])

        # Apply DPD robustness if enabled
        if self.beta_robustness > 0:
            weights = np.exp(-self.beta_robustness * log_pred ** 2 / 2)
        else:
            weights = np.ones(n_runs)

        # Growth probabilities: P(r_t = r+1 | x_1:t)
        log_growth = np.array(self._log_R) + log_pred + math.log(1 - self.hazard)

        # Changepoint probability: P(r_t = 0 | x_1:t)
        log_cp = np.array(self._log_R) + log_pred + math.log(self.hazard)
        log_cp_sum = _logsumexp(log_cp)

        # New run-length distribution
        new_log_R = [log_cp_sum]
        for r in range(n_runs):
            new_log_R.append(log_growth[r])

        # Normalize
        total = _logsumexp(new_log_R)
        new_log_R = [lr - total for lr in new_log_R]

        # Truncate to max_run
        if len(new_log_R) > self.max_run:
            new_log_R = new_log_R[:self.max_run]

        # Update sufficient statistics
        new_suff = [self._suff_stats[0].copy()]  # reset for r=0
        for r in range(min(n_runs, self.max_run - 1)):
            s = self._suff_stats[r].copy()
            # Cap effective sample size to prevent ossification
            if s.kappa > self.max_neff:
                ratio = self.max_neff / s.kappa
                s.kappa = self.max_neff
                s.alpha = max(s.alpha * ratio, 0.5)
                s.beta = s.beta * ratio
            if self.beta_robustness > 0:
                w = float(weights[r])
                s.kappa = min(s.kappa + w, s._KAPPA_MAX)
                s.mu = (s.kappa * s.mu + w * x) / (s.kappa + w) if (s.kappa + w) > 0 else s.mu
            else:
                s.update_single(x)
            new_suff.append(s)

        self._log_R = new_log_R
        self._suff_stats = new_suff[:len(new_log_R)]
        self._t += 1

        # Extract results
        shift_prob = math.exp(new_log_R[0]) if new_log_R else 0
        map_run = int(np.argmax(new_log_R))
        regime_post = self._suff_stats[map_run] if map_run < len(self._suff_stats) else self._suff_stats[0]

        if shift_prob >= self.signal_threshold:
            alert = "signal"
        elif shift_prob >= self.caution_threshold:
            alert = "caution"
        else:
            alert = "none"

        point = BeliefPoint(
            index=t,
            value=x,
            shift_probability=shift_prob,
            run_length=map_run,
            regime_mean=regime_post.mu,
            regime_std=regime_post.std_estimate,
            alert_level=alert,
        )
        self._points.append(point)

        # Record changepoint if signal
        if alert == "signal":
            mean_before = self._suff_stats[-1].mu if len(self._suff_stats) > 1 else regime_post.mu
            self._changepoints.append(ChangePoint(
                index=t, shift_probability=shift_prob,
                mean_before=mean_before, mean_after=regime_post.mu,
            ))

        return point

    def process_batch(self, data: list[float] | np.ndarray) -> list[BeliefPoint]:
        """Process multiple observations. Returns list of BeliefPoints."""
        return [self.process(float(x)) for x in data]

    @property
    def points(self) -> list[BeliefPoint]:
        return self._points

    @property
    def changepoints(self) -> list[ChangePoint]:
        return self._changepoints


def _logsumexp(log_values: list[float] | np.ndarray) -> float:
    """Numerically stable log-sum-exp."""
    if not len(log_values):
        return float("-inf")
    a = max(log_values)
    if a == float("-inf"):
        return float("-inf")
    return a + math.log(sum(math.exp(v - a) for v in log_values))
