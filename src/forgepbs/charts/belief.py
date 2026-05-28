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
        self._map_run_prev = 0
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
                kappa_old = s.kappa
                mu_old = s.mu
                s.mu = (kappa_old * mu_old + w * x) / (kappa_old + w) if (kappa_old + w) > 0 else mu_old
                s.kappa = min(kappa_old + w, s._KAPPA_MAX)
                # Also update alpha/beta (variance posterior) with DPD weight
                s.alpha = s.alpha + w * 0.5
                s.beta = s.beta + w * 0.5 * kappa_old * (x - mu_old) ** 2 / (kappa_old + w)
            else:
                s.update_single(x)
            new_suff.append(s)

        self._log_R = new_log_R
        self._suff_stats = new_suff[:len(new_log_R)]
        self._t += 1

        # Extract results
        # Shift probability = P(r_t < MAP_prev | data_1:t).
        # When the run-length distribution resets (mass moves from long runs
        # to short runs), this spikes. Once the new regime establishes itself
        # and its run length grows past the cutoff, it drops back down.
        map_prev = self._map_run_prev
        cutoff = max(2, map_prev)
        if cutoff < len(new_log_R):
            shift_prob = sum(math.exp(lr) for lr in new_log_R[:cutoff])
        else:
            shift_prob = 0.0
        shift_prob = float(np.clip(shift_prob, 0.0, 1.0))
        map_run = int(np.argmax(new_log_R))
        self._map_run_prev = map_run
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


@dataclass
class EvidencePoint:
    """Per-observation evidence accumulation output."""

    index: int
    value: float
    log_e_individual: float
    log_e_accumulated: float
    e_value: float  # exp(log_e_accumulated), capped at 10000
    evidence_level: str  # "none", "notable", "strong", "decisive"


class EvidenceAccumulation:
    """Anytime-valid e-value accumulation using Normal mixture alternative.

    Uses FIXED reference parameters from calibration phase (Grünwald 2024).
    Does not learn — the reference (μ₀, σ_ref) is set once from calibration data.

    Args:
        mu_0: Reference (in-control) mean.
        sigma_ref: Reference standard deviation from calibration.
        sigma_mix_ratio: Ratio for mixture σ² (default 1.0 = equal).
    """

    def __init__(self, mu_0: float, sigma_ref: float, sigma_mix_ratio: float = 1.0):
        self.mu_0 = mu_0
        self.sigma2 = sigma_ref ** 2
        self.sigma2_mix = self.sigma2 * sigma_mix_ratio
        self.log_E = 0.0
        self._t = 0
        self._points: list[EvidencePoint] = []

    def process(self, x: float) -> EvidencePoint:
        """Compute e-value for observation x against H₀: μ = μ₀."""
        self._t += 1

        # Gaussian mixture e-value (Grünwald 2024)
        ratio = self.sigma2 / (self.sigma2 + self.sigma2_mix)
        exponent = self.sigma2_mix * (x - self.mu_0) ** 2 / (
            2.0 * self.sigma2 * (self.sigma2 + self.sigma2_mix)
        )
        log_e_i = 0.5 * math.log(max(ratio, 1e-300)) + exponent

        self.log_E += log_e_i
        E_display = math.exp(min(self.log_E, math.log(10000)))

        if E_display >= 100:
            level = "decisive"
        elif E_display >= 20:
            level = "strong"
        elif E_display >= 5:
            level = "notable"
        else:
            level = "none"

        pt = EvidencePoint(
            index=self._t - 1,
            value=x,
            log_e_individual=log_e_i,
            log_e_accumulated=float(self.log_E),
            e_value=E_display,
            evidence_level=level,
        )
        self._points.append(pt)
        return pt

    def process_batch(self, data: list[float] | np.ndarray) -> list[EvidencePoint]:
        """Process multiple observations."""
        return [self.process(float(x)) for x in data]

    @property
    def points(self) -> list[EvidencePoint]:
        return self._points

    def reset(self, new_mu_0: float):
        """Reset after acknowledged changepoint."""
        self.mu_0 = new_mu_0
        self.log_E = 0.0


def _logsumexp(log_values: list[float] | np.ndarray) -> float:
    """Numerically stable log-sum-exp."""
    if not len(log_values):
        return float("-inf")
    a = max(log_values)
    if a == float("-inf"):
        return float("-inf")
    return a + math.log(sum(math.exp(v - a) for v in log_values))
