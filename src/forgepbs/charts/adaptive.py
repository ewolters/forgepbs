"""Adaptive Control Limits — posterior predictive intervals that narrow with evidence.

Unlike fixed ±3σ limits, these tighten as the belief sharpens. Early in a run,
limits are wide (uncertain). After 50+ observations, they converge to classical.
The transition IS the learning curve.
"""

from __future__ import annotations

from dataclasses import dataclass

from scipy import stats

from ..core.posterior import NormalGammaPosterior


@dataclass
class AdaptiveLimitsPoint:
    """Per-observation adaptive limits."""

    index: int
    value: float
    cl: float  # center line (posterior mean)
    ucl: float  # upper control limit
    lcl: float  # lower control limit
    width: float  # ucl - lcl (narrows over time)


class AdaptiveControlLimits:
    """Posterior predictive control limits.

    CL = posterior mean of μ
    UCL/LCL = posterior predictive interval at the specified level.

    As evidence accumulates, the predictive t-distribution's scale
    shrinks and limits tighten toward classical ±3σ.

    Args:
        prior: Starting belief state.
        level: Prediction interval level (default 0.9973 ≈ ±3σ equivalent).
    """

    def __init__(
        self,
        prior: NormalGammaPosterior | None = None,
        level: float = 0.9973,
    ):
        self.posterior = prior.copy() if prior else NormalGammaPosterior()
        self.level = level
        self._points: list[AdaptiveLimitsPoint] = []

    def process(self, x: float) -> AdaptiveLimitsPoint:
        """Process observation, update belief, compute new limits."""
        self.posterior.update_single(x)

        df, loc, scale = self.posterior.predictive()
        alpha = (1 - self.level) / 2
        lcl = float(stats.t.ppf(alpha, df, loc=loc, scale=scale))
        ucl = float(stats.t.ppf(1 - alpha, df, loc=loc, scale=scale))

        point = AdaptiveLimitsPoint(
            index=len(self._points),
            value=x,
            cl=self.posterior.mu,
            ucl=ucl,
            lcl=lcl,
            width=ucl - lcl,
        )
        self._points.append(point)
        return point

    def process_batch(self, data) -> list[AdaptiveLimitsPoint]:
        return [self.process(float(x)) for x in data]

    @property
    def points(self) -> list[AdaptiveLimitsPoint]:
        return self._points

    def classical_comparison(self) -> dict:
        """Compare current adaptive limits to classical ±3σ."""
        df, loc, scale = self.posterior.predictive()
        sigma_est = self.posterior.std_estimate
        return {
            "adaptive_width": self._points[-1].width if self._points else 0,
            "classical_width": 6 * sigma_est,
            "ratio": self._points[-1].width / (6 * sigma_est) if sigma_est > 0 and self._points else 0,
            "effective_n": self.posterior.effective_n,
        }
