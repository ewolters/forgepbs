"""Forecast envelope — short-term prediction with uncertainty bounds.

Uses the posterior predictive to project where the process will be.
Not time-series forecasting (ARIMA etc.) — this is belief-based projection
from the current process state. "Given what we know, where might
the next N observations fall?"

The envelope widens with horizon because we compound uncertainty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from .posterior import NormalGammaPosterior


@dataclass
class ForecastPoint:
    """Prediction at one horizon step."""

    horizon: int  # steps ahead
    mean: float
    lower: float  # lower prediction bound
    upper: float  # upper prediction bound
    std: float  # prediction standard deviation


@dataclass
class ForecastEnvelope:
    """Complete forecast envelope."""

    points: list[ForecastPoint] = field(default_factory=list)
    posterior_mean: float = 0.0
    posterior_std: float = 0.0
    effective_n: float = 0.0
    level: float = 0.95


def forecast(posterior: NormalGammaPosterior, horizon: int = 10,
             level: float = 0.95, drift_rate: float = 0.0) -> ForecastEnvelope:
    """Generate forecast envelope from current posterior.

    Each step ahead uses the posterior predictive, optionally with
    a drift term for trending processes.

    Args:
        posterior: Current belief state.
        horizon: Number of steps ahead to predict.
        level: Prediction interval level (default 95%).
        drift_rate: Expected drift per observation (0 = stationary).
    """
    df, loc, scale = posterior.predictive()
    alpha = (1 - level) / 2

    points = []
    for h in range(1, horizon + 1):
        # At horizon h, uncertainty grows
        # Prediction variance = σ²_pred × h (independent future observations)
        # But we use the same posterior, so the uncertainty about μ doesn't grow
        # Only the observation noise compounds: scale_h = scale × sqrt(h)
        # Actually for process prediction: scale_h = scale × sqrt(1 + (h-1)/κ)
        # This accounts for parameter uncertainty growing with horizon

        scale_h = scale * math.sqrt(1 + (h - 1) / max(posterior.kappa, 1))
        mean_h = loc + drift_rate * h

        lo = float(stats.t.ppf(alpha, df, loc=mean_h, scale=scale_h))
        hi = float(stats.t.ppf(1 - alpha, df, loc=mean_h, scale=scale_h))

        points.append(ForecastPoint(
            horizon=h,
            mean=mean_h,
            lower=lo,
            upper=hi,
            std=scale_h,
        ))

    return ForecastEnvelope(
        points=points,
        posterior_mean=posterior.mu,
        posterior_std=posterior.std_estimate,
        effective_n=posterior.effective_n,
        level=level,
    )


def trend_detect(posterior: NormalGammaPosterior, recent: list[float],
                 window: int = 20) -> dict:
    """Detect trend in recent observations for drift rate estimation.

    Uses simple linear regression on the last `window` observations
    to estimate drift. Returns drift rate and significance.
    """
    if len(recent) < max(5, window // 2):
        return {"drift_rate": 0.0, "p_value": 1.0, "significant": False, "r_squared": 0.0}

    y = np.array(recent[-window:])
    x = np.arange(len(y))

    slope, intercept, r_value, p_value, se = stats.linregress(x, y)

    return {
        "drift_rate": float(slope),
        "p_value": float(p_value),
        "significant": p_value < 0.05,
        "r_squared": float(r_value ** 2),
        "se": float(se),
    }
