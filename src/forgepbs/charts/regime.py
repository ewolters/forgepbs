"""Regime labeling — classify what kind of change occurred.

BOCPD tells you WHEN. This tells you WHAT:
- Mean shift (level change)
- Variance change (dispersion change)
- Trend onset (drift beginning)
- Oscillation (cyclic pattern emerging)
- Stabilization (variance decreasing — process improving)

Uses the posterior parameters before and after the changepoint
to classify the regime transition.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from scipy import stats

from ..core.posterior import NormalGammaPosterior


class RegimeType(Enum):
    STABLE = "stable"
    MEAN_SHIFT = "mean_shift"
    VARIANCE_INCREASE = "variance_increase"
    VARIANCE_DECREASE = "variance_decrease"
    TREND = "trend"
    OSCILLATION = "oscillation"
    UNKNOWN = "unknown"


@dataclass
class RegimeLabel:
    """Classification of a regime or regime transition."""

    regime_type: RegimeType
    confidence: float  # 0-1 how confident in this classification
    description: str
    metrics: dict = field(default_factory=dict)


@dataclass
class RegimeSegment:
    """A contiguous segment of data in one regime."""

    start: int
    end: int
    label: RegimeLabel
    posterior: NormalGammaPosterior
    mean: float
    std: float
    n_observations: int


def classify_transition(
    before: NormalGammaPosterior,
    after: NormalGammaPosterior,
    data_before: list[float] | None = None,
    data_after: list[float] | None = None,
) -> RegimeLabel:
    """Classify the type of change between two regimes.

    Compares posterior parameters and raw data patterns to determine
    what kind of process change occurred.

    Args:
        before: Posterior from the regime before the change.
        after: Posterior from the regime after the change.
        data_before: Raw observations before (optional, for trend/oscillation).
        data_after: Raw observations after (optional, for trend/oscillation).
    """
    # Extract estimates
    mu_b, mu_a = before.mu, after.mu
    var_b = before.variance_estimate if before.variance_estimate < float("inf") else 1
    var_a = after.variance_estimate if after.variance_estimate < float("inf") else 1
    std_b = math.sqrt(var_b) if var_b > 0 else 1e-10
    std_a = math.sqrt(var_a) if var_a > 0 else 1e-10

    # Mean shift magnitude (in units of pooled std)
    pooled_std = math.sqrt((var_b + var_a) / 2)
    mean_shift = abs(mu_a - mu_b) / pooled_std if pooled_std > 0 else 0

    # Variance ratio (F-test style)
    var_ratio = var_a / var_b if var_b > 0 else 1

    # Check for trend in after-data
    has_trend = False
    trend_strength = 0.0
    if data_after and len(data_after) >= 5:
        x = np.arange(len(data_after))
        slope, _, r, p, _ = stats.linregress(x, data_after)
        if p < 0.05 and abs(r) > 0.5:
            has_trend = True
            trend_strength = abs(r)

    # Check for oscillation in after-data
    has_oscillation = False
    if data_after and len(data_after) >= 8:
        diffs = np.diff(data_after)
        sign_changes = np.sum(np.diff(np.sign(diffs)) != 0)
        expected_changes = len(diffs) * 0.5  # random walk expectation
        if sign_changes > expected_changes * 1.5:
            has_oscillation = True

    # Decision tree
    if has_trend and not (mean_shift > 2):
        return RegimeLabel(
            regime_type=RegimeType.TREND,
            confidence=min(0.95, trend_strength),
            description=f"Trend detected (r²={trend_strength**2:.2f}, slope={slope:.4f}/obs)",
            metrics={"trend_r2": trend_strength**2, "slope": float(slope)},
        )

    if has_oscillation and mean_shift < 1:
        return RegimeLabel(
            regime_type=RegimeType.OSCILLATION,
            confidence=0.7,
            description="Oscillatory pattern detected",
            metrics={"sign_changes": int(sign_changes), "expected": expected_changes},
        )

    if mean_shift > 1.5:
        direction = "up" if mu_a > mu_b else "down"
        return RegimeLabel(
            regime_type=RegimeType.MEAN_SHIFT,
            confidence=min(0.99, 0.5 + mean_shift * 0.15),
            description=f"Mean shifted {direction} by {mean_shift:.1f}σ ({mu_b:.3f} → {mu_a:.3f})",
            metrics={"shift_sigma": mean_shift, "mu_before": mu_b, "mu_after": mu_a},
        )

    if var_ratio > 2.0:
        return RegimeLabel(
            regime_type=RegimeType.VARIANCE_INCREASE,
            confidence=min(0.95, 0.5 + (var_ratio - 1) * 0.2),
            description=f"Variance increased {var_ratio:.1f}× ({std_b:.4f} → {std_a:.4f})",
            metrics={"var_ratio": var_ratio, "std_before": std_b, "std_after": std_a},
        )

    if var_ratio < 0.5:
        return RegimeLabel(
            regime_type=RegimeType.VARIANCE_DECREASE,
            confidence=min(0.95, 0.5 + (1/var_ratio - 1) * 0.2),
            description=f"Variance decreased to {var_ratio:.1f}× ({std_b:.4f} → {std_a:.4f})",
            metrics={"var_ratio": var_ratio, "std_before": std_b, "std_after": std_a},
        )

    return RegimeLabel(
        regime_type=RegimeType.UNKNOWN,
        confidence=0.3,
        description=f"Small change (Δμ={mean_shift:.1f}σ, var_ratio={var_ratio:.2f})",
        metrics={"mean_shift_sigma": mean_shift, "var_ratio": var_ratio},
    )


def segment_data(
    data: list[float],
    changepoints: list[int],
    min_segment: int = 5,
) -> list[RegimeSegment]:
    """Segment data at changepoints and label each regime.

    Args:
        data: Full data series.
        changepoints: Indices where changes were detected.
        min_segment: Minimum segment length (merge smaller segments).
    """
    x = np.asarray(data, dtype=float)
    n = len(x)

    # Build segment boundaries
    cps = sorted(set([0] + [cp for cp in changepoints if 0 < cp < n] + [n]))

    # Merge tiny segments
    merged = [cps[0]]
    for cp in cps[1:]:
        if cp - merged[-1] >= min_segment:
            merged.append(cp)
    if merged[-1] != n:
        merged.append(n)

    segments = []
    prev_post = None

    for i in range(len(merged) - 1):
        start, end = merged[i], merged[i + 1]
        segment_data_slice = x[start:end].tolist()

        post = NormalGammaPosterior()
        post.update(segment_data_slice)

        if prev_post is not None:
            label = classify_transition(
                prev_post, post,
                data_before=x[max(0, start - 20):start].tolist(),
                data_after=segment_data_slice,
            )
        else:
            label = RegimeLabel(
                regime_type=RegimeType.STABLE,
                confidence=0.9,
                description="Initial regime",
            )

        segments.append(RegimeSegment(
            start=start, end=end, label=label,
            posterior=post,
            mean=float(np.mean(segment_data_slice)),
            std=float(np.std(segment_data_slice, ddof=1)) if len(segment_data_slice) > 1 else 0,
            n_observations=len(segment_data_slice),
        ))
        prev_post = post

    return segments
