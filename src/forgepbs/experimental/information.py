"""Information-Theoretic Chart Comparison + Distributional Drift Decomposition.

EXPERIMENTAL — Frontier 1 (Charts as Information Channels) + Frontier 3 (Capability Drift).

Information: compute mutual information per sample for different chart types.
Recommend which chart maximizes information transmission for a given process.

Drift Decomposition: when capability drifts, isolate WHETHER it's location shift,
scale change, or shape change. Each maps to a different assignable cause.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats


@dataclass
class ChartInfoScore:
    """Information transmission score for one chart type."""

    chart_type: str
    mi_per_sample: float  # mutual information in bits per observation
    detection_probability: float  # P(signal | shift present)
    false_alarm_rate: float  # P(signal | no shift)
    efficiency: float  # MI relative to theoretical maximum


@dataclass
class ChartComparisonResult:
    """Comparison of chart types by information transmitted."""

    scores: list[ChartInfoScore] = field(default_factory=list)
    recommended: str = ""
    rationale: str = ""


@dataclass
class DriftDecomposition:
    """Decomposition of distributional drift into components."""

    total_drift: float = 0.0  # Wasserstein or JSD
    location_shift: float = 0.0  # mean change contribution
    scale_change: float = 0.0  # variance change contribution
    shape_change: float = 0.0  # skewness/kurtosis change contribution
    dominant_component: str = ""  # "location", "scale", "shape"
    assignable_cause_hints: list[str] = field(default_factory=list)


def chart_mutual_information(
    delta: float = 1.0,
    sigma: float = 1.0,
    n_subgroup: int = 1,
    chart_type: str = "individuals",
    ewma_lambda: float = 0.2,
    n_sim: int = 50000,
    seed: int = 42,
) -> ChartInfoScore:
    """Compute mutual information between process state and chart signal.

    Shannon's channel: process state (IC/OOC) → measurement → chart → signal (0/1).
    MI = how much the chart signal reduces uncertainty about the process state.

    Args:
        delta: Shift magnitude in sigma units.
        sigma: Process standard deviation.
        n_subgroup: Subgroup size (1 for individuals).
        chart_type: "individuals", "xbar", "ewma", "cusum".
        ewma_lambda: EWMA smoothing parameter (for ewma chart type).
        n_sim: Simulation sample size.
        seed: RNG seed.
    """
    rng = np.random.default_rng(seed)
    se = sigma / math.sqrt(n_subgroup)

    # Generate IC and OOC samples
    if chart_type in ("individuals", "xbar"):
        ic = rng.normal(0, se, n_sim)
        ooc = rng.normal(delta, se, n_sim)
        ucl = 3 * se
        ic_signals = (np.abs(ic) > ucl).astype(int)
        ooc_signals = (np.abs(ooc) > ucl).astype(int)

    elif chart_type == "ewma":
        lam = ewma_lambda
        se_ewma = sigma * math.sqrt(lam / (2 - lam))  # steady-state
        ic = rng.normal(0, se_ewma, n_sim)
        ooc = rng.normal(delta * lam, se_ewma, n_sim)  # EWMA of shifted process
        ucl = 3 * se_ewma
        ic_signals = (np.abs(ic) > ucl).astype(int)
        ooc_signals = (np.abs(ooc) > ucl).astype(int)

    elif chart_type == "cusum":
        # Simplified: CUSUM signals when cumulative sum exceeds h
        h = 4 * sigma  # decision interval
        k = delta / 2  # reference value
        ic_signals = np.zeros(n_sim, dtype=int)
        ooc_signals = np.zeros(n_sim, dtype=int)
        for i in range(n_sim):
            # IC: random walk with negative drift
            steps = rng.normal(-k, sigma, 20)
            ic_signals[i] = int(np.max(np.cumsum(np.maximum(0, steps))) > h)
            # OOC: random walk with positive drift
            steps_ooc = rng.normal(delta - k, sigma, 20)
            ooc_signals[i] = int(np.max(np.cumsum(np.maximum(0, steps_ooc))) > h)
    else:
        raise ValueError(f"Unknown chart type: {chart_type}")

    # Compute MI between state (0=IC, 1=OOC) and signal (0=no alarm, 1=alarm)
    # Using the contingency table
    p_ic = 0.5  # assume equal prior
    p_ooc = 0.5

    far = float(np.mean(ic_signals))  # P(signal | IC)
    detection = float(np.mean(ooc_signals))  # P(signal | OOC)

    # Joint probabilities
    p00 = p_ic * (1 - far)  # IC, no signal
    p01 = p_ic * far  # IC, signal (false alarm)
    p10 = p_ooc * (1 - detection)  # OOC, no signal (miss)
    p11 = p_ooc * detection  # OOC, signal (hit)

    # Marginals
    p_signal = p01 + p11
    p_no_signal = p00 + p10

    # MI = Σ p(x,y) log₂(p(x,y) / (p(x)p(y)))
    mi = 0.0
    for pxy, px, py in [
        (p00, p_ic, p_no_signal),
        (p01, p_ic, p_signal),
        (p10, p_ooc, p_no_signal),
        (p11, p_ooc, p_signal),
    ]:
        if pxy > 0 and px > 0 and py > 0:
            mi += pxy * math.log2(pxy / (px * py))

    # Theoretical max MI for binary symmetric channel
    max_mi = 1.0  # 1 bit (binary states)
    efficiency = mi / max_mi if max_mi > 0 else 0

    return ChartInfoScore(
        chart_type=chart_type,
        mi_per_sample=mi,
        detection_probability=detection,
        false_alarm_rate=far,
        efficiency=efficiency,
    )


def compare_charts(
    delta: float = 1.0,
    sigma: float = 1.0,
    n_subgroup: int = 1,
) -> ChartComparisonResult:
    """Compare all chart types by information transmitted.

    Returns recommendation for which chart to use.

    Args:
        delta: Expected shift magnitude (sigma units).
        sigma: Process standard deviation.
        n_subgroup: Subgroup size.
    """
    types = ["individuals", "xbar", "ewma", "cusum"]
    if n_subgroup > 1:
        types = ["xbar", "ewma", "cusum"]

    scores = []
    for ct in types:
        try:
            score = chart_mutual_information(
                delta=delta, sigma=sigma, n_subgroup=n_subgroup, chart_type=ct,
            )
            scores.append(score)
        except Exception:
            continue

    scores.sort(key=lambda s: s.mi_per_sample, reverse=True)
    best = scores[0] if scores else None

    rationale = ""
    if best:
        if best.chart_type == "ewma":
            rationale = f"EWMA transmits {best.mi_per_sample:.3f} bits/sample — best for small shifts (δ={delta:.1f}σ)"
        elif best.chart_type == "cusum":
            rationale = f"CUSUM transmits {best.mi_per_sample:.3f} bits/sample — best for persistent shifts"
        elif best.chart_type == "xbar":
            rationale = f"X-bar transmits {best.mi_per_sample:.3f} bits/sample — subgroup averaging effective at n={n_subgroup}"
        else:
            rationale = f"I-chart transmits {best.mi_per_sample:.3f} bits/sample"

    return ChartComparisonResult(
        scores=scores,
        recommended=best.chart_type if best else "",
        rationale=rationale,
    )


def decompose_drift(
    window_before: list[float] | np.ndarray,
    window_after: list[float] | np.ndarray,
) -> DriftDecomposition:
    """Decompose distributional drift into location, scale, and shape components.

    When Cpk degrades, this tells you WHY:
    - Location shift → tool wear, material change, setup error
    - Scale change → fixture loosening, measurement degradation, mixing
    - Shape change → material lot change, process mode switch

    Args:
        window_before: Reference data window.
        window_after: Current data window.
    """
    before = np.asarray(window_before, dtype=float)
    after = np.asarray(window_after, dtype=float)

    # Moments
    mu_b, mu_a = float(np.mean(before)), float(np.mean(after))
    s_b, s_a = float(np.std(before, ddof=1)), float(np.std(after, ddof=1))
    skew_b, skew_a = float(stats.skew(before)), float(stats.skew(after))
    kurt_b, kurt_a = float(stats.kurtosis(before)), float(stats.kurtosis(after))

    # Location component: standardized mean shift
    pooled_s = math.sqrt((s_b ** 2 + s_a ** 2) / 2)
    location = abs(mu_a - mu_b) / pooled_s if pooled_s > 0 else 0

    # Scale component: ratio of variances
    var_ratio = s_a / s_b if s_b > 0 else 1
    scale = abs(math.log(var_ratio))  # log scale change

    # Shape component: change in higher moments
    shape = math.sqrt((skew_a - skew_b) ** 2 + (kurt_a - kurt_b) ** 2)

    # Total drift (Wasserstein-1 as proxy)
    total = float(stats.wasserstein_distance(before, after))

    # Dominant component
    components = {"location": location, "scale": scale, "shape": shape}
    dominant = max(components, key=components.get)

    # Assignable cause hints
    hints = []
    if location > 0.5:
        hints.extend(["tool_wear", "material_change", "setup_error", "environmental_shift"])
    if scale > 0.3:
        hints.extend(["fixture_loosening", "measurement_degradation", "operator_variability"])
    if shape > 0.5:
        hints.extend(["material_lot_change", "process_mode_switch", "contamination"])

    return DriftDecomposition(
        total_drift=total,
        location_shift=location,
        scale_change=scale,
        shape_change=shape,
        dominant_component=dominant,
        assignable_cause_hints=hints,
    )
