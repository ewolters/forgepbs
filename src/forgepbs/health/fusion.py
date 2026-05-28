"""Multi-stream health fusion, probabilistic alarms, chart genealogy.

Health: log-linear opinion pool fusing multiple evidence streams.
Alarms: Bayesian decision-theoretic thresholds (cost-optimal).
Genealogy: prior inheritance from parent processes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..core.posterior import NormalGammaPosterior


@dataclass
class HealthScore:
    """Fused process health score with driver decomposition."""

    score: float = 1.0  # 0 = failing, 1 = healthy
    primary_driver: str = ""  # which stream is pulling score down
    stream_scores: dict[str, float] = field(default_factory=dict)
    stream_impacts: dict[str, float] = field(default_factory=dict)


@dataclass
class AlarmDecision:
    """Decision-theoretic alarm result."""

    action: str  # "ignore" or "investigate"
    shift_probability: float
    expected_cost_ignore: float
    expected_cost_investigate: float
    threshold: float
    cost_savings: float  # |EC_ignore - EC_investigate|


@dataclass
class GenealogyResult:
    """Result of inheriting priors from parent processes."""

    child_prior: NormalGammaPosterior
    n_parents: int
    transfer_factors: list[float] = field(default_factory=list)


def multi_stream_health(
    streams: dict[str, float],
    weights: dict[str, float] | None = None,
) -> HealthScore:
    """Log-linear opinion pool for process health.

    Fuses multiple evidence streams (SPC, Cpk, gage, trend, material, env)
    into a single health score. A single failing stream pulls the
    score down quickly (log-linear, not arithmetic average).

    Args:
        streams: {stream_name: health_score} where each score is 0-1.
        weights: {stream_name: weight}. Default: equal weights summing to 1.

    Returns:
        HealthScore with fused score and driver analysis.
    """
    if not streams:
        return HealthScore()

    if weights is None:
        w = 1.0 / len(streams)
        weights = {k: w for k in streams}

    # Normalize weights
    total_w = sum(weights.values())
    if total_w > 0:
        weights = {k: v / total_w for k, v in weights.items()}

    # Log-linear pooling: log(H) = Σ wₖ log(hₖ)
    log_h = 0.0
    for name, score in streams.items():
        w = weights.get(name, 0)
        s = max(1e-10, min(1 - 1e-10, score))  # clamp for log safety
        log_h += w * math.log(s)

    health = math.exp(log_h)

    # Driver analysis: counterfactual impact per stream
    impacts = {}
    for name in streams:
        # What would health be if this stream were at its previous (neutral) value?
        cf_log = 0.0
        for k, v in streams.items():
            w = weights.get(k, 0)
            s = max(1e-10, min(1 - 1e-10, v if k != name else 0.9))  # neutral = 0.9
            cf_log += w * math.log(s)
        cf_health = math.exp(cf_log)
        impacts[name] = cf_health - health

    primary = max(impacts, key=impacts.get) if impacts else ""

    return HealthScore(
        score=health,
        primary_driver=primary,
        stream_scores=dict(streams),
        stream_impacts=impacts,
    )


def probabilistic_alarm(
    shift_probability: float,
    cost_miss: float = 100,
    cost_false_alarm: float = 10,
    cost_investigation: float = 5,
) -> AlarmDecision:
    """Bayesian decision-theoretic alarm.

    Compares expected cost of ignoring vs investigating.
    Threshold: θ* = (c_fa + c_inv) / (c_miss + c_fa)

    Args:
        shift_probability: P(process has shifted).
        cost_miss: Cost of missing a real shift.
        cost_false_alarm: Cost of investigating when nothing is wrong.
        cost_investigation: Fixed cost of the investigation itself.
    """
    p = shift_probability
    ec_ignore = p * cost_miss
    ec_investigate = (1 - p) * cost_false_alarm + cost_investigation

    # θ* = (c_fa + c_inv) / (c_miss + c_fa + c_inv)  — equates EC(ignore) = EC(investigate)
    denom = cost_miss + cost_false_alarm + cost_investigation
    threshold = (cost_false_alarm + cost_investigation) / denom if denom > 0 else 0.5

    action = "investigate" if p > threshold else "ignore"

    return AlarmDecision(
        action=action,
        shift_probability=p,
        expected_cost_ignore=ec_ignore,
        expected_cost_investigate=ec_investigate,
        threshold=threshold,
        cost_savings=abs(ec_ignore - ec_investigate),
    )


def chart_genealogy(
    parents: list[NormalGammaPosterior],
    transfer_factors: list[float] | None = None,
    weights: list[float] | None = None,
) -> GenealogyResult:
    """Inherit priors from parent processes.

    Child process starts with discounted knowledge from parents.
    Example: new product line inherits from similar existing line.

    Args:
        parents: Parent process belief states.
        transfer_factors: Per-parent discount (0-1). Lower = less transfer.
        weights: Relative importance of each parent.
    """
    n = len(parents)
    if n == 0:
        return GenealogyResult(child_prior=NormalGammaPosterior(), n_parents=0)

    if transfer_factors is None:
        transfer_factors = [0.5] * n
    if weights is None:
        weights = [1.0 / n] * n

    # Weighted average of discounted posteriors
    total_w = sum(weights)
    mu_sum = sum(w * p.mu for w, p in zip(weights, parents))
    kappa_sum = sum(w * tf * p.kappa for w, tf, p in zip(weights, transfer_factors, parents))
    alpha_sum = sum(w * max(tf * p.alpha, 0.5) for w, tf, p in zip(weights, transfer_factors, parents))
    beta_sum = sum(w * tf * p.beta for w, tf, p in zip(weights, transfer_factors, parents))

    child = NormalGammaPosterior(
        mu=mu_sum / total_w if total_w > 0 else 0,
        kappa=kappa_sum / total_w if total_w > 0 else 0.01,
        alpha=alpha_sum / total_w if total_w > 0 else 0.01,
        beta=beta_sum / total_w if total_w > 0 else 0.01,
    )

    return GenealogyResult(
        child_prior=child,
        n_parents=n,
        transfer_factors=transfer_factors,
    )
