"""Bayesian Cpk — posterior distribution over capability via ancestral sampling.

Not a point estimate. Not a confidence interval. A full posterior.
"What does the data tell us about the probability that Cpk > 1.33?"
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.posterior import NormalGammaPosterior


@dataclass
class BayesianCpkResult:
    """Full Bayesian Cpk posterior."""

    median: float = 0.0
    mean: float = 0.0
    ci_lower: float = 0.0  # 2.5th percentile
    ci_upper: float = 0.0  # 97.5th percentile
    p_above_1: float = 0.0  # P(Cpk > 1.0)
    p_above_133: float = 0.0  # P(Cpk > 1.33)
    p_above_167: float = 0.0  # P(Cpk > 1.67)
    samples: list[float] = field(default_factory=list)


@dataclass
class CpkTrajectoryPoint:
    """Rolling Cpk at one time point."""

    index: int
    median: float
    ci_lower: float
    ci_upper: float
    p_capable: float  # P(Cpk > threshold)


@dataclass
class CpkTrajectoryResult:
    """Cpk trajectory with trend."""

    points: list[CpkTrajectoryPoint] = field(default_factory=list)
    trend_slope: float = 0.0  # Cpk units per observation
    trend_p_value: float = 1.0
    obs_to_threshold: int | None = None  # projected observations until Cpk < threshold


@dataclass
class TaguchiLossResult:
    """Taguchi quality loss decomposition."""

    expected_loss: float = 0.0  # E[L] = k × [(μ-T)² + σ² + Var[μ]]
    bias_component: float = 0.0  # k × (μ - T)²
    variance_component: float = 0.0  # k × E[σ²]
    uncertainty_component: float = 0.0  # k × Var[μ]
    loss_constant: float = 0.0  # k = cost_at_spec / tolerance²


def bayesian_cpk(
    posterior: NormalGammaPosterior,
    lsl: float,
    usl: float,
    n_samples: int = 10000,
    seed: int = 42,
) -> BayesianCpkResult:
    """Compute full posterior distribution of Cpk via ancestral sampling.

    Samples (μ, σ) from the Normal-Gamma posterior, computes Cpk for each,
    returns the distribution.

    Args:
        posterior: Current belief state.
        lsl: Lower specification limit.
        usl: Upper specification limit.
        n_samples: Monte Carlo samples.
        seed: RNG seed.
    """
    rng = np.random.default_rng(seed)

    # Ancestral sampling: τ ~ Gamma(α, 1/β), μ|τ ~ N(μ_n, 1/(κ_n·τ))
    tau_samples = rng.gamma(posterior.alpha, 1 / posterior.beta, n_samples)
    tau_samples = np.maximum(tau_samples, 1e-15)
    sigma_samples = 1 / np.sqrt(tau_samples)
    mu_samples = rng.normal(posterior.mu, 1 / np.sqrt(posterior.kappa * tau_samples))

    # Cpk for each sample
    cpu = (usl - mu_samples) / (3 * sigma_samples)
    cpl = (mu_samples - lsl) / (3 * sigma_samples)
    cpk_samples = np.minimum(cpu, cpl)

    return BayesianCpkResult(
        median=float(np.median(cpk_samples)),
        mean=float(np.mean(cpk_samples)),
        ci_lower=float(np.percentile(cpk_samples, 2.5)),
        ci_upper=float(np.percentile(cpk_samples, 97.5)),
        p_above_1=float(np.mean(cpk_samples > 1.0)),
        p_above_133=float(np.mean(cpk_samples > 1.33)),
        p_above_167=float(np.mean(cpk_samples > 1.67)),
        samples=cpk_samples.tolist(),
    )


def cpk_trajectory(
    data: list[float] | np.ndarray,
    lsl: float,
    usl: float,
    window: int = 30,
    threshold: float = 1.33,
    n_samples: int = 5000,
) -> CpkTrajectoryResult:
    """Rolling Bayesian Cpk over time with trend detection.

    Args:
        data: Process observations in time order.
        lsl: Lower spec limit.
        usl: Upper spec limit.
        window: Rolling window size.
        threshold: Cpk threshold for P(capable).
        n_samples: Samples per window.
    """
    from scipy import stats

    x = np.asarray(data, dtype=float)
    n = len(x)
    points = []

    for i in range(window, n + 1):
        segment = x[i - window:i]
        post = NormalGammaPosterior(
            mu=float(np.mean(segment[:5])),
            kappa=1, alpha=2,
            beta=2 * float(np.var(segment[:5])) if np.var(segment[:5]) > 0 else 1,
        )
        post.update(segment)

        cpk_result = bayesian_cpk(post, lsl, usl, n_samples=n_samples, seed=42 + i)
        points.append(CpkTrajectoryPoint(
            index=i - 1,
            median=cpk_result.median,
            ci_lower=cpk_result.ci_lower,
            ci_upper=cpk_result.ci_upper,
            p_capable=cpk_result.p_above_133 if threshold == 1.33 else float(np.mean(np.array(cpk_result.samples) > threshold)),
        ))

    # Trend analysis on Cpk medians
    if len(points) >= 10:
        medians = np.array([p.median for p in points])
        t_vals = np.arange(len(medians))
        slope, intercept, r, p_val, se = stats.linregress(t_vals, medians)

        # Project time to threshold crossing
        if slope < 0 and medians[-1] > threshold:
            obs_to_cross = int((threshold - intercept) / slope - len(medians))
            obs_to_cross = max(0, obs_to_cross)
        else:
            obs_to_cross = None
    else:
        slope = 0.0
        p_val = 1.0
        obs_to_cross = None

    return CpkTrajectoryResult(
        points=points,
        trend_slope=float(slope),
        trend_p_value=float(p_val),
        obs_to_threshold=obs_to_cross,
    )


def taguchi_loss(
    posterior: NormalGammaPosterior,
    target: float,
    cost_at_spec: float,
    tolerance: float,
) -> TaguchiLossResult:
    """Bayesian Taguchi quality loss decomposition.

    E[L] = k × [(μ - T)² + E[σ²] + Var[μ]]

    Three components:
    - Bias: how far the process mean is from target
    - Variance: inherent process variation
    - Uncertainty: our uncertainty about where the mean actually is

    Args:
        posterior: Current belief.
        target: Target value.
        cost_at_spec: Cost of a unit at the specification limit.
        tolerance: Distance from target to spec limit.
    """
    k = cost_at_spec / tolerance ** 2 if tolerance > 0 else 0

    bias = (posterior.mu - target) ** 2
    variance = posterior.variance_estimate if posterior.variance_estimate < float("inf") else 0
    # Var[μ] = β / ((α-1) × κ) for the Normal-Inverse-Gamma posterior (requires α > 1)
    uncertainty = posterior.beta / ((posterior.alpha - 1) * posterior.kappa) if posterior.alpha > 1 and posterior.kappa > 0 else 0

    return TaguchiLossResult(
        expected_loss=k * (bias + variance + uncertainty),
        bias_component=k * bias,
        variance_component=k * variance,
        uncertainty_component=k * uncertainty,
        loss_constant=k,
    )
