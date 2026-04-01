"""Prior elicitation — convert expert knowledge to NormalGamma hyperparameters.

"I think the mean is around 25 ± 0.5 and the standard deviation is about 0.01."
→ NormalGammaPosterior(mu=25, kappa=4, alpha=50, beta=0.005)

Encodes degrees of belief, not data. The prior gets overwhelmed by
real observations after ~20-50 data points (depending on confidence).
"""

from __future__ import annotations

import math

from .posterior import NormalGammaPosterior


def from_expert(
    expected_mean: float,
    mean_uncertainty: float,
    expected_std: float,
    std_confidence: str = "moderate",
) -> NormalGammaPosterior:
    """Convert expert belief to NormalGamma prior.

    Args:
        expected_mean: "I think the mean is about ___"
        mean_uncertainty: "I'm sure within ± ___" (like a 95% range)
        expected_std: "The standard deviation is about ___"
        std_confidence: How sure about the std estimate:
            'weak' — barely a guess (≈5 equivalent observations)
            'moderate' — reasonable estimate (≈20 equivalent observations)
            'strong' — very confident (≈50 equivalent observations)
            'data' — based on historical data (≈100 equivalent observations)
    """
    confidence_map = {
        "weak": 5,
        "moderate": 20,
        "strong": 50,
        "data": 100,
    }
    n_equiv = confidence_map.get(std_confidence, 20)

    # kappa controls how tightly we believe in the mean
    # mean_uncertainty ≈ 2 × std / sqrt(kappa) → kappa ≈ (2 × std / uncertainty)²
    if mean_uncertainty > 0 and expected_std > 0:
        kappa = (2 * expected_std / mean_uncertainty) ** 2
        kappa = max(0.1, min(kappa, 1000))
    else:
        kappa = 1.0

    # alpha and beta encode belief about variance
    # E[σ²] = β/(α-1), so β = E[σ²] × (α-1)
    # α ≈ n_equiv/2 (effective degrees of freedom)
    alpha = max(n_equiv / 2, 1.5)
    beta = expected_std ** 2 * (alpha - 1) if alpha > 1 else expected_std ** 2

    return NormalGammaPosterior(
        mu=expected_mean,
        kappa=kappa,
        alpha=alpha,
        beta=beta,
    )


def from_historical(
    data_mean: float,
    data_std: float,
    n_observations: int,
    discount: float = 1.0,
) -> NormalGammaPosterior:
    """Convert historical data summary to prior.

    Args:
        data_mean: Historical sample mean.
        data_std: Historical sample standard deviation.
        n_observations: How many observations the historical data had.
        discount: 0-1, how much to trust the historical data.
                  1.0 = full trust, 0.5 = halve the effective sample size.
    """
    n_eff = n_observations * discount

    return NormalGammaPosterior(
        mu=data_mean,
        kappa=max(n_eff, 0.01),
        alpha=max(n_eff / 2, 0.5),
        beta=data_std ** 2 * max(n_eff / 2 - 1, 0.01),
    )


def from_specification(
    target: float,
    usl: float,
    lsl: float,
    expected_cpk: float = 1.33,
) -> NormalGammaPosterior:
    """Generate prior from specification limits and expected capability.

    "The process should be centered at target with Cpk ≈ 1.33."
    → implies σ ≈ (USL - LSL) / (6 × Cpk)

    Args:
        target: Process target.
        usl: Upper specification limit.
        lsl: Lower specification limit.
        expected_cpk: Expected process capability.
    """
    tol = usl - lsl
    expected_std = tol / (6 * expected_cpk) if expected_cpk > 0 else tol / 6

    # Moderate confidence — we're guessing from specs, not data
    return from_expert(
        expected_mean=target,
        mean_uncertainty=tol * 0.1,  # 10% of tolerance
        expected_std=expected_std,
        std_confidence="moderate",
    )


def uninformative() -> NormalGammaPosterior:
    """Jeffreys uninformative prior.

    Minimal prior information. The data speaks for itself.
    Converges after ~10 observations.
    """
    return NormalGammaPosterior(mu=0, kappa=0.001, alpha=0.001, beta=0.001)
