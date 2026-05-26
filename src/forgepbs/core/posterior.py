"""Normal-Gamma conjugate posterior — the foundation of PBS.

Maintains a streaming belief over (μ, σ²) for a process characteristic.
O(1) updates. No batch reprocessing. The belief gets sharper with every observation.

Prior:  μ|τ ~ N(μ₀, 1/(κ₀·τ)),  τ ~ Gamma(α₀, β₀)
where τ = 1/σ² (precision).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class NormalGammaPosterior:
    """Conjugate Normal-Gamma posterior for (μ, τ=1/σ²).

    Start with a weak prior (kappa=0.01, alpha=0.01, beta=0.01).
    Feed observations. The posterior converges to the true process parameters.
    """

    mu: float = 0.0
    kappa: float = 0.01
    alpha: float = 0.01
    beta: float = 0.01

    _KAPPA_MAX = 1e8
    _BETA_MIN = 1e-15
    _BETA_MAX = 1e15

    def update(self, x: np.ndarray | list[float]) -> NormalGammaPosterior:
        """Batch update with observations. Returns self for chaining."""
        x = np.asarray(x, dtype=float).ravel()
        n = len(x)
        if n == 0:
            return self

        x_bar = float(np.mean(x))
        s2 = float(np.var(x))  # MLE variance (divide by n)

        kappa_new = min(self.kappa + n, self._KAPPA_MAX)
        mu_new = (self.kappa * self.mu + n * x_bar) / kappa_new
        alpha_new = self.alpha + n / 2.0
        beta_new = (
            self.beta
            + n * s2 / 2.0
            + self.kappa * n * (x_bar - self.mu) ** 2 / (2.0 * kappa_new)
        )
        beta_new = float(np.clip(beta_new, self._BETA_MIN, self._BETA_MAX))

        self.mu = mu_new
        self.kappa = kappa_new
        self.alpha = alpha_new
        self.beta = beta_new
        return self

    def update_single(self, x: float) -> NormalGammaPosterior:
        """O(1) incremental update for streaming. Returns self."""
        kappa_new = min(self.kappa + 1, self._KAPPA_MAX)
        mu_new = (self.kappa * self.mu + x) / kappa_new
        alpha_new = self.alpha + 0.5
        beta_new = self.beta + self.kappa * (x - self.mu) ** 2 / (2.0 * kappa_new)
        beta_new = float(np.clip(beta_new, self._BETA_MIN, self._BETA_MAX))

        self.mu = mu_new
        self.kappa = kappa_new
        self.alpha = alpha_new
        self.beta = beta_new
        return self

    @property
    def variance_estimate(self) -> float:
        """E[σ²] = β / (α - 1). Falls back to MAP β/(α+1) if α ≤ 1."""
        if self.alpha <= 1:
            return self.beta / (self.alpha + 1) if self.alpha > 0 else self.beta
        return self.beta / (self.alpha - 1)

    @property
    def std_estimate(self) -> float:
        """√E[σ²]."""
        v = self.variance_estimate
        return math.sqrt(v) if v < float("inf") else float("inf")

    @property
    def effective_n(self) -> float:
        """Effective sample size ≈ 2α (degrees of freedom)."""
        return 2 * self.alpha

    def marginal_mu(self) -> tuple[float, float, float]:
        """Marginal distribution of μ: Student-t(2α, μ, scale).

        Returns (df, loc, scale).
        """
        df = 2 * self.alpha
        loc = self.mu
        scale = math.sqrt(self.beta / (self.alpha * self.kappa)) if self.alpha > 0 and self.kappa > 0 else 1.0
        return (df, loc, scale)

    def predictive(self) -> tuple[float, float, float]:
        """Posterior predictive for next observation: Student-t(2α, μ, scale).

        Returns (df, loc, scale).
        """
        df = 2 * self.alpha
        loc = self.mu
        scale = math.sqrt(self.beta * (self.kappa + 1) / (self.alpha * self.kappa)) if self.alpha > 0 and self.kappa > 0 else 1.0
        return (df, loc, scale)

    def predictive_logpdf(self, x: float) -> float:
        """Log-density of posterior predictive at x."""
        df, loc, scale = self.predictive()
        return float(stats.t.logpdf(x, df, loc=loc, scale=scale))

    def predictive_interval(self, level: float = 0.95) -> tuple[float, float]:
        """Credible interval for next observation."""
        df, loc, scale = self.predictive()
        lo = float(stats.t.ppf((1 - level) / 2, df, loc=loc, scale=scale))
        hi = float(stats.t.ppf((1 + level) / 2, df, loc=loc, scale=scale))
        return (lo, hi)

    def copy(self) -> NormalGammaPosterior:
        """Deep copy."""
        return NormalGammaPosterior(mu=self.mu, kappa=self.kappa, alpha=self.alpha, beta=self.beta)

    def discount(self, factor: float) -> NormalGammaPosterior:
        """Discount for prior inheritance. Returns new posterior.

        Used by ChartGenealogy: child inherits discounted parent knowledge.
        factor < 1 makes the prior weaker (more uncertain).
        """
        return NormalGammaPosterior(
            mu=self.mu,
            kappa=self.kappa * factor,
            alpha=max(self.alpha * factor, 0.5),
            beta=self.beta * factor,
        )
