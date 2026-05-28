"""Multivariate Bayesian process monitoring.

Watch p process characteristics simultaneously. Detect when the
JOINT distribution shifts — catches problems that univariate charts miss.

Uses a Normal-Wishart conjugate posterior for the multivariate case:
(μ, Σ) where μ is the mean vector and Σ is the covariance matrix.

Bayesian Hotelling T² — the multivariate equivalent of adaptive limits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class MultivariatePoint:
    """Per-observation multivariate monitoring result."""

    index: int
    values: list[float]
    t_squared: float  # Bayesian Hotelling T²
    threshold: float  # current control limit (adapts with evidence)
    alert: bool
    mahalanobis: float  # Mahalanobis distance from posterior mean
    contribution: list[float]  # per-variable contribution to T²


@dataclass
class NormalWishartPosterior:
    """Conjugate Normal-Wishart posterior for (μ, Σ) in p dimensions.

    Prior: μ|Σ ~ N(μ₀, Σ/κ₀), Σ⁻¹ ~ Wishart(ν₀, Λ₀⁻¹)

    Attributes:
        mu: p-vector, posterior mean
        kappa: precision scaling
        nu: degrees of freedom (> p - 1)
        Lambda: p×p scale matrix
    """

    mu: np.ndarray  # (p,)
    kappa: float
    nu: float
    Lambda: np.ndarray  # (p, p)

    def update(self, X: np.ndarray) -> "NormalWishartPosterior":
        """Batch update with n×p observation matrix. Returns self."""
        X = np.atleast_2d(X)
        n, p = X.shape

        x_bar = np.mean(X, axis=0)
        S = (X - x_bar).T @ (X - x_bar)  # n × scatter matrix

        kappa_new = self.kappa + n
        nu_new = self.nu + n
        mu_new = (self.kappa * self.mu + n * x_bar) / kappa_new
        Lambda_new = (
            self.Lambda
            + S
            + (self.kappa * n / kappa_new) * np.outer(x_bar - self.mu, x_bar - self.mu)
        )

        self.mu = mu_new
        self.kappa = kappa_new
        self.nu = nu_new
        self.Lambda = Lambda_new
        return self

    def update_single(self, x: np.ndarray) -> "NormalWishartPosterior":
        """O(p²) incremental update for one observation."""
        x = np.asarray(x, dtype=float)
        diff = x - self.mu

        kappa_new = self.kappa + 1
        mu_new = (self.kappa * self.mu + x) / kappa_new
        nu_new = self.nu + 1
        Lambda_new = self.Lambda + (self.kappa / kappa_new) * np.outer(diff, diff)

        self.mu = mu_new
        self.kappa = kappa_new
        self.nu = nu_new
        self.Lambda = Lambda_new
        return self

    @property
    def covariance_estimate(self) -> np.ndarray:
        """E[Σ] = Λ / (ν - p - 1)."""
        p = len(self.mu)
        denom = self.nu - p - 1
        if denom <= 0:
            return self.Lambda / max(self.nu, 1)
        return self.Lambda / denom

    @property
    def p(self) -> int:
        return len(self.mu)

    def copy(self) -> "NormalWishartPosterior":
        return NormalWishartPosterior(
            mu=self.mu.copy(), kappa=self.kappa,
            nu=self.nu, Lambda=self.Lambda.copy(),
        )


class MultivariateMonitor:
    """Bayesian multivariate process monitor.

    Maintains Normal-Wishart posterior over (μ, Σ). For each new
    observation vector, computes Bayesian Hotelling T² and adaptive
    control limits.

    The T² threshold adapts: wide early (uncertain), tight after
    convergence. Uses the posterior predictive F-distribution.

    Args:
        p: Number of process characteristics.
        prior: Starting belief (default: weak).
        alpha: Type I error rate for control limit (default 0.0027 ≈ 3σ equivalent).
        min_observations: Warm-up period before alerting.
    """

    def __init__(self, p: int, prior: NormalWishartPosterior | None = None,
                 alpha: float = 0.0027, min_observations: int = None):
        if prior is None:
            prior = NormalWishartPosterior(
                mu=np.zeros(p),
                kappa=0.01,
                nu=p + 1,  # minimum valid
                Lambda=np.eye(p) * 0.01,
            )
        self.posterior = prior
        self.alpha = alpha
        self.min_obs = min_observations or (2 * p + 5)
        self._points: list[MultivariatePoint] = []
        self._n = 0

    def process(self, x: list[float] | np.ndarray) -> MultivariatePoint:
        """Process one p-dimensional observation."""
        x = np.asarray(x, dtype=float)
        self._n += 1
        p = self.posterior.p

        # Compute T² BEFORE updating (test against posterior predictive)
        diff = x - self.posterior.mu
        cov_est = self.posterior.covariance_estimate
        # Scale by (kappa+1)/kappa for predictive covariance (accounts for mean uncertainty)
        pred_scale = (self.posterior.kappa + 1) / max(self.posterior.kappa, 1e-10)
        pred_cov = pred_scale * cov_est

        try:
            cov_inv = np.linalg.inv(pred_cov)
            t2 = float(diff @ cov_inv @ diff)
            mahal = math.sqrt(max(0, t2))
        except np.linalg.LinAlgError:
            t2 = 0.0
            mahal = 0.0

        # Per-variable contribution to T²
        contribution = []
        for j in range(p):
            if cov_est[j, j] > 0:
                contribution.append(diff[j] ** 2 / cov_est[j, j])
            else:
                contribution.append(0.0)

        # Adaptive threshold using posterior predictive F-distribution
        # T² ~ (p(κ+1)(ν-p+1)) / (κ(ν-2p)) × F(p, ν-2p+1)
        if self._n > self.min_obs and self.posterior.nu > 2 * p:
            df1 = p
            df2 = self.posterior.nu - 2 * p + 1
            scale = p * (self.posterior.kappa + 1) * (self.posterior.nu - p + 1) / (
                self.posterior.kappa * (self.posterior.nu - 2 * p)
            )
            threshold = float(stats.f.ppf(1 - self.alpha, df1, df2) * scale)
        else:
            threshold = float("inf")  # don't alert during warm-up

        alert = t2 > threshold if threshold < float("inf") else False

        point = MultivariatePoint(
            index=self._n - 1,
            values=x.tolist(),
            t_squared=t2,
            threshold=threshold,
            alert=alert,
            mahalanobis=mahal,
            contribution=contribution,
        )
        self._points.append(point)

        # Update posterior
        self.posterior.update_single(x)
        return point

    def process_batch(self, X: np.ndarray) -> list[MultivariatePoint]:
        """Process n×p matrix of observations."""
        X = np.atleast_2d(X)
        return [self.process(X[i]) for i in range(X.shape[0])]

    @property
    def points(self) -> list[MultivariatePoint]:
        return self._points

    def top_contributors(self, point: MultivariatePoint,
                         variable_names: list[str] | None = None) -> list[tuple[str, float]]:
        """Rank variables by their contribution to T² for a given point."""
        names = variable_names or [f"x{i+1}" for i in range(len(point.contribution))]
        ranked = sorted(zip(names, point.contribution), key=lambda x: x[1], reverse=True)
        return ranked
