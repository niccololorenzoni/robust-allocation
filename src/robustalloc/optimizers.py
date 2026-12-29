"""Long-only, fully invested portfolios with a maximum weight per asset."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def equal_weight(n_assets: int) -> np.ndarray:
    """The 1/N portfolio."""
    return np.full(n_assets, 1 / n_assets)


def inverse_volatility(cov: np.ndarray) -> np.ndarray:
    """Weights proportional to one over volatility."""
    inverse = 1 / np.sqrt(np.diag(cov))
    return inverse / inverse.sum()


def mean_variance(
    mean: np.ndarray, cov: np.ndarray, gamma: float, max_weight: float = 1.0
) -> np.ndarray:
    """Maximise ``w'mean - gamma/2 w'cov w`` with ``0 <= w <= max_weight`` and ``sum(w) = 1``."""
    n = len(mean)
    if max_weight * n < 1 - 1e-12:
        raise ValueError(f"max_weight {max_weight} is too low for {n} assets")
    result = minimize(
        lambda w: gamma / 2 * w @ cov @ w - mean @ w,
        equal_weight(n),
        jac=lambda w: gamma * cov @ w - mean,
        method="SLSQP",
        bounds=[(0, max_weight)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)},
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(f"Optimiser did not converge: {result.message}")
    weights = np.clip(result.x, 0, max_weight)
    return weights / weights.sum()


def minimum_variance(cov: np.ndarray, max_weight: float = 1.0) -> np.ndarray:
    """Portfolio with the lowest variance under the same constraints."""
    scale = np.trace(cov) / len(cov)  # rescaling helps the solver and changes no weight
    return mean_variance(np.zeros(len(cov)), cov / scale, 1.0, max_weight)
