"""Estimators of expected excess returns and covariances, all annualised."""

from __future__ import annotations

import numpy as np

DAYS = 252


# ---------------------------------------------------------------- covariance


def sample_covariance(returns: np.ndarray) -> np.ndarray:
    """Sample covariance matrix."""
    return DAYS * np.cov(returns, rowvar=False)


def ledoit_wolf(returns: np.ndarray) -> np.ndarray:
    """Shrink the sample covariance towards a scaled identity (Ledoit and Wolf, 2004).

    The intensity is estimated from the data: no parameter to choose.
    """
    n, p = returns.shape
    x = returns - returns.mean(axis=0)
    sample = x.T @ x / n
    target = np.trace(sample) / p * np.eye(p)
    distance = np.sum((sample - target) ** 2)
    if distance == 0:
        return DAYS * sample
    # Mean squared error of the sample covariance, summed over its entries
    error = (np.sum((x**2).T @ (x**2)) / n - np.sum(sample**2)) / n
    intensity = min(error / distance, 1.0)
    return DAYS * (intensity * target + (1 - intensity) * sample)


def ewma_covariance(returns: np.ndarray, decay: float = 0.94) -> np.ndarray:
    """Exponentially weighted covariance, recent days count more (zero-mean convention)."""
    weights = decay ** np.arange(len(returns) - 1, -1, -1)
    weights /= weights.sum()
    return DAYS * (returns * weights[:, None]).T @ returns


# ---------------------------------------------------------- expected returns


def sample_mean(returns: np.ndarray, cov: np.ndarray, gamma: float) -> np.ndarray:
    """Average past excess return."""
    return DAYS * returns.mean(axis=0)


def bayes_stein(returns: np.ndarray, cov: np.ndarray, gamma: float) -> np.ndarray:
    """Pull the sample means towards one common mean (Jorion, 1986).

    The common mean is that of the minimum variance portfolio. Returns are first summed
    into 21-day blocks, so the intensity does not depend on day-to-day noise.
    """
    size = 21
    n_blocks = len(returns) // size
    blocks = returns[len(returns) - n_blocks * size :].reshape(n_blocks, size, -1).sum(axis=1)
    n, p = blocks.shape
    if n <= p + 2:
        raise ValueError(f"Bayes-Stein needs more than {p + 2} blocks of 21 days, got {n}")
    mean = blocks.mean(axis=0)
    precision = np.linalg.inv(np.cov(blocks, rowvar=False))
    common = precision.sum(axis=0) @ mean / precision.sum()
    gap = mean - common
    strength = (p + 2) * (n - 1) / ((n - p - 2) * max(gap @ precision @ gap, 1e-12))
    intensity = strength / (n + strength)
    return DAYS / size * ((1 - intensity) * mean + intensity * common)


def black_litterman(
    returns: np.ndarray, cov: np.ndarray, gamma: float, tau: float = 0.05
) -> np.ndarray:
    """Blend the returns implied by equal weights with the sample means.

    Prior: the excess returns that make 1/N optimal, uncertainty ``tau * cov``. Views: one
    per asset, its sample mean, with its own sampling error ``cov / years``. With these two
    choices the Black-Litterman formula becomes a weighted average.
    """
    p = returns.shape[1]
    prior = gamma * cov @ np.full(p, 1 / p)
    years = len(returns) / DAYS
    weight_of_data = tau / (tau + 1 / years)
    return prior + weight_of_data * (DAYS * returns.mean(axis=0) - prior)
