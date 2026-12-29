"""A strategy turns a window of past excess returns into weights.

Mean and covariance estimators are looked up by name, so a new one is available in the
configuration files as soon as it is registered.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import estimators as est
from . import optimizers as opt

Strategy = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Rules:
    """Choices shared by every strategy, fixed before looking at the results."""

    mean_days: int = 1260
    cov_days: int = 252
    gamma: float = 5.0
    max_weight: float = 0.40
    cov_step: int = 1  # covariances from sums of this many days (1 = daily returns)


MEANS: dict[str, Callable] = {
    "sample": est.sample_mean,
    "bayes_stein": est.bayes_stein,
    "black_litterman": est.black_litterman,
}
COVARIANCES: dict[str, Callable] = {
    "sample": est.sample_covariance,
    "ledoit_wolf": est.ledoit_wolf,
    "ewma": est.ewma_covariance,
}


def register_mean(name: str, function: Callable) -> None:
    """Add ``function(returns, cov, gamma) -> annual excess returns``."""
    MEANS[name] = function


def register_covariance(name: str, function: Callable) -> None:
    """Add ``function(returns) -> annual covariance matrix``."""
    COVARIANCES[name] = function


def _find(table: dict[str, Callable], name: str, kind: str) -> Callable:
    if name not in table:
        raise ValueError(f"Unknown {kind} '{name}'. Available: {', '.join(sorted(table))}")
    return table[name]


def make_strategy(
    kind: str, rules: Rules, mean: str = "sample", covariance: str = "sample"
) -> Strategy:
    """Build a strategy of one of these kinds:
    equal_weight, inverse_volatility, minimum_variance, mean_variance."""
    estimator = _find(COVARIANCES, covariance, "covariance")
    step = rules.cov_step

    def cov_function(window: np.ndarray) -> np.ndarray:
        if step == 1:
            return estimator(window)
        n = len(window) // step
        return estimator(window[-n * step :].reshape(n, step, -1).sum(axis=1)) / step

    mean_function = _find(MEANS, mean, "mean")

    if kind == "equal_weight":
        return lambda history: opt.equal_weight(history.shape[1])
    if kind == "inverse_volatility":
        return lambda history: opt.inverse_volatility(cov_function(history[-rules.cov_days :]))
    if kind == "minimum_variance":
        return lambda history: opt.minimum_variance(
            cov_function(history[-rules.cov_days :]), rules.max_weight
        )
    if kind == "mean_variance":

        def weights(history: np.ndarray) -> np.ndarray:
            cov = cov_function(history[-rules.cov_days :])
            mu = mean_function(history[-rules.mean_days :], cov, rules.gamma)
            return opt.mean_variance(mu, cov, rules.gamma, rules.max_weight)

        return weights
    raise ValueError(f"Unknown strategy kind '{kind}'")
