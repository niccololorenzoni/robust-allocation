"""Which input does the damage: expected returns or covariances?

A simulated world has known parameters. Each draw gives an investor a finite history; the
loss is the true utility given up by using estimates instead of the truth. Replacing one
estimate at a time with the truth splits the loss between the two inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .optimizers import mean_variance
from .strategies import COVARIANCES, MEANS, Rules


def _draw(
    rng: np.random.Generator, centred: np.ndarray, days: int, block: int | None
) -> np.ndarray:
    n, p = centred.shape
    if block is None:
        root = np.linalg.cholesky(np.cov(centred, rowvar=False))
        return rng.standard_normal((days, p)) @ root.T
    starts = rng.integers(0, n, size=days // block + 1)
    rows = (starts[:, None] + np.arange(block)).ravel()[:days] % n
    return centred[rows]


def loss_attribution(
    excess: pd.DataFrame,
    rules: Rules,
    n_simulations: int = 500,
    block: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Average annual utility loss, in percentage points, by source of error.

    The "true" parameters are the full-sample ones. ``block=None`` simulates normal returns;
    a number of days resamples blocks of history, keeping fat tails and volatility clusters.
    """
    values = excess.to_numpy()
    mu, cov = 252 * values.mean(axis=0), 252 * np.cov(values, rowvar=False)
    centred = values - values.mean(axis=0)
    rng = np.random.default_rng(seed)

    def utility(w: np.ndarray) -> float:
        return w @ mu - rules.gamma / 2 * w @ cov @ w

    def loss(m: np.ndarray, s: np.ndarray) -> float:
        return 100 * (best - utility(mean_variance(m, s, rules.gamma, rules.max_weight)))

    best = utility(mean_variance(mu, cov, rules.gamma, rules.max_weight))
    rows = []
    for _ in range(n_simulations):
        history = _draw(rng, centred, rules.mean_days, block) + mu / 252
        sample = COVARIANCES["sample"](history[-rules.cov_days :])
        shrunk = COVARIANCES["ledoit_wolf"](history[-rules.cov_days :])
        rows.append(
            {
                "both estimated": loss(MEANS["sample"](history, sample, rules.gamma), sample),
                "only mean estimated": loss(MEANS["sample"](history, cov, rules.gamma), cov),
                "only covariance estimated": loss(mu, sample),
                "Ledoit-Wolf covariance": loss(
                    MEANS["sample"](history, shrunk, rules.gamma), shrunk
                ),
                "Bayes-Stein + Ledoit-Wolf": loss(
                    MEANS["bayes_stein"](history, shrunk, rules.gamma), shrunk
                ),
                "Black-Litterman + Ledoit-Wolf": loss(
                    MEANS["black_litterman"](history, shrunk, rules.gamma), shrunk
                ),
                "equal weights": 100 * (best - utility(np.full(len(mu), 1 / len(mu)))),
            }
        )
    losses = pd.DataFrame(rows)
    return pd.DataFrame({"loss": losses.mean(), "std_error": losses.std() / np.sqrt(n_simulations)})
