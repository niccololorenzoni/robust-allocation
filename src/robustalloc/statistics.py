"""Performance measures and the tests that say how much to trust them."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EULER = 0.5772156649015329


def monthly_excess(daily: pd.Series, risk_free: pd.Series) -> pd.Series:
    """Compound daily returns and cash by month, then subtract."""
    month = daily.index.to_period("M")
    cash = risk_free.reindex(daily.index)
    return (1 + daily).groupby(month).prod() - (1 + cash).groupby(month).prod()


def sharpe(monthly: pd.Series) -> float:
    """Annualised Sharpe ratio of monthly excess returns."""
    return float(np.sqrt(12) * monthly.mean() / monthly.std())


def max_drawdown(daily: pd.Series) -> float:
    """Largest fall from a previous peak (a negative number)."""
    wealth = np.append(1.0, (1 + daily).cumprod())
    return float((wealth / np.maximum.accumulate(wealth) - 1).min())


def summary(daily: pd.Series, risk_free: pd.Series) -> dict[str, float]:
    """Headline measures of one return series."""
    monthly = monthly_excess(daily, risk_free)
    years = len(daily) / 252
    return {
        "annual_return": float((1 + daily).prod() ** (1 / years) - 1),
        "volatility": float(np.sqrt(12) * monthly.std()),
        "sharpe": sharpe(monthly),
        "max_drawdown": max_drawdown(daily),
        "final_value_of_1": float((1 + daily).prod()),
    }


def sharpe_difference_test(a: pd.Series, b: pd.Series, lags: int = 6) -> dict[str, float]:
    """Test whether two Sharpe ratios differ (Ledoit and Wolf, 2008, HAC version).

    Uses the delta method on the first two moments, with a Bartlett-kernel covariance that
    allows for autocorrelation and volatility clustering. Inputs are monthly excess returns.
    """
    if not a.index.equals(b.index):
        raise ValueError("The two series must cover the same months")
    x = np.column_stack([a, b, a**2, b**2])
    n = len(x)
    m = x.mean(axis=0)
    var_a, var_b = m[2] - m[0] ** 2, m[3] - m[1] ** 2
    difference = m[0] / np.sqrt(var_a) - m[1] / np.sqrt(var_b)
    gradient = np.array(
        [
            m[2] / var_a**1.5,
            -m[3] / var_b**1.5,
            -0.5 * m[0] / var_a**1.5,
            0.5 * m[1] / var_b**1.5,
        ]
    )
    centred = x - m
    long_run = centred.T @ centred / n
    for lag in range(1, lags + 1):
        cross = centred[lag:].T @ centred[:-lag] / n
        long_run += (1 - lag / (lags + 1)) * (cross + cross.T)
    error = np.sqrt(gradient @ long_run @ gradient / n)
    p_value = 2 * stats.norm.sf(abs(difference) / error) if error > 0 else 1.0
    return {
        "difference": float(np.sqrt(12) * difference),
        "std_error": float(np.sqrt(12) * error),
        "p_value": float(p_value),
    }


def holm(p_values: pd.Series) -> pd.Series:
    """Holm correction: p-values adjusted for the number of comparisons."""
    ordered = p_values.sort_values()
    steps = len(ordered) - np.arange(len(ordered))
    adjusted = np.minimum(np.maximum.accumulate(ordered.to_numpy() * steps), 1)
    return pd.Series(adjusted, ordered.index).reindex(p_values.index)


def deflated_sharpe(monthly: pd.Series, trial_sharpes: list[float]) -> float:
    """Probability that the Sharpe ratio beats the best expected from luck alone.

    Bailey and Lopez de Prado (2014). ``trial_sharpes`` holds the annualised Sharpe ratio
    of every variant that was tried, the selected one included.
    """
    n_trials = len(trial_sharpes)
    if n_trials < 2:
        raise ValueError("At least two trials are needed")
    spread = np.std(np.asarray(trial_sharpes) / np.sqrt(12), ddof=1)
    luck = spread * (
        (1 - EULER) * stats.norm.ppf(1 - 1 / n_trials)
        + EULER * stats.norm.ppf(1 - 1 / (n_trials * np.e))
    )
    observed = monthly.mean() / monthly.std()
    skew, kurtosis = stats.skew(monthly), stats.kurtosis(monthly, fisher=False)
    scale = np.sqrt(1 - skew * observed + (kurtosis - 1) / 4 * observed**2)
    return float(stats.norm.cdf((observed - luck) * np.sqrt(len(monthly) - 1) / scale))
