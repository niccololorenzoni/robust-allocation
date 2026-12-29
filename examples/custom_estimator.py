"""Test your own estimator on your own data. Runs in seconds, with no download."""

import numpy as np
import pandas as pd

from robustalloc import Rules, make_strategy, rebalance_dates, register_mean, run_backtest
from robustalloc.statistics import monthly_excess, sharpe_difference_test, summary

# 1. Any DataFrame of daily returns works: here, ten simulated years of four assets.
rng = np.random.default_rng(42)
days = pd.bdate_range("2015-01-01", periods=2520)
volatility = np.array([0.16, 0.18, 0.07, 0.12]) / np.sqrt(252)
returns = pd.DataFrame(
    0.05 / 252 + volatility * rng.standard_normal((2520, 4)),
    index=days,
    columns=["Equity", "Emerging", "Bonds", "Gold"],
)
cash = pd.Series(0.02 / 252, index=days)


# 2. A new estimator: sample means pulled halfway towards their average.
def half_shrinkage(history, cov, gamma):
    mean = 252 * history.mean(axis=0)
    return 0.5 * mean + 0.5 * mean.mean()


register_mean("half_shrinkage", half_shrinkage)

# 3. Backtest it against 1/N.
rules = Rules(mean_days=756, cov_days=252, gamma=5, max_weight=0.5)
dates = rebalance_dates(returns.index, min_history=756, every_months=3)
mine = run_backtest(
    returns, cash, make_strategy("mean_variance", rules, "half_shrinkage", "ledoit_wolf"), dates
)
benchmark = run_backtest(returns, cash, make_strategy("equal_weight", rules), dates)

print(pd.DataFrame({"mine": summary(mine.net, cash), "1/N": summary(benchmark.net, cash)}).round(3))
print(sharpe_difference_test(monthly_excess(mine.net, cash), monthly_excess(benchmark.net, cash)))
