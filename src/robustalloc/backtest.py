"""Walk-forward backtest: estimate on the past, hold, let weights drift, pay costs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .strategies import Strategy


@dataclass(frozen=True)
class BacktestResult:
    gross: pd.Series  # daily returns before costs
    net: pd.Series  # daily returns after costs
    weights: pd.DataFrame  # target weights on each rebalancing date
    traded: pd.Series  # sum of absolute weight changes on each rebalancing date

    @property
    def turnover(self) -> float:
        """Traded value per year, as a share of the portfolio (first purchase excluded)."""
        return self.traded.iloc[1:].sum() / (len(self.net) / 252)


def rebalance_dates(
    index: pd.DatetimeIndex, min_history: int, every_months: int, offset: int = 0
) -> pd.DatetimeIndex:
    """Last trading day of a month, every ``every_months``, once enough history exists.

    ``offset`` moves the first date forward by that many months. The last month of the
    sample is left out: it may be incomplete and nothing could be held after it.
    """
    days = pd.Series(index, index=index)
    month_ends = pd.DatetimeIndex(days.groupby(index.to_period("M")).last())[:-1]
    ready = month_ends[index.get_indexer(month_ends) + 1 >= min_history]
    return ready[offset::every_months]


def run_backtest(
    returns: pd.DataFrame,
    risk_free: pd.Series,
    strategy: Strategy,
    dates: pd.DatetimeIndex,
    cost_bps: float = 10.0,
) -> BacktestResult:
    """Run one strategy.

    On each date the strategy sees excess returns up to and including that day; the new
    weights earn returns from the next trading day. Costs are ``cost_bps`` on every unit
    of value bought or sold, and are taken from the first day of the new holding period.
    """
    if len(dates) == 0:
        raise ValueError("No rebalancing date: the sample is shorter than the estimation window")
    values = returns.to_numpy()
    excess = values - risk_free.to_numpy()[:, None]
    positions = returns.index.get_indexer(dates)
    ends = np.append(positions[1:], len(returns) - 1)

    held = np.zeros(values.shape[1])
    gross, net, targets, traded = [], [], [], []
    for start, end in zip(positions, ends, strict=True):
        target = strategy(excess[: start + 1])
        trade = np.abs(target - held).sum()
        cost = trade * cost_bps / 10_000
        growth = target * np.cumprod(1 + values[start + 1 : end + 1], axis=0)
        wealth = growth.sum(axis=1)
        daily = wealth / np.append(1.0, wealth[:-1]) - 1
        after_cost = daily.copy()
        after_cost[0] = (1 - cost) * (1 + daily[0]) - 1
        gross.append(daily)
        net.append(after_cost)
        targets.append(target)
        traded.append(trade)
        held = growth[-1] / wealth[-1]

    days = returns.index[positions[0] + 1 :]
    return BacktestResult(
        gross=pd.Series(np.concatenate(gross), days, name="gross"),
        net=pd.Series(np.concatenate(net), days, name="net"),
        weights=pd.DataFrame(targets, dates, returns.columns),
        traded=pd.Series(traded, dates, name="traded"),
    )
