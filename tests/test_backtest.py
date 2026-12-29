import numpy as np
import pandas as pd
import pytest

from robustalloc import Rules, make_strategy, rebalance_dates, run_backtest

RULES = Rules(mean_days=756, cov_days=252)


def test_dates_are_month_ends_with_enough_history(market):
    index = market[0].index
    dates = rebalance_dates(index, 756, 3)
    assert index.get_loc(dates[0]) + 1 >= 756
    assert all(index[index.get_loc(d) + 1].month != d.month for d in dates)
    assert (np.diff(dates.year * 12 + dates.month) == 3).all()
    later = rebalance_dates(index, 756, 3, offset=1)
    assert (later[0].to_period("M") - dates[0].to_period("M")).n == 1


@pytest.mark.parametrize("mean", ["sample", "bayes_stein", "black_litterman"])
def test_no_look_ahead(market, mean):
    returns, cash = market
    dates = rebalance_dates(returns.index, 756, 3)
    strategy = make_strategy("mean_variance", RULES, mean, "ledoit_wolf")
    changed = returns.copy()
    changed.loc[changed.index > dates[4]] = 0.01 * np.random.default_rng(0).standard_normal(
        changed.loc[changed.index > dates[4]].shape
    )
    a = run_backtest(returns, cash, strategy, dates).weights
    b = run_backtest(changed, cash, strategy, dates).weights
    pd.testing.assert_frame_equal(a.iloc[:5], b.iloc[:5])
    assert not np.allclose(a.iloc[5:], b.iloc[5:])


def test_matches_a_day_by_day_simulation(market):
    returns, cash = market
    dates = rebalance_dates(returns.index, 756, 3)
    result = run_backtest(returns, cash, make_strategy("equal_weight", RULES), dates, cost_bps=20)
    holdings, wealth = np.zeros(4), []
    for day, row in returns.loc[dates[0] :].iterrows():
        holdings = holdings * (1 + row.to_numpy())
        total = holdings.sum() if holdings.any() else 1.0
        if day != dates[0]:
            wealth.append(total)
        if day in dates:
            cost = 0.002 * np.abs(total / 4 - holdings).sum()
            holdings = np.full(4, (total - cost) / 4)
    np.testing.assert_allclose((1 + result.net).cumprod(), wealth)


def test_costs_only_lower_returns(market):
    returns, cash = market
    dates = rebalance_dates(returns.index, 756, 3)
    strategy = make_strategy("mean_variance", RULES)
    free = run_backtest(returns, cash, strategy, dates, 0)
    paid = run_backtest(returns, cash, strategy, dates, 50)
    pd.testing.assert_series_equal(free.net, free.gross, check_names=False)
    assert (paid.net <= free.net + 1e-15).all()
    assert paid.traded.iloc[0] == pytest.approx(1)
