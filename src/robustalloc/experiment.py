"""Run a whole configuration and collect every table."""

from __future__ import annotations

from dataclasses import dataclass, replace

import pandas as pd

from .attribution import loss_attribution
from .backtest import BacktestResult, rebalance_dates, run_backtest
from .config import Config
from .statistics import (
    deflated_sharpe,
    holm,
    monthly_excess,
    sharpe,
    sharpe_difference_test,
    summary,
)
from .strategies import Rules, make_strategy


@dataclass
class Experiment:
    config: Config
    returns: pd.DataFrame
    risk_free: pd.Series
    results: dict[str, BacktestResult]
    performance: pd.DataFrame
    tests: pd.DataFrame
    subperiods: pd.DataFrame
    sensitivity: pd.DataFrame
    attribution: pd.DataFrame


def _run(
    config: Config, returns: pd.DataFrame, risk_free: pd.Series, name: str, offset: int = 0
) -> BacktestResult:
    # Every variant starts on the same date, whatever its windows
    history = max(config.rules.mean_days, config.rules.cov_days, Rules().mean_days)
    dates = rebalance_dates(returns.index, history, config.every_months, offset)
    strategy = make_strategy(rules=config.rules, **config.strategies[name])
    return run_backtest(returns, risk_free, strategy, dates, config.cost_bps)


def variants(config: Config) -> dict[str, tuple[Config, int]]:
    """One change at a time from the base case: configuration and start offset."""
    rules = config.rules
    out: dict[str, tuple[Config, int]] = {"base case": (config, 0)}
    for offset in range(1, config.every_months):
        out[f"start {offset} month{'s' * (offset > 1)} later"] = (config, offset)
    for months in (1, 3, 6, 12):
        if months != config.every_months:
            label = "rebalance every month" if months == 1 else f"rebalance every {months} months"
            out[label] = (replace(config, every_months=months), 0)
    for bps in (0, 25, 50):
        out[f"costs {bps} bps"] = (replace(config, cost_bps=bps), 0)
    for label, changes in {
        "risk aversion 3": {"gamma": 3.0},
        "risk aversion 10": {"gamma": 10.0},
        "maximum weight 30%": {"max_weight": 0.30},
        "no maximum weight": {"max_weight": 1.0},
        "mean window 3 years": {"mean_days": 756},
        "covariance window 2 years": {"cov_days": 504},
        "covariance from 5-day returns": {"cov_step": 5},
    }.items():
        out[label] = (replace(config, rules=replace(rules, **changes)), 0)
    return out


def run_experiment(config: Config, returns: pd.DataFrame, risk_free: pd.Series) -> Experiment:
    """Backtests, tests, sub-periods, sensitivity and simulations."""
    results = {name: _run(config, returns, risk_free, name) for name in config.strategies}
    monthly = {name: monthly_excess(r.net, risk_free) for name, r in results.items()}

    performance = pd.DataFrame(
        {
            name: summary(r.net, risk_free)
            | {
                "gross_sharpe": sharpe(monthly_excess(r.gross, risk_free)),
                "turnover": r.turnover,
                "average_largest_weight": r.weights.max(axis=1).mean(),
            }
            for name, r in results.items()
        }
    ).T

    names = [config.benchmark, *config.primary]
    sensitivity = pd.DataFrame(
        {
            label: {
                name: sharpe(
                    monthly_excess(_run(variant, returns, risk_free, name, offset).net, risk_free)
                )
                for name in names
            }
            for label, (variant, offset) in variants(config).items()
        }
    ).T

    tests = pd.DataFrame(
        {
            name: sharpe_difference_test(monthly[name], monthly[config.benchmark])
            for name in config.primary
        }
    ).T
    tests["p_holm"] = holm(tests["p_value"])
    # Every Sharpe ratio computed here counts as a trial, except those of the benchmark
    trials = [sharpe(monthly[name]) for name in results if name != config.benchmark]
    trials += sensitivity[config.primary].iloc[1:].to_numpy().ravel().tolist()
    tests["deflated_sharpe"] = [deflated_sharpe(monthly[name], trials) for name in config.primary]
    tests.attrs["n_trials"] = len(trials)

    rows = {}
    for label, (start, end) in config.subperiods.items():
        for name in names:
            part = results[name].net.loc[start:end]
            rows[(label, name)] = summary(part, risk_free) | (
                sharpe_difference_test(
                    monthly_excess(part, risk_free),
                    monthly_excess(results[config.benchmark].net.loc[start:end], risk_free),
                )
                if name != config.benchmark
                else {}
            )
    subperiods = pd.DataFrame(rows).T
    if rows:
        subperiods.index.names = ["period", "strategy"]

    excess = returns.sub(risk_free, axis=0)
    attribution = pd.concat(
        {
            "normal returns": loss_attribution(excess, config.rules, config.simulations),
            "resampled history": loss_attribution(
                excess, config.rules, config.simulations, block=21
            ),
        },
        names=["world", "portfolio"],
    )
    return Experiment(
        config,
        returns,
        risk_free,
        results,
        performance,
        tests,
        subperiods,
        sensitivity,
        attribution,
    )
