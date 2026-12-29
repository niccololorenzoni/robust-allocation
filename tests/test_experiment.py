from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from robustalloc import load_config, register_mean
from robustalloc.data import to_returns
from robustalloc.experiment import run_experiment
from robustalloc.strategies import MEANS, Rules

CONFIGS = Path(__file__).parent.parent / "configs"


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.toml")), ids=lambda p: p.stem)
def test_shipped_configurations_load(path):
    config = load_config(path)
    assert config.name == path.stem


def test_whole_experiment_runs_with_a_custom_estimator(market):
    returns, cash = market
    register_mean("zero", lambda returns, cov, gamma: np.zeros(returns.shape[1]))
    try:
        base = load_config(CONFIGS / "long_history.toml")
        config = replace(
            base,
            strategies=base.strategies | {"Zero": {"kind": "mean_variance", "mean": "zero"}},
            primary=["Markowitz", "Zero"],
            subperiods={},
            simulations=5,
            rules=Rules(),
        )
        out = run_experiment(config, returns, cash)
    finally:
        del MEANS["zero"]
    assert "Zero" in out.performance.index
    assert out.performance.notna().all().all()
    assert (out.attribution["loss"] >= -1e-6).all()


def test_cash_uses_the_yield_of_the_day_before(market):
    returns, _ = market
    prices = (1 + returns).cumprod()
    prices["yield"] = np.arange(len(prices), dtype=float)
    out, cash = to_returns(prices, list("ABCD"), "yield")
    assert cash.iloc[4] == pytest.approx(4 / 100 / 252)
    np.testing.assert_allclose(out, returns.iloc[1:])
    fixed, _ = to_returns(
        prices,
        list("ABCD"),
        "yield",
        corrections=[{"asset": "B", "date": out.index[9], "value": 0.5}],
    )
    assert fixed.iloc[9]["B"] == 0.5 and (fixed != out).sum().sum() == 1
    with pytest.raises(ValueError, match="Missing"):
        to_returns(prices, ["A", "Z"], "yield")
