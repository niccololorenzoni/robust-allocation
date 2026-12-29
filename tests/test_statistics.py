import numpy as np
import pandas as pd
import pytest

from robustalloc import statistics as st


def months(values):
    return pd.Series(values, pd.period_range("2000-01", periods=len(values), freq="M"))


def test_drawdown_counts_a_loss_on_the_first_day():
    assert st.max_drawdown(pd.Series([-0.1, 0.05, -0.5])) == pytest.approx(0.9 * 1.05 * 0.5 - 1)


def test_holm_by_hand():
    p = pd.Series({"a": 0.01, "b": 0.04, "c": 0.03})
    pd.testing.assert_series_equal(st.holm(p), pd.Series({"a": 0.03, "b": 0.06, "c": 0.06}))


def test_sharpe_test_agrees_with_the_sharpe_ratios():
    rng = np.random.default_rng(0)
    a, b = months(rng.normal(0.01, 0.04, 240)), months(rng.normal(0.005, 0.04, 240))
    out = st.sharpe_difference_test(a, b)
    assert out["difference"] == pytest.approx(st.sharpe(a) - st.sharpe(b), abs=0.01)
    assert st.sharpe_difference_test(b, a)["p_value"] == pytest.approx(out["p_value"])


def test_sharpe_test_rarely_rejects_when_nothing_differs():
    rng = np.random.default_rng(5)
    rejected = 0
    for _ in range(1000):
        x = rng.multivariate_normal([0.005, 0.005], [[0.0016, 0.0012], [0.0012, 0.0016]], 360)
        rejected += st.sharpe_difference_test(months(x[:, 0]), months(x[:, 1]))["p_value"] < 0.05
    assert 0.03 < rejected / 1000 < 0.09


def test_deflated_sharpe_falls_with_more_trials():
    a = months(np.random.default_rng(0).normal(0.01, 0.04, 240))
    few, many = [0.3, 0.8], [0.3, 0.8] * 50
    assert st.deflated_sharpe(a, many) < st.deflated_sharpe(a, few)
