import numpy as np
import pytest

from robustalloc import optimizers as opt


def test_two_asset_solution_by_hand():
    # w1 = (m1 - m2 + gamma * s2^2) / (gamma * (s1^2 + s2^2)) without correlation
    mean, cov = np.array([0.06, 0.05]), np.diag([0.04, 0.09])
    expected = (0.01 + 5 * 0.09) / (5 * 0.13)
    np.testing.assert_allclose(opt.mean_variance(mean, cov, 5), [expected, 1 - expected], atol=1e-6)


def test_optimality_conditions_hold_on_random_problems():
    rng = np.random.default_rng(3)
    for _ in range(100):
        a = rng.standard_normal((40, 7)) * 0.03
        cov, mean = 252 * a.T @ a / 40, rng.normal(0.05, 0.05, 7)
        w = opt.mean_variance(mean, cov, 5, 0.4)
        assert w.sum() == pytest.approx(1)
        assert w.min() >= 0 and w.max() <= 0.4 + 1e-9
        # Moving weight from any asset that can fall to any that can rise must not help
        slope = mean - 5 * cov @ w
        assert slope[w < 0.4 - 1e-6].max() <= slope[w > 1e-6].min() + 1e-3


def test_infeasible_cap_is_refused():
    with pytest.raises(ValueError):
        opt.mean_variance(np.zeros(2), np.eye(2), 5, 0.4)


def test_risk_based_weights():
    cov = np.diag([0.01, 0.04])
    np.testing.assert_allclose(opt.inverse_volatility(cov), [2 / 3, 1 / 3])
    np.testing.assert_allclose(opt.minimum_variance(cov), [0.8, 0.2], atol=1e-6)
