import numpy as np
import pytest

from robustalloc import estimators as est


@pytest.fixture
def window(market):
    return market[0].to_numpy()[-1260:]


def test_ledoit_wolf_matches_scikit_learn(window):
    covariance = pytest.importorskip("sklearn.covariance")
    np.testing.assert_allclose(
        est.ledoit_wolf(window) / 252, covariance.ledoit_wolf(window)[0], rtol=1e-10
    )


def test_ledoit_wolf_is_well_conditioned_with_few_days(window):
    short = window[:6]
    assert np.linalg.cond(est.ledoit_wolf(short)) < np.linalg.cond(est.sample_covariance(short))


def test_ewma_with_no_decay_is_the_plain_second_moment(window):
    expected = 252 * window.T @ window / len(window)
    np.testing.assert_allclose(est.ewma_covariance(window, decay=1.0), expected)


def test_bayes_stein_stays_between_sample_and_common_mean(window):
    cov = est.sample_covariance(window)
    sample = est.sample_mean(window, cov, 5)
    shrunk = est.bayes_stein(window, cov, 5)
    assert np.ptp(shrunk) < np.ptp(sample)
    # Same ranking: every mean moves the same share of the way to one point
    assert (np.argsort(shrunk) == np.argsort(sample)).all()


def test_black_litterman_equals_the_general_formula(window):
    gamma, tau, years = 5, 0.05, 5
    cov = est.ledoit_wolf(window)
    prior = gamma * cov @ np.full(4, 0.25)
    views = est.sample_mean(window, cov, gamma)
    a, b = np.linalg.inv(tau * cov), np.linalg.inv(cov / years)
    expected = np.linalg.solve(a + b, a @ prior + b @ views)
    np.testing.assert_allclose(est.black_litterman(window, cov, gamma, tau), expected)
