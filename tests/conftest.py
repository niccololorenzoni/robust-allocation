import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def market():
    """Seven years of simulated daily returns for four assets, and cash."""
    rng = np.random.default_rng(1)
    vol = np.array([0.16, 0.20, 0.06, 0.12]) / np.sqrt(252)
    corr = np.full((4, 4), 0.3) + 0.7 * np.eye(4)
    index = pd.bdate_range("2000-01-03", periods=1764)
    noise = rng.standard_normal((1764, 4)) @ np.linalg.cholesky(corr).T
    returns = pd.DataFrame(noise * vol + 0.0003, index, list("ABCD"))
    return returns, pd.Series(0.0001, index, name="cash")
