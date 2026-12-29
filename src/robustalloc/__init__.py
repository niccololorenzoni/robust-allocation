"""Out-of-sample testing of portfolio rules with estimated inputs."""

from .backtest import BacktestResult, rebalance_dates, run_backtest
from .config import Config, load_config
from .strategies import Rules, make_strategy, register_covariance, register_mean

__all__ = [
    "BacktestResult",
    "Config",
    "Rules",
    "load_config",
    "make_strategy",
    "rebalance_dates",
    "register_covariance",
    "register_mean",
    "run_backtest",
]
__version__ = "0.1.0"
