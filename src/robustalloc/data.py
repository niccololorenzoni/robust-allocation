"""Prices: download from Yahoo Finance or read any CSV with one column per asset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def download_prices(tickers: list[str], path: str | Path) -> pd.DataFrame:
    """Download closes adjusted for dividends and splits, and save them as CSV.

    Data belong to their providers: use them for research and do not redistribute them.
    """
    try:
        import yfinance
    except ImportError as error:
        raise ImportError("Install the download extra: pip install -e '.[yahoo]'") from error
    raw = yfinance.download(
        tickers, period="max", interval="1d", auto_adjust=True, progress=False, threads=False
    )
    prices = raw["Close"].reindex(columns=tickers)
    empty = prices.columns[prices.isna().all()].tolist()
    if empty:
        raise RuntimeError(f"No data returned for: {', '.join(empty)}")
    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None)
    prices.index.name = "date"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path)
    return prices


def read_prices(path: str | Path) -> pd.DataFrame:
    """Read a CSV whose first column is the date."""
    prices = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    if prices.index.has_duplicates:
        raise ValueError(f"Duplicate dates in {path}")
    return prices


def to_returns(
    prices: pd.DataFrame,
    assets: list[str],
    risk_free: str | None,
    start: str | None = None,
    end: str | None = None,
    corrections: list[dict] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Daily returns on the days when every asset has a price, and the daily cash return.

    ``risk_free`` is a column with an annual yield in percent. The yield known the day
    before is used, so cash returns contain no future information. ``corrections`` replace
    single wrong returns: each one has an ``asset``, a ``date`` and a ``value``.
    """
    missing = [name for name in assets if name not in prices]
    if missing:
        raise ValueError(f"Missing price columns: {', '.join(missing)}")
    clean = prices[assets].dropna()
    if (clean <= 0).any().any():
        raise ValueError("Prices must be positive")
    returns = clean.pct_change().iloc[1:]
    for item in corrections or []:
        day = pd.Timestamp(item["date"])
        if day not in returns.index or item["asset"] not in returns:
            raise ValueError(f"Correction does not match the data: {item}")
        returns.loc[day, item["asset"]] = item["value"]
    if risk_free is None:
        cash = pd.Series(0.0, returns.index)
    else:
        cash = (prices[risk_free].ffill().shift(1) / 100 / 252).reindex(returns.index)
    returns, cash = returns.loc[start:end], cash.loc[start:end].rename("cash")
    if cash.isna().any():
        raise ValueError(f"'{risk_free}' has no value before {cash[cash.isna()].index[-1].date()}")
    return returns, cash


def quality_report(returns: pd.DataFrame, jump: float = 0.15) -> pd.DataFrame:
    """Simple warning signs, one row per asset."""
    return pd.DataFrame(
        {
            "first_day": returns.index[0].date(),
            "last_day": returns.index[-1].date(),
            "annual_return": (1 + returns).prod() ** (252 / len(returns)) - 1,
            "volatility": returns.std() * 252**0.5,
            "zero_days": (returns == 0).mean(),
            "largest_fall": returns.min(),
            "largest_rise": returns.max(),
            f"days_beyond_{jump:.0%}": (returns.abs() > jump).sum(),
        }
    )
