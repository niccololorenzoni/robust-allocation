"""Command line: ``robustalloc download|check|run CONFIG``."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .data import download_prices, quality_report, read_prices, to_returns


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="robustalloc", description=__doc__)
    parser.add_argument("command", choices=["download", "check", "run"])
    parser.add_argument("config", type=Path, help="TOML file of the experiment")
    parser.add_argument("--prices", type=Path, help="CSV of prices (default: data/<name>.csv)")
    parser.add_argument("--output", type=Path, help="folder (default: results/<name>)")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    path = args.prices or Path("data") / f"{config.name}.csv"
    if args.command == "download":
        prices = download_prices([*config.assets, *filter(None, [config.risk_free])], path)
        print(f"Saved {len(prices):,} days of {prices.shape[1]} series to {path}")
        return
    if not path.exists():
        parser.error(f"{path} not found: run 'robustalloc download {args.config}' first")

    returns, cash = to_returns(
        read_prices(path),
        list(config.assets),
        config.risk_free,
        config.start,
        config.end,
        config.corrections,
    )
    returns = returns.rename(columns=config.assets)
    if args.command == "check":
        print(quality_report(returns).round(3).to_string())
        return

    from .experiment import run_experiment
    from .report import write_report

    summary = write_report(
        run_experiment(config, returns, cash), args.output or Path("results") / config.name
    )
    print(summary.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
