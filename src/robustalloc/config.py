"""Read an experiment from a TOML file."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .strategies import Rules


@dataclass(frozen=True)
class Config:
    name: str
    assets: dict[str, str]  # ticker -> label
    strategies: dict[str, dict]  # label -> arguments of make_strategy
    benchmark: str
    primary: list[str]  # strategies tested against the benchmark
    rules: Rules = field(default_factory=Rules)
    risk_free: str | None = None  # column with an annual yield in percent
    start: str | None = None
    end: str | None = None
    every_months: int = 3
    cost_bps: float = 10.0
    corrections: list[dict] = field(default_factory=list)  # asset, date, value, reason
    subperiods: dict[str, list[str]] = field(default_factory=dict)
    simulations: int = 500


def load_config(path: str | Path) -> Config:
    """Load and check a configuration file."""
    with open(path, "rb") as file:
        raw = tomllib.load(file)
    raw["risk_free"] = raw.get("risk_free") or None  # leave it out for zero cash returns
    raw["rules"] = Rules(**raw.get("rules", {}))
    config = Config(**raw)
    missing = {config.benchmark, *config.primary} - set(config.strategies)
    if missing:
        raise ValueError(f"Not defined under [strategies]: {', '.join(sorted(missing))}")
    return config
