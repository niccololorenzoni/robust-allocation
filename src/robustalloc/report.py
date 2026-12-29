"""Write the tables (CSV and Markdown) and the figures of an experiment."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from .experiment import Experiment

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
PERCENT = {"annual_return", "volatility", "max_drawdown", "average_largest_weight"}

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "svg.hashsalt": "robustalloc",
    }
)


def markdown(table: pd.DataFrame) -> str:
    """Markdown table: shares as percentages, the rest with two decimals."""
    flat = table.reset_index()
    flat = flat.rename(columns={"index": ""})

    def cell(name: str, value: object) -> str:
        if not isinstance(value, (float, np.floating)):
            return str(value)
        if np.isnan(value):
            return ""
        text = f"{value:.1%}" if name in PERCENT else f"{value:.2f}"
        return "0.00" if text == "-0.00" else text

    head = [str(c).replace("_", " ") for c in flat.columns]
    lines = ["| " + " | ".join(head) + " |", "|" + ":--|" + "--:|" * (len(head) - 1)]
    for row in flat.itertuples(index=False):
        cells = [cell(n, v) for n, v in zip(flat.columns, row, strict=True)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _spread(values: list[float], gap: float) -> list[float]:
    """Move label positions apart so that they do not overlap."""
    order = np.argsort(values)
    out = np.array(values, dtype=float)
    for low, high in zip(order[:-1], order[1:], strict=True):
        out[high] = max(out[high], out[low] + gap)
    return (out - (out - values).mean()).tolist()


def plot_growth(experiment: Experiment, path: Path) -> None:
    config = experiment.config
    names = [config.benchmark, *config.primary]
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(9, 6.2), sharex=True, height_ratios=[2.4, 1], layout="constrained"
    )
    ends = []
    for name, color in zip(names, [MUTED, *COLORS], strict=False):
        wealth = 10_000 * (1 + experiment.results[name].net).cumprod()
        ends.append(np.log(wealth.iloc[-1]))
        top.plot(wealth, color=color, lw=1.3)
        bottom.plot(100 * (wealth / wealth.cummax().clip(lower=10_000) - 1), color=color, lw=0.9)
    low, high = np.log(top.get_ylim())
    last = experiment.results[names[0]].net.index[-1]
    for name, color, end, y in zip(
        names, [MUTED, *COLORS], ends, _spread(ends, 0.055 * (high - low)), strict=False
    ):
        spot = {"xycoords": "data", "textcoords": "offset points", "va": "center"}
        top.annotate("●", (last, np.exp(y)), (6, 0), color=color, **spot)
        top.annotate(f"{name}  ${np.exp(end):,.0f}", (last, np.exp(y)), (20, 0), **spot)
    top.set_yscale("log")
    top.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    top.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    top.set_title("Growth of $10,000, after costs (log scale)")
    bottom.set_title("Loss from the previous peak, %")
    for axis in (top, bottom):
        axis.grid(axis="y", color=GRID, lw=0.7)
        axis.set_axisbelow(True)
        axis.margins(x=0)
    figure.savefig(path)
    plt.close(figure)


def plot_attribution(experiment: Experiment, path: Path) -> None:
    worlds = experiment.attribution["loss"].unstack("world")
    order = experiment.attribution.loc["normal returns"].index[::-1]
    worlds = worlds.loc[order]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, layout="constrained")
    for axis, world in zip(axes, ["normal returns", "resampled history"], strict=True):
        bars = axis.barh(worlds.index, worlds[world], color=COLORS[0], height=0.62)
        axis.bar_label(bars, fmt="%.2f", padding=3, color=INK)
        axis.set_title(world.capitalize())
        axis.set_xticks([])
        axis.spines[["bottom", "left"]].set_visible(False)
        axis.tick_params(length=0)
        axis.margins(x=0.15)
    axes[0].tick_params(axis="y", labelcolor=INK)
    figure.supxlabel("Utility lost to estimation error, % per year", color=MUTED, fontsize=10)
    figure.savefig(path)
    plt.close(figure)


def plot_sensitivity(experiment: Experiment, path: Path) -> None:
    config = experiment.config
    table = experiment.sensitivity.iloc[::-1]
    names = [config.benchmark, *config.primary]
    figure, axis = plt.subplots(figsize=(9, 0.32 * len(table) + 1.3), layout="constrained")
    rows = np.arange(len(table))
    axis.hlines(rows, table.min(axis=1), table.max(axis=1), color=GRID, lw=2, zorder=1)
    markers = ["D", "o", "s", "^", "v", "P"]
    for name, color, marker in zip(names, [MUTED, *COLORS], markers, strict=False):
        axis.scatter(
            table[name],
            rows,
            color=color,
            marker=marker,
            s=48,
            label=name,
            edgecolor="white",
            linewidth=1,
            zorder=2,
        )
    axis.set_yticks(rows, table.index)
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.set_xlabel("Net Sharpe ratio")
    axis.spines["left"].set_visible(False)
    figure.legend(loc="outside upper left", ncols=len(names), frameon=False)
    figure.savefig(path)
    plt.close(figure)


def write_report(experiment: Experiment, folder: str | Path) -> Path:
    """Save everything in ``folder`` and return the path of the Markdown summary."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sections = {
        "performance": "Performance after costs",
        "tests": "Tests against the benchmark",
        "subperiods": "Sub-periods",
        "sensitivity": "Net Sharpe ratio, one change at a time",
        "attribution": "Utility lost to estimation error, % per year",
    }
    first = experiment.results[experiment.config.benchmark].net.index
    text = [
        f"# Results: {experiment.config.name}",
        f"Out of sample from {first[0]:%d %B %Y} to {first[-1]:%d %B %Y}. "
        f"Benchmark: {experiment.config.benchmark}. "
        f"Trials counted in the deflated Sharpe ratio: {experiment.tests.attrs['n_trials']}.",
    ]
    for name, title in sections.items():
        table = getattr(experiment, name)
        if table.empty:
            continue
        table.to_csv(folder / f"{name}.csv", float_format="%.6f")
        text += [f"## {title}", markdown(table)]
    for name, result in experiment.results.items():
        slug = name.lower().replace("/", "_over_").replace(" ", "_")
        result.weights.to_csv(folder / f"weights_{slug}.csv", float_format="%.4f")
    plot_growth(experiment, folder / "growth.png")
    plot_attribution(experiment, folder / "attribution.png")
    plot_sensitivity(experiment, folder / "sensitivity.png")
    summary = folder / "README.md"
    summary.write_text("\n\n".join(text) + "\n", encoding="utf-8")
    return summary
