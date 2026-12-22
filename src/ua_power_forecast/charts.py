"""The client report's charts: PNGs on a white page, styled like the notebooks'.

The forecast is blue, the benchmark it is compared with gray and the price in ink; ranges are
tints of the forecast's blue. Figures are drawn through matplotlib's object interface, with no
global state, and saved without a version stamp, so a chart changes only when its data does.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import pandas as pd
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
from matplotlib.typing import RcKeyType

from ua_power_forecast.contracts import KYIV

INK, INK_2, GRID, BASE, REST = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
BLUE, ORANGE = "#257de0", "#f47230"  # the first two categorical slots
RAMP = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DPI = 150
STYLE: dict[RcKeyType, Any] = {
    "font.size": 10,
    "axes.edgecolor": BASE,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": BASE,
    "ytick.color": BASE,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "lines.linewidth": 2,
    "legend.frameon": False,
    "legend.labelcolor": INK_2,
}


def _figure(width: float = 8.0, height: float = 3.4) -> tuple[Figure, Axes]:
    figure = Figure(figsize=(width, height))
    return figure, figure.subplots()


def _save(figure: Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=DPI, metadata={"Software": None})


def _months(axes: Axes, months: pd.PeriodIndex) -> pd.DatetimeIndex:
    """Month starts for the x axis, labelled every other month."""
    # matplotlib.dates ships without type information.
    every_other = mdates.MonthLocator(bymonth=[12, 2, 4, 6, 8, 10])  # type: ignore[no-untyped-call]
    axes.xaxis.set_major_locator(every_other)
    axes.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))  # type: ignore[no-untyped-call]
    return months.to_timestamp()


def monthly_misses(months: pd.DataFrame, path: Path) -> None:
    """The mean miss of the forecast and of the benchmark, month by month."""
    with rc_context(STYLE):
        figure, axes = _figure()
        x = _months(axes, pd.PeriodIndex(months.index))
        axes.plot(x, months["benchmark_mae"], color=REST, marker="o", markersize=4,
                  label="benchmark")  # fmt: skip
        axes.plot(x, months["forecast_mae"], color=BLUE, marker="o", markersize=4,
                  label="forecast")  # fmt: skip
        axes.set_ylim(0, max(months["benchmark_mae"].max(), months["forecast_mae"].max()) * 1.15)
        axes.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axes.legend(loc="lower right", ncols=2)
        axes.set_title("Mean miss by month, UAH/MWh")
        _save(figure, path)


def monthly_held(months: pd.DataFrame, path: Path) -> None:
    """The share of hours inside the 90% and the 50% range, month by month, against the share
    each range claims."""
    with rc_context(STYLE):
        figure, axes = _figure()
        x = _months(axes, pd.PeriodIndex(months.index))
        for claim in (0.9, 0.5):
            axes.axhline(claim, color=BASE, linewidth=1)
        axes.plot(x, months["held_90"], color=BLUE, marker="o", markersize=4, label="90% range")
        axes.plot(x, months["held_50"], color=ORANGE, marker="o", markersize=4, label="50% range")
        axes.set_ylim(0, 1)
        axes.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axes.legend(loc="lower right", ncols=2)
        axes.set_title("Share of hours inside each range, by month (the lines are 90% and 50%)")
        _save(figure, path)


def sample_week(week: pd.DataFrame, title: str, path: Path) -> None:
    """A week of forecasts, with both ranges, against the price and the maximum cap."""
    local = pd.DatetimeIndex(week["hour_utc"]).tz_convert(KYIV)
    with rc_context(STYLE):
        figure, axes = _figure(9.0, 3.8)
        axes.fill_between(local, week["low_90_uah"], week["high_90_uah"], color=RAMP[1],
                          linewidth=0, step="mid", label="90% range")  # fmt: skip
        axes.fill_between(local, week["low_50_uah"], week["high_50_uah"], color=RAMP[2],
                          linewidth=0, step="mid", label="50% range")  # fmt: skip
        axes.step(local, week["forecast_uah"], where="mid", color=RAMP[5], linewidth=1.2,
                  label="forecast")  # fmt: skip
        axes.step(local, week["price_uah"], where="mid", color=INK, linewidth=1, label="price")
        axes.step(local, week["max_cap_uah"], where="mid", color=REST, linewidth=1,
                  linestyle=(0, (2, 2)), label="maximum cap")  # fmt: skip
        axes.set_ylim(0, week["max_cap_uah"].max() * 1.25)
        axes.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axes.xaxis.set_major_locator(mdates.DayLocator(tz=KYIV))  # type: ignore[no-untyped-call]
        axes.xaxis.set_major_formatter(
            mdates.DateFormatter("%a %d %b", tz=KYIV)  # type: ignore[no-untyped-call]
        )
        axes.legend(loc="upper left", ncols=5)
        axes.set_ylabel("UAH/MWh")
        axes.set_title(title)
        _save(figure, path)
