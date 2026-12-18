"""Naive forecasts: the prices of an earlier day, clock hour by clock hour. Every model has to
beat them.

`naive` is the benchmark of the electricity price forecasting literature (Lago, Marcjasz,
De Schutter and Weron, 2021): a week earlier for Mondays, Saturdays and Sundays, the day before
otherwise. `naive_d1` always uses the day before, `naive_d7` the same weekday a week earlier.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ua_power_forecast.cutoff import Information

MONDAY, SATURDAY, SUNDAY = 0, 5, 6


def clock_hour_prices(history: pd.DataFrame, day: date) -> pd.Series:
    """The UAH price of each clock hour 0-23 of an earlier day.

    The autumn clock change repeats 03:00 and the two prices are averaged; the spring change
    skips it and it takes the mean of its neighbours. A day missing from the history gives
    empty values, and so does an hour whose price is missing.
    """
    rows = history.loc[history["local_date"] == day]
    prices = rows.groupby("local_hour")["price_uah"].mean().reindex(range(24))
    if rows.empty:
        return prices
    for hour in sorted(set(range(24)) - set(rows["local_hour"])):
        prices[hour] = (prices.get(hour - 1, np.nan) + prices.get(hour + 1, np.nan)) / 2
    return prices


@dataclass(frozen=True)
class Naive:
    """Repeats a week earlier on the given weekdays (Monday is 0) and the day before otherwise."""

    name: str
    weekly_on: frozenset[int]

    def source_day(self, day: date) -> date:
        return day - timedelta(days=7 if day.weekday() in self.weekly_on else 1)

    def forecast(self, information: Information) -> np.ndarray:
        prices = clock_hour_prices(information.history, self.source_day(information.day))
        return information.target["local_hour"].map(prices).to_numpy(dtype=float)


BASELINES: dict[str, Naive] = {
    "naive": Naive("naive", frozenset({MONDAY, SATURDAY, SUNDAY})),
    "naive_d1": Naive("naive_d1", frozenset()),
    "naive_d7": Naive("naive_d7", frozenset(range(7))),
}
