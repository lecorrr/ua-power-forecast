"""What a forecast for one delivery day may know: what was published by its auction close.

The day-ahead auction for delivery day D closes at 12:00 Kyiv time on D-1. By then:

- the prices of every delivery day up to D-1 are published, in Ukraine and in the neighbouring
  markets, and so is the NBU euro rate of D-1; those of D are not;
- the calendar and the price caps of D are known in advance;
- a forecast made N days ahead for an hour was started N x 24 hours before that hour and is out
  within PUBLICATION_DELAY, so forecasts two days ahead are always in time and forecasts one
  day ahead only for the early hours of D;
- actual weather comes from an archive that lags real time by up to a week.

`information_at` hides everything else. A column without a rule here is refused, so that a new
column in the hourly table cannot reach a model before someone decides when it is published.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

import pandas as pd

from ua_power_forecast.contracts import ACTUAL_WEATHER_DELAY_DAYS, AUCTION_CLOSE_HOUR_KYIV, KYIV
from ua_power_forecast.dataset import CALENDAR_COLUMNS
from ua_power_forecast.errors import DatasetError

# A model run is out a few hours after it starts; Open-Meteo's global models start every
# 6 hours. Six hours is a conservative bound.
PUBLICATION_DELAY = pd.Timedelta(hours=6)
ACTUAL_WEATHER_DELAY = pd.Timedelta(days=ACTUAL_WEATHER_DELAY_DAYS)

TIME_COLUMNS = ("hour_utc", "local_time", "local_date", "local_hour", "hour_index")
CAP_COLUMNS = ("cap_max_uah", "cap_min_uah")
# Set by the auction or the NBU for their own day: known for earlier days only.
PRICE_COLUMNS = ("price", "currency", "price_uah", "price_eur", "eur_uah")
NEIGHBOUR_PREFIX = "price_eur_"
ACTUAL_SUFFIX = "__actual"
FORECAST = re.compile(r"[a-z0-9_]+__forecast_d(?P<lead>[1-9])")


@dataclass(frozen=True)
class Information:
    """What is known about delivery day `day` when its auction closes."""

    day: date
    close: pd.Timestamp  # UTC
    history: pd.DataFrame  # every hour before `day`; values published after the close are empty
    target: pd.DataFrame  # the hours of `day`, with only the columns that can be known for them


def auction_close(day: date) -> pd.Timestamp:
    """When the auction for delivery day `day` closes, in UTC."""
    local = datetime.combine(day - timedelta(days=1), time(AUCTION_CLOSE_HOUR_KYIV), tzinfo=KYIV)
    return pd.Timestamp(local).tz_convert("UTC")


def open_day(now: datetime) -> date | None:
    """The delivery day that can be forecast at `now`: tomorrow in Kyiv, until its auction closes.

    From then to midnight there is none. The day after tomorrow is next, but the weather forecasts
    it needs, made two days ahead, are not complete before tomorrow.
    """
    tomorrow = now.astimezone(KYIV).date() + timedelta(days=1)
    return tomorrow if now < auction_close(tomorrow) else None


def known_at_close(
    column: str, hours: pd.Series, close: pd.Timestamp, *, before_day: bool
) -> bool | pd.Series[bool]:
    """Whether the values of `column` at `hours` were published by `close`.

    `before_day` says whether the hours belong to delivery days before the one being forecast.
    """
    if column in TIME_COLUMNS or column in CALENDAR_COLUMNS or column in CAP_COLUMNS:
        return True
    if column in PRICE_COLUMNS or column.startswith(NEIGHBOUR_PREFIX):
        return before_day
    if column.endswith(ACTUAL_SUFFIX):
        return hours <= close - ACTUAL_WEATHER_DELAY
    match = FORECAST.fullmatch(column)
    if match:
        made = hours - pd.Timedelta(days=int(match["lead"]))
        return made + PUBLICATION_DELAY <= close
    raise DatasetError(f"no rule says when column {column!r} is published; add one in cutoff.py")


def _kept(values: pd.Series, known: bool | pd.Series[bool]) -> pd.Series:
    """`values` with the ones not yet published emptied."""
    if known is True:
        return values
    mask = known if isinstance(known, pd.Series) else pd.Series(known, index=values.index)
    return values.where(mask)


def information_at(dataset: pd.DataFrame, day: date) -> Information:
    """The hourly table as it could be seen when the auction for `day` closed."""
    close = auction_close(day)
    past = dataset.loc[dataset["local_date"] < day]
    hours = dataset.loc[dataset["local_date"] == day]
    if hours.empty:
        raise DatasetError(f"the hourly table has no hours on {day}")
    history: dict[str, pd.Series] = {}
    target: dict[str, pd.Series] = {}
    for column in dataset.columns:
        known = known_at_close(column, past["hour_utc"], close, before_day=True)
        history[column] = _kept(past[column], known)
        known = known_at_close(column, hours["hour_utc"], close, before_day=False)
        never = known is False or (not isinstance(known, bool) and not known.any())
        if not never:  # a column that cannot be known for any hour of the day is left out
            target[column] = _kept(hours[column], known)
    return Information(
        day=day,
        close=close,
        history=pd.DataFrame(history, index=past.index),
        target=pd.DataFrame(target, index=hours.index),
    )
