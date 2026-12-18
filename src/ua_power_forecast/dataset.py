"""The hourly table every notebook and model starts from, one row per delivery hour.

It holds the data as it was eventually observed: actual weather next to the forecasts, and
neighbour prices of the same hour. What a forecast may use at the auction close is decided by
`cutoff.information_at`, not here; that is why both actuals and forecasts are kept.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta

import pandas as pd

from ua_power_forecast.caps import CapRule, caps_for
from ua_power_forecast.contracts import KYIV, NEIGHBOUR_ZONES, TARGET_ZONE
from ua_power_forecast.days import build_calendar
from ua_power_forecast.errors import SourceError

CALENDAR_COLUMNS = (
    "weekday",
    "is_weekend",
    "holiday",
    "is_holiday",
    "martial_law",
    "is_day_off",
    "hours_in_day",
)


def _hour_frame(target: pd.DataFrame, through: date | None = None) -> pd.DataFrame:
    """Every hour from the first target price to the last, or to the end of the Kyiv day
    `through` when that is later, so gaps and days still to be forecast become visible rows."""
    last = target["hour_utc"].max()
    if through is not None:
        next_midnight = pd.Timestamp(through + timedelta(days=1)).tz_localize(KYIV)
        last = max(last, next_midnight.tz_convert("UTC") - pd.Timedelta(hours=1))
    first = target["hour_utc"].min()
    hours = pd.date_range(first, last, freq="h").as_unit(pd.Timestamp(first).unit)
    frame = pd.DataFrame({"hour_utc": hours})
    local = frame["hour_utc"].dt.tz_convert(KYIV)
    frame["local_time"] = local
    frame["local_date"] = local.dt.date
    frame["local_hour"] = local.dt.hour
    # Position within the Kyiv day; tells apart the two 03:00 hours on the autumn clock change.
    frame["hour_index"] = frame.groupby("local_date").cumcount()
    return frame


def _with_rates(frame: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    if rates.empty:
        return frame.assign(eur_uah=float("nan"))
    by_day = (
        frame[["local_date"]]
        .drop_duplicates()
        .assign(day=lambda f: pd.to_datetime(f["local_date"]))
    )
    table = rates.assign(day=pd.to_datetime(rates["date"]))[["day", "eur_uah"]].sort_values("day")
    by_day = pd.merge_asof(by_day.sort_values("day"), table, on="day", direction="backward")
    return frame.merge(by_day[["local_date", "eur_uah"]], on="local_date", how="left")


def _target_prices(frame: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    frame = frame.merge(target[["hour_utc", "price", "currency"]], on="hour_utc", how="left")
    is_uah = frame["currency"] == "UAH"
    is_eur = frame["currency"] == "EUR"
    frame["price_uah"] = (
        frame["price"].where(is_uah, frame["price"] * frame["eur_uah"]).where(is_uah | is_eur)
    )
    frame["price_eur"] = (
        frame["price"].where(is_eur, frame["price"] / frame["eur_uah"]).where(is_uah | is_eur)
    )
    return frame


def _neighbour_prices(
    frame: pd.DataFrame, prices: pd.DataFrame, zones: Sequence[str]
) -> pd.DataFrame:
    for zone in zones:
        rows = prices[prices["zone"] == zone]
        if rows["currency"].ne("EUR").any():
            raise SourceError(
                f"{zone} prices are expected in EUR, found {sorted(rows['currency'].unique())}"
            )
        column = f"price_eur_{zone.lower()}"
        frame = frame.merge(
            rows[["hour_utc", "price"]].rename(columns={"price": column}), on="hour_utc", how="left"
        )
    return frame


def _weather_columns(frame: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """National means over the weather points, one column per variable and kind."""
    if weather.empty:
        return frame
    means = weather.groupby(["time_utc", "variable", "kind"])["value"].mean().reset_index()
    means["column"] = means["variable"] + "__" + means["kind"]
    wide = means.pivot(index="time_utc", columns="column", values="value").reset_index()
    wide.columns.name = None
    return frame.merge(wide.rename(columns={"time_utc": "hour_utc"}), on="hour_utc", how="left")


def build_dataset(
    prices: pd.DataFrame,
    weather: pd.DataFrame,
    rates: pd.DataFrame,
    caps: list[CapRule],
    through: date | None = None,
) -> pd.DataFrame:
    """The hourly table for the target zone, with neighbours, weather, rates, calendar and caps.
    With `through`, it runs to the end of that day even where no price is known yet, which is
    what a forecast for a coming day needs."""
    target = prices[prices["zone"] == TARGET_ZONE]
    if target.empty:
        return pd.DataFrame()
    frame = _with_rates(_hour_frame(target, through), rates)
    frame = _target_prices(frame, target)
    present = set(prices["zone"])
    frame = _neighbour_prices(frame, prices, [zone for zone in NEIGHBOUR_ZONES if zone in present])
    frame = _weather_columns(frame, weather)
    calendar = build_calendar(min(frame["local_date"]), max(frame["local_date"]))
    frame = frame.merge(
        calendar.rename(columns={"date": "local_date"}), on="local_date", how="left"
    )
    frame = pd.concat([frame, caps_for(caps, frame["local_date"], frame["local_hour"])], axis=1)
    return frame.sort_values("hour_utc", ignore_index=True)
