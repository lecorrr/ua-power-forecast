"""Shared test helpers: fixture files, a fixed clock and a recording stand-in for sleep."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ua_power_forecast.caps import load_caps
from ua_power_forecast.contracts import KYIV, PRICE_COLUMNS, WEATHER_COLUMNS
from ua_power_forecast.dataset import build_dataset

FIXTURES = Path(__file__).parent / "fixtures"
FIXED_NOW = datetime(2026, 3, 30, 9, 0, tzinfo=UTC)


def fixture_bytes(relative: str) -> bytes:
    return (FIXTURES / relative).read_bytes()


class SleepLog:
    """Stands in for time.sleep and remembers the waits."""

    def __init__(self) -> None:
        self.waits: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


def _kyiv_hours(first: date, last: date) -> pd.DatetimeIndex:
    start = pd.Timestamp(first).tz_localize(KYIV)
    end = pd.Timestamp(last + timedelta(days=1)).tz_localize(KYIV)
    return pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")


def _weather(hours: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    hour = np.asarray(hours.tz_convert(KYIV).hour)
    daylight = np.clip(np.sin((hour - 5) / 15 * np.pi), 0, None)
    variables = {
        "temperature_2m": (5 + 8 * np.sin((hour - 9) / 24 * 2 * np.pi), 1.0),
        "cloud_cover": (rng.uniform(0, 100, len(hours)), 10.0),
        "shortwave_radiation": (700 * daylight, 40.0),
        "wind_speed_100m": (rng.gamma(3, 2.5, len(hours)), 1.0),
    }
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "location": "kyiv",
                    "time_utc": hours,
                    "variable": variable,
                    "kind": kind,
                    "value": (truth + rng.normal(0, error * lead, len(hours))).round(1),
                }
            )
            for variable, (truth, error) in variables.items()
            for kind, lead in (("actual", 0), ("forecast_d1", 1), ("forecast_d2", 2))
        ],
        ignore_index=True,
    )


def synthetic_tables(
    first: date, last: date, seed: int = 0, weather_through: date | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Made-up processed tables shaped like the real ones: prices of Ukraine and a neighbour,
    weather and euro rates for the Kyiv days first to last. With `weather_through`, the weather
    goes on to that day, as forecasts do for days whose prices are not known yet."""
    hours = _kyiv_hours(first, last)
    local = hours.tz_convert(KYIV)
    rng = np.random.default_rng(seed)
    daily = 1500 * np.sin((np.asarray(local.hour) - 6) / 24 * 2 * np.pi)
    weekend = 300 * (np.asarray(local.day_of_week) >= 5)
    price = (4000 + daily + weekend + rng.normal(0, 150, len(hours))).round(2)
    ukraine = pd.DataFrame(
        {
            "zone": "UA_IPS",
            "hour_utc": hours,
            "price": price,
            "currency": "UAH",
            "points": 1,
            "expected_points": 1,
        }
    )
    # Related to the Ukrainian price but not a copy of it, as a neighbour market is.
    hungary_price = (price / 45 + rng.normal(0, 8, len(hours))).round(2)
    hungary = ukraine.assign(zone="HU", price=hungary_price, currency="EUR")
    weather = _weather(hours, rng)
    if weather_through is not None and weather_through > last:
        later = _kyiv_hours(last + timedelta(days=1), weather_through)
        weather = pd.concat([weather, _weather(later, np.random.default_rng(seed + 1))])
    days = pd.date_range(first - timedelta(days=3), last, freq="D").date
    rates = pd.DataFrame({"date": days, "eur_uah": np.linspace(45.0, 46.0, len(days))})
    prices = pd.concat([ukraine, hungary], ignore_index=True)[list(PRICE_COLUMNS)]
    return prices, weather[list(WEATHER_COLUMNS)].reset_index(drop=True), rates


def synthetic_hourly(first: date, last: date, seed: int = 0) -> pd.DataFrame:
    """An hourly table for the Kyiv days first to last, built by build_dataset from the made-up
    tables of `synthetic_tables`."""
    return build_dataset(*synthetic_tables(first, last, seed), load_caps())


def with_cap_hits(
    dataset: pd.DataFrame, evening: float = 0.85, elsewhere: float = 0.03, seed: int = 1
) -> pd.DataFrame:
    """A copy of a synthetic table where prices stay below the maximum cap except in hours that
    clear at it, as Ukrainian evening peaks do: weekday evenings (18:00 to 21:59 Kyiv, Monday to
    Friday) with chance `evening`, every other hour with chance `elsewhere`. Hours without a
    price stay without one."""
    rng = np.random.default_rng(seed)
    cap = dataset["cap_max_uah"].to_numpy()
    weekday = pd.to_datetime(dataset["local_date"]).dt.day_of_week.to_numpy() < 5
    weekday_evening = dataset["local_hour"].between(18, 21).to_numpy() & weekday
    hit = rng.random(len(dataset)) < np.where(weekday_evening, evening, elsewhere)
    known = dataset["price_uah"].to_numpy()
    price = np.where(hit, cap, np.minimum(known, cap - 100))
    price = np.where(np.isnan(known), np.nan, price)
    return dataset.assign(price=price, price_uah=price)


PUBLISHED_FOR_ITS_OWN_DAY = ("price", "price_uah", "price_eur", "eur_uah", "price_eur_hu")


def poisoned_after_close(dataset: pd.DataFrame, day: date) -> pd.DataFrame:
    """A copy of `dataset` where every value that became public after the auction for `day`
    closed is nonsense. The rules are written out here independently of cutoff.py."""
    close = pd.Timestamp(datetime.combine(day - timedelta(days=1), time(12), tzinfo=KYIV))
    poisoned = dataset.copy()
    own_day_or_later = poisoned["local_date"] >= day
    for column in PUBLISHED_FOR_ITS_OWN_DAY:
        poisoned.loc[own_day_or_later, column] = 1e9
    poisoned.loc[own_day_or_later, "currency"] = "XXX"
    recent = poisoned["hour_utc"] > close - pd.Timedelta(days=7)
    for column in [name for name in poisoned.columns if name.endswith("__actual")]:
        poisoned.loc[recent, column] = 1e9
    for lead in (1, 2):
        made = poisoned["hour_utc"] - pd.Timedelta(days=lead)
        out_after_close = made + pd.Timedelta(hours=6) > close
        for column in [name for name in poisoned.columns if name.endswith(f"__forecast_d{lead}")]:
            poisoned.loc[out_after_close, column] = 1e9
    return poisoned
