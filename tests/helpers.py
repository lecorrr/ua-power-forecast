"""Shared test helpers: fixture files, a fixed clock and a recording stand-in for sleep."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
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


def synthetic_hourly(first: date, last: date, seed: int = 0) -> pd.DataFrame:
    """An hourly table for the Kyiv days first to last, built by build_dataset from made-up
    prices, neighbour prices, weather and rates shaped like the real tables."""
    start = pd.Timestamp(first).tz_localize(KYIV)
    end = pd.Timestamp(last + timedelta(days=1)).tz_localize(KYIV)
    hours = pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")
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
    hungary = ukraine.assign(zone="HU", price=(price / 45).round(2), currency="EUR")
    temperature = 5 + 8 * np.sin((np.asarray(local.hour) - 9) / 24 * 2 * np.pi)
    weather = pd.concat(
        [
            pd.DataFrame(
                {
                    "location": "kyiv",
                    "time_utc": hours,
                    "variable": "temperature_2m",
                    "kind": kind,
                    "value": (temperature + rng.normal(0, noise, len(hours))).round(1),
                }
            )
            for kind, noise in (("actual", 0.0), ("forecast_d1", 1.0), ("forecast_d2", 2.0))
        ],
        ignore_index=True,
    )
    days = pd.date_range(first - timedelta(days=3), last, freq="D").date
    rates = pd.DataFrame({"date": days, "eur_uah": np.linspace(45.0, 46.0, len(days))})
    prices = pd.concat([ukraine, hungary], ignore_index=True)[list(PRICE_COLUMNS)]
    return build_dataset(prices, weather[list(WEATHER_COLUMNS)], rates, load_caps())
