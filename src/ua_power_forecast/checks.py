"""Data checks: what is missing, duplicated, out of range or inconsistent, as readable findings.

Errors mean a table cannot be trusted (duplicates, impossible values, files that no longer match
the manifest). Warnings describe the data honestly (gaps, incomplete hours, currency changes) so
the notebooks and models can deal with them on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from ua_power_forecast.store import DataStore

# Physically possible values for the weather variables in the units requested.
WEATHER_LIMITS: dict[str, tuple[float, float]] = {
    "temperature_2m": (-50.0, 55.0),
    "cloud_cover": (0.0, 100.0),
    "shortwave_radiation": (0.0, 1500.0),
    "wind_speed_100m": (0.0, 75.0),
}
MAX_RATE_GAP_DAYS = 5
MAX_RATE_DAILY_CHANGE = 0.10
MAX_MISSING_SHARE = 0.01
SHOWN = 3


@dataclass(frozen=True)
class Finding:
    level: Literal["error", "warning"]
    area: str
    message: str

    def __str__(self) -> str:
        return f"{self.level.upper():7} {self.area}: {self.message}"


def _examples(values: pd.Index | pd.Series) -> str:
    shown = ", ".join(str(value) for value in list(values)[:SHOWN])
    return shown + (f" and {len(values) - SHOWN} more" if len(values) > SHOWN else "")


def _missing_hours(times: pd.Series) -> pd.DatetimeIndex:
    present = pd.DatetimeIndex(times.drop_duplicates())
    expected = pd.date_range(present.min(), present.max(), freq="h")
    return expected.difference(present)


def check_store(store: DataStore) -> list[Finding]:
    return [Finding("error", "files", problem) for problem in store.verify()]


def check_prices(prices: pd.DataFrame) -> list[Finding]:
    findings: list[Finding] = []
    if prices.empty:
        return [Finding("warning", "prices", "no prices have been built yet")]
    for zone, frame in prices.groupby("zone"):
        area = f"prices {zone}"
        duplicated = frame["hour_utc"].duplicated()
        if duplicated.any():
            findings.append(
                Finding(
                    "error",
                    area,
                    f"duplicate hours: {_examples(frame.loc[duplicated, 'hour_utc'])}",
                )
            )
        not_finite = ~np.isfinite(frame["price"].to_numpy(dtype="float64"))
        if not_finite.any():
            findings.append(
                Finding("error", area, f"{int(not_finite.sum())} prices are not numbers")
            )
        missing = _missing_hours(frame["hour_utc"])
        if len(missing):
            findings.append(
                Finding(
                    "warning",
                    area,
                    f"{len(missing)} hours missing between "
                    f"{frame['hour_utc'].min():%Y-%m-%d} and {frame['hour_utc'].max():%Y-%m-%d}: "
                    f"{_examples(missing)}",
                )
            )
        incomplete = frame["points"] < frame["expected_points"]
        if incomplete.any():
            findings.append(
                Finding(
                    "warning",
                    area,
                    f"{int(incomplete.sum())} hours average fewer points than "
                    f"their resolution has: {_examples(frame.loc[incomplete, 'hour_utc'])}",
                )
            )
        currencies = frame["currency"].unique()
        if len(currencies) > 1:
            findings.append(
                Finding(
                    "warning", area, f"published in more than one currency: {sorted(currencies)}"
                )
            )
    return findings


def check_weather(weather: pd.DataFrame) -> list[Finding]:
    findings: list[Finding] = []
    if weather.empty:
        return [Finding("warning", "weather", "no weather has been built yet")]
    for (location, kind, variable), frame in weather.groupby(["location", "kind", "variable"]):
        area = f"weather {location} {kind} {variable}"
        missing = _missing_hours(frame["time_utc"])
        if len(missing):
            findings.append(
                Finding("warning", area, f"{len(missing)} hours missing: {_examples(missing)}")
            )
        values = frame["value"]
        share = float(values.isna().mean())
        if share > MAX_MISSING_SHARE:
            findings.append(Finding("warning", area, f"{share:.1%} of values are empty"))
        low, high = WEATHER_LIMITS.get(str(variable), (-np.inf, np.inf))
        outside = values[(values < low) | (values > high)]
        if len(outside):
            findings.append(
                Finding(
                    "error",
                    area,
                    f"{len(outside)} values outside {low:g}..{high:g}: {_examples(outside)}",
                )
            )
    return findings


def check_rates(rates: pd.DataFrame) -> list[Finding]:
    if rates.empty:
        return [Finding("warning", "rates", "no euro rates have been built yet")]
    findings: list[Finding] = []
    days = pd.to_datetime(rates["date"])
    gaps = days.diff().dt.days
    long_gaps = rates.loc[gaps > MAX_RATE_GAP_DAYS, "date"]
    if len(long_gaps):
        findings.append(
            Finding(
                "warning",
                "rates",
                f"gaps over {MAX_RATE_GAP_DAYS} days before {_examples(long_gaps)}",
            )
        )
    jumps = rates["eur_uah"].pct_change().abs()
    big = rates.loc[jumps > MAX_RATE_DAILY_CHANGE, "date"]
    if len(big):
        findings.append(
            Finding(
                "warning",
                "rates",
                f"changes over {MAX_RATE_DAILY_CHANGE:.0%} in a day on {_examples(big)}",
            )
        )
    return findings


def check_dataset(dataset: pd.DataFrame) -> list[Finding]:
    """The joined hourly table: target prices outside known caps, hours without a target."""
    if dataset.empty:
        return [Finding("warning", "dataset", "the hourly dataset has not been built yet")]
    findings: list[Finding] = []
    price = dataset["price_uah"]
    above = dataset["cap_max_uah"].notna() & (price > dataset["cap_max_uah"] + 0.01)
    below = dataset["cap_min_uah"].notna() & (price < dataset["cap_min_uah"] - 0.01)
    for mask, side in ((above, "above the maximum"), (below, "below the minimum")):
        if mask.any():
            findings.append(
                Finding(
                    "error",
                    "dataset",
                    f"{int(mask.sum())} prices {side} cap: "
                    f"{_examples(dataset.loc[mask, 'hour_utc'])}",
                )
            )
    no_target = int(price.isna().sum())
    if no_target:
        findings.append(
            Finding("warning", "dataset", f"{no_target} hours have no Ukrainian price in hryvnias")
        )
    return findings
