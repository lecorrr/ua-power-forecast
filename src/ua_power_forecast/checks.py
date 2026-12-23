"""Data checks: what is missing, duplicated, out of range or inconsistent, as readable findings.

Errors mean a table cannot be trusted (duplicates, impossible values, files that no longer match
the manifest). Warnings describe the data honestly (gaps, incomplete hours, currency changes,
values the build emptied as impossible) so the notebooks and models can deal with them on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from ua_power_forecast.contracts import WEATHER_LIMITS
from ua_power_forecast.store import DataStore

MAX_RATE_GAP_DAYS = 5
MAX_RATE_DAILY_CHANGE = 0.10
MAX_MISSING_SHARE = 0.01
# At the end of the weather that the models read, one empty hour matters: those are the days
# they forecast next.
MODEL_WEATHER = "forecast_d2"
LATEST_HOURS = 48
SHOWN = 3


@dataclass(frozen=True)
class Finding:
    level: Literal["error", "warning"]
    area: str
    message: str

    def __str__(self) -> str:
        return f"{self.level.upper():7} {self.area}: {self.message}"


def _examples(values: pd.Index | pd.Series) -> str:
    """The first few values, and how many more there are."""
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
                    f"hours missing between {frame['hour_utc'].min():%Y-%m-%d} and "
                    f"{frame['hour_utc'].max():%Y-%m-%d}: {_describe_gaps(missing)}",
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


def _hour_runs(hours: pd.DatetimeIndex) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Consecutive hours as (first, last, count), longest first."""
    ordered = pd.Series(hours.sort_values())
    run_ids = (ordered.diff() != pd.Timedelta(hours=1)).cumsum()
    runs = ordered.groupby(run_ids).agg(["min", "max", "size"])
    runs = runs.sort_values("size", ascending=False, kind="stable")
    return [(first, last, int(size)) for first, last, size in runs.itertuples(index=False)]


def _run_text(first: pd.Timestamp, last: pd.Timestamp, size: int) -> str:
    if size == 1:
        return f"{first:%Y-%m-%d %H:%M}"
    end = f"{last:%H:%M}" if first.date() == last.date() else f"{last:%Y-%m-%d %H:%M}"
    return f"{first:%Y-%m-%d %H:%M} to {end} ({size} h)"


def _describe_gaps(hours: pd.DatetimeIndex) -> str:
    """How many hours are missing in how many gaps, and the longest gaps, first hour to last."""
    runs = _hour_runs(hours)
    lead = "1 gap," if len(runs) == 1 else f"{len(hours)} hours in {len(runs)} gaps, longest"
    return f"{lead} {'; '.join(_run_text(*run) for run in runs[:SHOWN])} UTC"


def _empty_values(weather: pd.DataFrame) -> list[Finding]:
    """Series with too many empty values, grouped by the hours they miss.

    A gap in the source's archive empties every location at once, so locations with exactly the
    same empty hours share one finding.
    """
    findings: list[Finding] = []
    for (kind, variable), frame in weather.groupby(["kind", "variable"]):
        groups: dict[tuple[int, tuple[pd.Timestamp, ...]], list[str]] = {}
        for location, series in frame.groupby("location"):
            empty = series["value"].isna()
            if empty.mean() > MAX_MISSING_SHARE:
                hours = tuple(series.loc[empty, "time_utc"].sort_values())
                groups.setdefault((len(series), hours), []).append(str(location))
        for (rows, hours), locations in groups.items():
            findings.append(
                Finding(
                    "warning",
                    f"weather {kind} {variable}",
                    f"{len(hours) / rows:.1%} of values are empty at {_where(locations, frame)}: "
                    f"{_describe_gaps(pd.DatetimeIndex(hours))}",
                )
            )
    return findings


def _where(locations: list[str], frame: pd.DataFrame) -> str:
    """These locations by name, or as "all N locations" when they are all of the frame's."""
    every = frame["location"].nunique()
    if every > 1 and len(locations) == every:
        return f"all {every} locations"
    return ", ".join(locations)


def _empty_latest_hours(weather: pd.DataFrame) -> list[Finding]:
    """The models' weather with empty values among its last LATEST_HOURS, however few."""
    findings: list[Finding] = []
    for variable, frame in weather.loc[weather["kind"] == MODEL_WEATHER].groupby("variable"):
        start = frame["time_utc"].max() - pd.Timedelta(hours=LATEST_HOURS)
        empty = frame.loc[(frame["time_utc"] > start) & frame["value"].isna()]
        groups: dict[tuple[pd.Timestamp, ...], list[str]] = {}
        for location, series in empty.groupby("location"):
            hours = tuple(series["time_utc"].sort_values())
            groups.setdefault(hours, []).append(str(location))
        for hours, locations in groups.items():
            findings.append(
                Finding(
                    "warning",
                    f"weather {MODEL_WEATHER} {variable}",
                    f"{len(hours)} of the last {LATEST_HOURS} hours are empty at "
                    f"{_where(locations, frame)}: {_describe_gaps(pd.DatetimeIndex(hours))}",
                )
            )
    return findings


def check_weather(weather: pd.DataFrame) -> list[Finding]:
    if weather.empty:
        return [Finding("warning", "weather", "no weather has been built yet")]
    findings: list[Finding] = []
    for (location, kind, variable), frame in weather.groupby(["location", "kind", "variable"]):
        area = f"weather {location} {kind} {variable}"
        missing = _missing_hours(frame["time_utc"])
        if len(missing):
            findings.append(Finding("warning", area, f"hours missing: {_describe_gaps(missing)}"))
        values = frame["value"]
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
    return findings + _empty_values(weather) + _empty_latest_hours(weather)


def check_weather_rejected(rejected: pd.DataFrame) -> list[Finding]:
    """Values the build emptied because no weather can have them: glitches in the source."""
    findings: list[Finding] = []
    if rejected.empty:
        return findings
    for (location, kind, variable), frame in rejected.groupby(["location", "kind", "variable"]):
        low, high = WEATHER_LIMITS[str(variable)]
        values = pd.Index(
            [
                f"{value:g} at {time:%Y-%m-%d %H:%M} UTC"
                for time, value in zip(frame["time_utc"], frame["value"], strict=True)
            ]
        )
        findings.append(
            Finding(
                "warning",
                f"weather {location} {kind} {variable}",
                f"{len(frame)} impossible values emptied (allowed {low:g}..{high:g}): "
                f"{_examples(values)}",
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
