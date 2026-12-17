"""Open-Meteo weather: actual weather (reanalysis) and archived forecasts from earlier model runs.

A price forecast made at the auction close may only use weather forecasts that existed then, not
the weather that later happened. Open-Meteo's previous-runs archive keeps, for every hour, the
forecasts made one and two days earlier (`<variable>_previous_day1`, `_previous_day2`); it starts
in January 2024. The actual weather is kept too, to measure what forecast errors cost.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import NamedTuple

import pandas as pd
import requests

from ua_power_forecast.contracts import (
    ACTUAL,
    FORECAST_LEAD_DAYS,
    WEATHER_COLUMNS,
    WEATHER_FORECAST_START,
    WEATHER_LIMITS,
    WEATHER_VARIABLES,
    Location,
    forecast_kind,
)
from ua_power_forecast.errors import SourceError
from ua_power_forecast.periods import Period, months_between, next_month
from ua_power_forecast.sources.http import FetchOptions, get_with_retry
from ua_power_forecast.store import DataStore

log = logging.getLogger(__name__)

SOURCE = "open-meteo"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
# The reanalysis reaches up to about five days ago; a week keeps clear of its edge.
ARCHIVE_DELAY_DAYS = 7
FORECAST_SUFFIX = "_previous_day"


@dataclass(frozen=True)
class Request:
    kind: str  # "actual" or "forecast"
    location: Location
    start: date
    end: date

    @property
    def key(self) -> str:
        return f"{SOURCE}/{self.kind}/{self.location.name}/{self.start:%Y-%m}.json"

    @property
    def url(self) -> str:
        return ARCHIVE_URL if self.kind == ACTUAL else PREVIOUS_RUNS_URL

    @property
    def params(self) -> dict[str, str]:
        if self.kind == ACTUAL:
            hourly = list(WEATHER_VARIABLES)
        else:
            hourly = [
                f"{v}{FORECAST_SUFFIX}{lead}"
                for v in WEATHER_VARIABLES
                for lead in FORECAST_LEAD_DAYS
            ]
        return {
            "latitude": f"{self.location.latitude:.2f}",
            "longitude": f"{self.location.longitude:.2f}",
            "start_date": self.start.isoformat(),
            "end_date": self.end.isoformat(),
            "hourly": ",".join(hourly),
            "timezone": "GMT",
            "wind_speed_unit": "ms",
        }


def plan_requests(locations: Sequence[Location], period: Period) -> list[Request]:
    """Monthly requests for actuals up to the archive's edge and for forecasts from 2024 on."""
    planned: list[Request] = []
    actual_until = min(period.until, period.today - timedelta(days=ARCHIVE_DELAY_DAYS))
    forecast_since = max(period.since, WEATHER_FORECAST_START)
    for location in locations:
        if actual_until >= period.since:
            planned += _monthly(ACTUAL, location, period.since, actual_until)
        if period.until >= forecast_since:
            planned += _monthly("forecast", location, forecast_since, period.until)
    return planned


def _monthly(kind: str, location: Location, since: date, until: date) -> list[Request]:
    chunks = []
    for month in months_between(since, until):
        start = max(month, since)
        end = min(next_month(month) - timedelta(days=1), until)
        chunks.append(Request(kind, location, start, end))
    return chunks


def is_settled(request: Request, today: date) -> bool:
    """A stored month is kept once it is complete and the source has stopped changing it."""
    month_end = next_month(request.start.replace(day=1)) - timedelta(days=1)
    margin = ARCHIVE_DELAY_DAYS + 3 if request.kind == ACTUAL else 2
    return request.end == month_end and month_end + timedelta(days=margin) <= today


def download(
    session: requests.Session, request: Request, sleep: Callable[[float], None] = time.sleep
) -> bytes:
    response = get_with_retry(session, request.url, request.params, sleep=sleep)
    reason = ""
    try:
        document = response.json()
    except ValueError:
        document = None
    if isinstance(document, dict) and document.get("error"):
        reason = str(document.get("reason", "no reason given"))
    if (
        response.status_code != 200
        or reason
        or not isinstance(document, dict)
        or "hourly" not in document
    ):
        where = f"{request.location.name} {request.start}..{request.end}"
        raise SourceError(
            f"Open-Meteo {request.kind} for {where}: "
            f"HTTP {response.status_code} {reason or 'unexpected answer'}"
        )
    return response.content


@dataclass
class FetchReport:
    downloaded: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)


def fetch_weather(
    store: DataStore,
    session: requests.Session,
    locations: Sequence[Location],
    period: Period,
    options: FetchOptions = FetchOptions(),  # noqa: B008 (a frozen value object)
) -> FetchReport:
    report = FetchReport()
    for request in plan_requests(locations, period):
        if is_settled(request, period.today) and not options.refresh and store.has_raw(request.key):
            report.kept.append(request.key)
            continue
        content = download(session, request, options.sleep)
        store.write_raw(
            request.key, content, SOURCE, {k: v for k, v in request.params.items() if k != "hourly"}
        )
        report.downloaded.append(request.key)
        log.info("%s: %s bytes", request.key, f"{len(content):,}")
        options.sleep(options.pause_s)
    return report


def split_variable(name: str) -> tuple[str, str]:
    """'cloud_cover_previous_day1' -> ('cloud_cover', 'forecast_d1'); plain names are actuals."""
    if FORECAST_SUFFIX in name:
        variable, lead = name.rsplit(FORECAST_SUFFIX, 1)
        if not lead.isdigit():
            raise SourceError(f"cannot read the forecast lead of {name!r}")
        return variable, forecast_kind(int(lead))
    return name, ACTUAL


def parse_hourly(content: bytes, location: str) -> pd.DataFrame:
    """One Open-Meteo answer as long rows: location, time_utc, variable, kind, value."""
    try:
        document = json.loads(content)
        hourly = document["hourly"]
        offset = int(document.get("utc_offset_seconds", 0))
        times = pd.to_datetime(hourly["time"], utc=True)
    except (ValueError, KeyError, TypeError) as error:
        raise SourceError(f"not a readable Open-Meteo answer for {location}: {error}") from error
    if offset != 0:
        raise SourceError(f"Open-Meteo answer for {location} is not in GMT (offset {offset} s)")
    frames = []
    for name, values in hourly.items():
        if name == "time":
            continue
        if len(values) != len(times):
            raise SourceError(
                f"{name} for {location} has {len(values)} values for {len(times)} hours"
            )
        variable, kind = split_variable(name)
        frames.append(
            pd.DataFrame(
                {
                    "location": location,
                    "time_utc": times,
                    "variable": variable,
                    "kind": kind,
                    "value": pd.to_numeric(
                        pd.Series(values, dtype="object"), errors="coerce"
                    ).astype("float64"),
                }
            )
        )
    if not frames:
        raise SourceError(f"the Open-Meteo answer for {location} holds no variables")
    return pd.concat(frames, ignore_index=True)


class WeatherTables(NamedTuple):
    """The weather table and the impossible values the build took out of it."""

    weather: pd.DataFrame
    rejected: pd.DataFrame


def remove_impossible(weather: pd.DataFrame) -> WeatherTables:
    """Empty the values no weather can have, keeping the originals aside.

    The previous-runs archive has rare glitches, such as an hourly radiation of 5,710 W/m2.
    Emptied, such a value counts as missing instead of reaching a model.
    """
    limits = pd.DataFrame.from_dict(WEATHER_LIMITS, orient="index", columns=["low", "high"])
    values = weather["value"]
    impossible = (values < weather["variable"].map(limits["low"])) | (
        values > weather["variable"].map(limits["high"])
    )
    rejected = weather.loc[impossible].reset_index(drop=True)
    return WeatherTables(weather.assign(value=values.mask(impossible)), rejected)


def drop_leading_empty(weather: pd.DataFrame) -> pd.DataFrame:
    """Start each series at its first value.

    Hours before a source's archive begins are not gaps: the forecast archive starts in mid-January
    2024 and wind at 100 m a month later. A series with no value at all is kept whole, so that
    `uapf check` reports it.
    """
    keys = ["location", "kind", "variable"]
    weather = weather.reset_index(drop=True)
    first_value = (
        weather.loc[weather["value"].notna()].groupby(keys)["time_utc"].min().rename("first_value")
    )
    starts = weather.join(first_value, on=keys)["first_value"]
    keep = starts.isna() | (weather["time_utc"] >= starts)
    return weather.loc[keep].reset_index(drop=True)


def build_weather(store: DataStore) -> WeatherTables:
    frames = []
    for key in store.raw_keys(SOURCE):
        location = key.split("/")[2]
        frames.append(parse_hourly(store.read_raw(key), location))
    if not frames:
        empty = pd.DataFrame(columns=list(WEATHER_COLUMNS))
        return WeatherTables(empty, empty.copy())
    weather = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["location", "time_utc", "variable", "kind"], keep="last"
    )
    ordered = weather.sort_values(["location", "variable", "kind", "time_utc"], ignore_index=True)
    cleaned, rejected = remove_impossible(ordered[list(WEATHER_COLUMNS)])
    return WeatherTables(drop_leading_empty(cleaned), rejected)
