from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
import requests
import responses
from helpers import SleepLog, fixture_bytes

from ua_power_forecast.contracts import LOCATIONS, WEATHER_LIMITS, WEATHER_VARIABLES, Location
from ua_power_forecast.errors import SourceError
from ua_power_forecast.periods import Period
from ua_power_forecast.sources import open_meteo
from ua_power_forecast.sources.http import FetchOptions
from ua_power_forecast.store import DataStore

KYIV_POINT = Location("kyiv", 50.45, 30.52)
ACTUAL = fixture_bytes("open_meteo/actual.json")
FORECAST = fixture_bytes("open_meteo/forecast.json")


def test_actual_and_forecast_requests_ask_for_the_right_variables() -> None:
    actual = open_meteo.Request("actual", KYIV_POINT, date(2026, 1, 1), date(2026, 1, 31))
    forecast = open_meteo.Request("forecast", KYIV_POINT, date(2026, 1, 1), date(2026, 1, 31))

    assert actual.url == open_meteo.ARCHIVE_URL
    assert (
        actual.params["hourly"] == "temperature_2m,cloud_cover,shortwave_radiation,wind_speed_100m"
    )
    assert forecast.url == open_meteo.PREVIOUS_RUNS_URL
    assert forecast.params["hourly"].split(",")[:2] == [
        "temperature_2m_previous_day1",
        "temperature_2m_previous_day2",
    ]
    assert forecast.params | {"hourly": ""} == {
        "latitude": "50.45",
        "longitude": "30.52",
        "start_date": "2026-01-01",
        "end_date": "2026-01-31",
        "hourly": "",
        "timezone": "GMT",
        "wind_speed_unit": "ms",
    }
    assert forecast.key == "open-meteo/forecast/kyiv/2026-01.json"


def test_plan_stops_actuals_a_week_back_and_starts_forecasts_in_2024() -> None:
    period = Period(date(2023, 12, 20), date(2024, 1, 10), today=date(2024, 1, 10))
    plan = open_meteo.plan_requests([KYIV_POINT], period)

    assert [(r.kind, r.start, r.end) for r in plan] == [
        ("actual", date(2023, 12, 20), date(2023, 12, 31)),
        ("actual", date(2024, 1, 1), date(2024, 1, 3)),
        ("forecast", date(2024, 1, 1), date(2024, 1, 10)),
    ]


def test_plan_skips_actuals_when_the_period_is_too_recent() -> None:
    period = Period(date(2026, 3, 28), date(2026, 3, 29), today=date(2026, 3, 30))
    plan = open_meteo.plan_requests([KYIV_POINT], period)

    assert [r.kind for r in plan] == ["forecast"]


@pytest.mark.parametrize(
    ("kind", "end", "today", "settled"),
    [
        ("forecast", date(2026, 2, 28), date(2026, 3, 2), True),
        ("forecast", date(2026, 2, 28), date(2026, 3, 1), False),
        ("forecast", date(2026, 2, 20), date(2026, 6, 1), False),  # a month that was cut short
        ("actual", date(2026, 2, 28), date(2026, 3, 9), False),
        ("actual", date(2026, 2, 28), date(2026, 3, 10), True),
    ],
)
def test_months_settle_after_their_margin(kind: str, end: date, today: date, settled: bool) -> None:
    request = open_meteo.Request(kind, KYIV_POINT, date(2026, 2, 1), end)

    assert open_meteo.is_settled(request, today) is settled


@responses.activate
def test_download_returns_the_answer_and_reports_open_meteo_errors() -> None:
    request = open_meteo.Request("forecast", KYIV_POINT, date(2026, 3, 28), date(2026, 3, 29))
    responses.get(open_meteo.PREVIOUS_RUNS_URL, body=FORECAST)
    responses.get(
        open_meteo.PREVIOUS_RUNS_URL, status=400, body=fixture_bytes("open_meteo/error.json")
    )
    responses.get(open_meteo.PREVIOUS_RUNS_URL, body=b"<html>down</html>")
    responses.get(open_meteo.PREVIOUS_RUNS_URL, body=b'{"latitude": 50}')
    session = requests.Session()

    assert open_meteo.download(session, request) == FORECAST
    with pytest.raises(SourceError, match="HTTP 400 Cannot initialize WeatherVariable"):
        open_meteo.download(session, request)
    with pytest.raises(SourceError, match="unexpected answer"):
        open_meteo.download(session, request)
    with pytest.raises(SourceError, match="unexpected answer"):
        open_meteo.download(session, request)
    assert "start_date=2026-03-28" in (responses.calls[0].request.url or "")


@responses.activate
def test_fetch_stores_each_month_once_settled(store: DataStore, sleep: SleepLog) -> None:
    responses.get(open_meteo.PREVIOUS_RUNS_URL, body=FORECAST)
    responses.get(open_meteo.ARCHIVE_URL, body=ACTUAL)
    settled = open_meteo.Request("forecast", KYIV_POINT, date(2026, 1, 1), date(2026, 1, 31))
    store.write_raw(settled.key, FORECAST, "open-meteo", {})

    period = Period(date(2026, 1, 1), date(2026, 2, 10), today=date(2026, 2, 11))
    options = FetchOptions(sleep=sleep)
    report = open_meteo.fetch_weather(store, requests.Session(), [KYIV_POINT], period, options)

    assert report.kept == ["open-meteo/forecast/kyiv/2026-01.json"]
    # January's actuals are not settled yet (the reanalysis lags), so they come with February's.
    assert report.downloaded == [
        "open-meteo/actual/kyiv/2026-01.json",
        "open-meteo/actual/kyiv/2026-02.json",
        "open-meteo/forecast/kyiv/2026-02.json",
    ]
    assert "end_date=2026-02-04" in (responses.calls[1].request.url or "")
    assert "hourly" not in store.records()["raw/open-meteo/forecast/kyiv/2026-02.json"].params


def test_parse_turns_columns_into_long_rows_with_kinds() -> None:
    actual = open_meteo.parse_hourly(ACTUAL, "kyiv")
    forecast = open_meteo.parse_hourly(FORECAST, "kyiv")

    assert list(actual.columns) == ["location", "time_utc", "variable", "kind", "value"]
    assert set(actual["kind"]) == {"actual"}
    assert actual["time_utc"].iloc[0] == pd.Timestamp("2026-03-28T22:00Z")
    temperature = actual[actual["variable"] == "temperature_2m"]["value"]
    assert temperature.iloc[:2].tolist() == [3.1, 2.8]
    assert pd.isna(temperature.iloc[2])
    assert sorted(set(forecast["kind"])) == ["forecast_d1", "forecast_d2"]
    assert set(forecast["variable"]) == {
        "temperature_2m",
        "cloud_cover",
        "shortwave_radiation",
        "wind_speed_100m",
    }


def _document(**changes: object) -> bytes:
    document = json.loads(ACTUAL)
    document.update(changes)
    return json.dumps(document).encode()


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"{broken", "not a readable Open-Meteo answer"),
        (b'{"latitude": 1}', "not a readable Open-Meteo answer"),
        (_document(utc_offset_seconds=7200), "not in GMT"),
        (
            _document(hourly={"time": ["2026-03-28T22:00"], "temperature_2m": [1.0, 2.0]}),
            "has 2 values for 1 hours",
        ),
        (_document(hourly={"time": ["2026-03-28T22:00"]}), "holds no variables"),
        (
            _document(hourly={"time": ["2026-03-28T22:00"], "cloud_cover_previous_dayX": [1.0]}),
            "forecast lead",
        ),
    ],
)
def test_unreadable_answers_are_errors(content: bytes, message: str) -> None:
    with pytest.raises(SourceError, match=message):
        open_meteo.parse_hourly(content, "kyiv")


def test_build_weather_reads_every_stored_answer(store: DataStore) -> None:
    store.write_raw("open-meteo/actual/kyiv/2026-03.json", ACTUAL, "open-meteo", {})
    store.write_raw("open-meteo/forecast/odesa/2026-03.json", FORECAST, "open-meteo", {})

    weather, rejected = open_meteo.build_weather(store)

    assert set(weather["location"]) == {"kyiv", "odesa"}
    assert len(weather) == 4 * 3 + 8 * 3
    assert rejected.empty


def test_build_weather_with_nothing_stored_is_empty(store: DataStore) -> None:
    weather, rejected = open_meteo.build_weather(store)

    assert weather.empty
    assert rejected.empty


def test_series_start_at_their_first_value_and_keep_later_gaps() -> None:
    hours = pd.date_range("2024-01-19T09:00Z", periods=5, freq="h")

    def series(variable: str, values: list[float]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "location": "kyiv",
                "time_utc": hours,
                "variable": variable,
                "kind": "forecast_d1",
                "value": values,
            }
        )

    weather = pd.concat(
        [
            series("temperature_2m", [np.nan, np.nan, 1.0, np.nan, 2.0]),
            series("cloud_cover", [np.nan] * 5),
        ],
        ignore_index=True,
    )

    trimmed = open_meteo.drop_leading_empty(weather)

    temperature = trimmed[trimmed["variable"] == "temperature_2m"]
    assert temperature["time_utc"].tolist() == list(hours[2:])
    assert temperature["value"].isna().tolist() == [False, True, False]
    assert (trimmed["variable"] == "cloud_cover").sum() == 5


def test_every_weather_variable_has_physical_limits() -> None:
    assert set(WEATHER_LIMITS) == set(WEATHER_VARIABLES)
    assert all(low < high for low, high in WEATHER_LIMITS.values())


@pytest.mark.parametrize(
    ("variable", "value", "impossible"),
    [
        ("shortwave_radiation", 5710.0, True),
        ("shortwave_radiation", -0.5, True),
        ("shortwave_radiation", 1500.0, False),
        ("cloud_cover", 101.0, True),
        ("cloud_cover", 0.0, False),
        ("temperature_2m", -51.0, True),
        ("wind_speed_100m", 80.0, True),
        ("snow_depth", 1e6, False),
    ],
)
def test_impossible_values_are_emptied_and_kept_aside(
    variable: str, value: float, impossible: bool
) -> None:
    weather = pd.DataFrame(
        {
            "location": "lviv",
            "time_utc": pd.date_range("2025-06-12T10:00Z", periods=2, freq="h"),
            "variable": variable,
            "kind": "forecast_d1",
            "value": [value, np.nan],
        }
    )

    cleaned, rejected = open_meteo.remove_impossible(weather)

    assert cleaned["value"].isna().tolist() == [impossible, True]
    assert rejected["value"].tolist() == ([value] if impossible else [])
    assert list(rejected.columns) == list(weather.columns)


def test_the_points_cover_six_distinct_places() -> None:
    assert len({location.name for location in LOCATIONS}) == 6
    assert all(
        44 < location.latitude < 53 and 22 < location.longitude < 41 for location in LOCATIONS
    )
