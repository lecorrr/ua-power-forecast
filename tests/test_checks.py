from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ua_power_forecast import checks
from ua_power_forecast.store import DataStore

HOURS = pd.date_range("2026-03-29T00:00Z", periods=6, freq="h")


def prices(**columns: Any) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "zone": "HU",
            "hour_utc": HOURS,
            "price": 100.0,
            "currency": "EUR",
            "points": 4,
            "expected_points": 4,
        }
    )
    for name, value in columns.items():
        frame[name] = value
    return frame


def levels(findings: list[checks.Finding]) -> list[tuple[str, str]]:
    return [(finding.level, finding.message.split(":")[0]) for finding in findings]


def test_clean_prices_have_no_findings() -> None:
    assert checks.check_prices(prices()) == []


def test_price_problems_are_named() -> None:
    frame = prices(
        price=[100.0, np.nan, 100.0, 100.0, 100.0, 100.0],
        points=[4, 4, 3, 4, 4, 4],
        currency=["EUR"] * 5 + ["PLN"],
    )
    frame = pd.concat([frame.drop(index=3), frame.iloc[[0]]], ignore_index=True)

    findings = checks.check_prices(frame)

    assert levels(findings) == [
        ("error", "duplicate hours"),
        ("error", "1 prices are not numbers"),
        ("warning", "hours missing between 2026-03-29 and 2026-03-29"),
        ("warning", "1 hours average fewer points than their resolution has"),
        ("warning", "published in more than one currency"),
    ]
    assert str(findings[0]).startswith(
        "ERROR   prices HU: duplicate hours: 2026-03-29 00:00:00+00:00"
    )


def test_long_lists_are_shortened() -> None:
    frame = pd.concat([prices(), prices().iloc[:4]], ignore_index=True)

    (finding,) = checks.check_prices(frame)

    assert finding.message.endswith("and 1 more")


def test_every_missing_day_of_prices_is_named() -> None:
    hours = pd.date_range("2026-11-17T23:00Z", "2026-12-22T22:00Z", freq="h")
    market_day = pd.Series(hours.tz_convert("Europe/Brussels").date)
    absent = market_day.isin([date(2026, 11, 20), date(2026, 12, 19)])
    frame = pd.DataFrame(
        {"zone": "HU", "hour_utc": hours, "price": 100.0, "currency": "EUR", "points": 4}
    ).assign(expected_points=4)

    (two,) = checks.check_prices(frame.loc[~absent])
    (one,) = checks.check_prices(frame.loc[~absent | (market_day == date(2026, 12, 19))])

    assert two.message == (
        "hours missing between 2026-11-17 and 2026-12-22: 48 hours in 2 gaps, longest "
        "2026-11-19 23:00 to 2026-11-20 22:00 (24 h); 2026-12-18 23:00 to 2026-12-19 22:00 (24 h) "
        "UTC"
    )
    assert one.message == (
        "hours missing between 2026-11-17 and 2026-12-22: 1 gap, "
        "2026-11-19 23:00 to 2026-11-20 22:00 (24 h) UTC"
    )


def weather(values: list[float], variable: str = "temperature_2m") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "location": "kyiv",
            "time_utc": HOURS[: len(values)],
            "variable": variable,
            "kind": "actual",
            "value": values,
        }
    )


def test_weather_gaps_empty_values_and_impossible_values_are_found() -> None:
    frame = pd.concat(
        [
            weather([1.0, np.nan, 3.0, 4.0, 5.0, 6.0]).drop(index=2),
            weather([0.0, 0.0, 0.0, 0.0, 0.0, 2000.0], "shortwave_radiation"),
        ],
        ignore_index=True,
    )

    findings = checks.check_weather(frame)

    assert [(f.level, f.area, f.message.split(":")[0]) for f in findings] == [
        ("error", "weather kyiv actual shortwave_radiation", "1 values outside 0..1500"),
        ("warning", "weather kyiv actual temperature_2m", "hours missing"),
        ("warning", "weather actual temperature_2m", "20.0% of values are empty at kyiv"),
    ]


def wind(location: str, empty: list[int]) -> pd.DataFrame:
    """200 hours of a forecast series for one location, with the given positions empty."""
    values = np.ones(200)
    values[empty] = np.nan
    return pd.DataFrame(
        {
            "location": location,
            "time_utc": pd.date_range("2026-03-01T00:00Z", periods=200, freq="h"),
            "variable": "wind_speed_100m",
            "kind": "forecast_d1",
            "value": values,
        }
    )


SOURCE_GAPS = [10, 11, 12, *range(100, 150)]


def test_empty_hours_shared_by_locations_are_reported_once_with_their_gaps() -> None:
    frame = pd.concat(
        [wind("kyiv", SOURCE_GAPS), wind("lviv", SOURCE_GAPS), wind("odesa", [*SOURCE_GAPS, 190])],
        ignore_index=True,
    )

    shared, odesa = checks.check_weather(frame)

    assert shared.area == odesa.area == "weather forecast_d1 wind_speed_100m"
    assert shared.message.startswith("26.5% of values are empty at kyiv, lviv: 53 hours in 2 gaps")
    longest = shared.message.index("2026-03-05 04:00 to 2026-03-07 05:00 (50 h)")
    assert longest < shared.message.index("2026-03-01 10:00 to 12:00 (3 h)")
    assert odesa.message.startswith("27.0% of values are empty at odesa: 54 hours in 3 gaps")
    assert odesa.message.endswith("2026-03-08 22:00 UTC")


def test_a_gap_at_every_location_names_them_all_at_once() -> None:
    frame = pd.concat([wind("kyiv", SOURCE_GAPS), wind("lviv", SOURCE_GAPS)], ignore_index=True)

    (finding,) = checks.check_weather(frame)

    assert "of values are empty at all 2 locations" in finding.message


def test_empty_latest_hours_of_the_models_weather_are_reported_however_few() -> None:
    # Positions 198 and 199 are the last two hours of 200; 100 is long past and one in 200.
    kyiv, lviv = wind("kyiv", [100, 198, 199]), wind("lviv", [198, 199])
    frame = pd.concat([kyiv, lviv], ignore_index=True)

    day_ahead = checks.check_weather(frame.assign(value=frame["value"].where(frame.index != 100)))
    two_days_ahead = checks.check_weather(frame.assign(kind="forecast_d2"))

    assert not [f for f in day_ahead if "of the last" in f.message]  # not what the models read
    (latest,) = [f for f in two_days_ahead if "of the last" in f.message]
    assert (latest.level, latest.area) == ("warning", "weather forecast_d2 wind_speed_100m")
    assert latest.message == (
        "2 of the last 48 hours are empty at all 2 locations: 1 gap, 2026-03-09 06:00 to 07:00 "
        "(2 h) UTC"
    )


def test_rejected_weather_values_are_warnings_naming_value_and_hour() -> None:
    rejected = pd.DataFrame(
        {
            "location": "lviv",
            "time_utc": [pd.Timestamp("2025-06-12T10:00Z")],
            "variable": "shortwave_radiation",
            "kind": "forecast_d1",
            "value": [5710.0],
        }
    )

    (finding,) = checks.check_weather_rejected(rejected)

    assert (finding.level, finding.area) == (
        "warning",
        "weather lviv forecast_d1 shortwave_radiation",
    )
    assert finding.message == (
        "1 impossible values emptied (allowed 0..1500): 5710 at 2025-06-12 10:00 UTC"
    )


def test_no_rejected_weather_values_means_no_findings() -> None:
    assert checks.check_weather_rejected(pd.DataFrame()) == []


def test_rate_gaps_and_jumps_are_warnings() -> None:
    rates = pd.DataFrame(
        {
            "date": [date(2026, 3, 1), date(2026, 3, 2), date(2026, 3, 12)],
            "eur_uah": [49.0, 49.1, 56.0],
        }
    )

    assert levels(checks.check_rates(rates)) == [
        ("warning", "gaps over 5 days before 2026-03-12"),
        ("warning", "changes over 10% in a day on 2026-03-12"),
    ]


def test_dataset_prices_outside_known_caps_are_errors() -> None:
    dataset = pd.DataFrame(
        {
            "hour_utc": HOURS[:4],
            "price_uah": [15000.0, 15000.5, 5.0, np.nan],
            "cap_max_uah": [15000.0, 15000.0, 15000.0, np.nan],
            "cap_min_uah": [10.0, 10.0, 10.0, np.nan],
        }
    )

    assert levels(checks.check_dataset(dataset)) == [
        ("error", "1 prices above the maximum cap"),
        ("error", "1 prices below the minimum cap"),
        ("warning", "1 hours have no Ukrainian price in hryvnias"),
    ]


@pytest.mark.parametrize(
    ("check", "area"),
    [
        (checks.check_prices, "prices"),
        (checks.check_weather, "weather"),
        (checks.check_rates, "rates"),
        (checks.check_dataset, "dataset"),
    ],
)
def test_empty_tables_are_reported_not_failed(check: object, area: str) -> None:
    (finding,) = check(pd.DataFrame())  # type: ignore[operator]

    assert (finding.level, finding.area) == ("warning", area)


def test_damaged_files_are_errors(store: DataStore) -> None:
    store.write_raw("nbu/eur/2026.json", b"[]", "nbu", {}).write_bytes(b"[")

    (finding,) = checks.check_store(store)

    assert finding.level == "error"
    assert "does not match its manifest entry" in finding.message
