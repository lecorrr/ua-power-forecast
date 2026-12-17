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
        ("warning", "1 hours missing between 2026-03-29 and 2026-03-29"),
        ("warning", "1 hours average fewer points than their resolution has"),
        ("warning", "published in more than one currency"),
    ]
    assert str(findings[0]).startswith(
        "ERROR   prices HU: duplicate hours: 2026-03-29 00:00:00+00:00"
    )


def test_long_lists_are_shortened() -> None:
    frame = prices().iloc[[0, 5]]

    (finding,) = checks.check_prices(frame)

    assert finding.message.endswith("and 1 more")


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
        ("warning", "weather kyiv actual temperature_2m", "1 hours missing"),
        ("warning", "weather kyiv actual temperature_2m", "20.0% of values are empty"),
    ]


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
