from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from ua_power_forecast.caps import FIELDS, caps_for, load_caps
from ua_power_forecast.contracts import PRICE_HISTORY_START
from ua_power_forecast.days import build_calendar, hours_in_day
from ua_power_forecast.errors import ConfigError


@pytest.mark.parametrize(
    ("day", "hours"), [(date(2026, 3, 29), 23), (date(2026, 10, 25), 25), (date(2026, 6, 1), 24)]
)
def test_kyiv_days_have_23_24_or_25_hours(day: date, hours: int) -> None:
    assert hours_in_day(day) == hours


def test_holidays_stop_being_days_off_under_martial_law() -> None:
    calendar = build_calendar(date(2021, 1, 1), date(2026, 12, 31)).set_index("date")

    christmas_2021 = calendar.loc[date(2021, 1, 7)]
    assert christmas_2021["holiday"] == "Christmas Day"
    assert christmas_2021["is_day_off"]
    assert not christmas_2021["martial_law"]

    independence_2026 = calendar.loc[date(2026, 8, 24)]  # a Monday
    assert independence_2026["holiday"] == "Independence Day"
    assert independence_2026["is_holiday"]
    assert not independence_2026["is_day_off"]
    assert independence_2026["martial_law"]

    saturday = calendar.loc[date(2026, 3, 28)]
    assert saturday["is_weekend"]
    assert saturday["is_day_off"]
    assert not saturday["is_holiday"]
    assert calendar.loc[date(2026, 3, 29)]["hours_in_day"] == 23


def test_a_calendar_that_ends_before_it_starts_is_refused() -> None:
    with pytest.raises(ConfigError, match="ends"):
        build_calendar(date(2026, 3, 2), date(2026, 3, 1))


def test_the_shipped_caps_give_a_maximum_for_every_hour_since_the_price_history_starts() -> None:
    rules = load_caps()
    days = pd.date_range(PRICE_HISTORY_START, "2027-12-31", freq="D").date
    local_dates = pd.Series([day for day in days for _ in range(24)])

    caps = caps_for(rules, local_dates, pd.Series(list(range(24)) * len(days)))

    assert caps["cap_max_uah"].notna().all()
    assert all(rule.source.startswith("https://") for rule in rules)
    before = caps_for(rules, pd.Series([PRICE_HISTORY_START - timedelta(days=1)]), pd.Series([12]))
    assert before.isna().all(axis=None)


# A decision takes effect on the day of an auction and applies from the next delivery day; these
# are the first and last delivery days around each change.
@pytest.mark.parametrize(
    ("day", "hour", "maximum"),
    [
        (date(2023, 6, 30), 19, 4000.0),
        (date(2023, 7, 1), 19, 7200.0),
        (date(2023, 11, 30), 17, 5600.0),
        (date(2023, 12, 1), 17, 7500.0),
        (date(2024, 5, 31), 23, 3000.0),
        (date(2024, 6, 1), 23, 6900.0),
        (date(2024, 12, 15), 12, 5600.0),
        (date(2025, 7, 31), 18, 9000.0),
        (date(2025, 8, 1), 18, 15000.0),
        (date(2026, 1, 17), 3, 5600.0),
        (date(2026, 1, 18), 3, 15000.0),
        (date(2026, 3, 31), 3, 15000.0),
        (date(2026, 4, 1), 3, 5600.0),
        (date(2026, 5, 1), 3, 15000.0),
        (date(2026, 11, 1), 3, 15000.0),
    ],
)
def test_each_cap_change_applies_from_its_delivery_day(
    day: date, hour: int, maximum: float
) -> None:
    caps = caps_for(load_caps(), pd.Series([day]), pd.Series([hour]))

    assert caps["cap_max_uah"].iloc[0] == maximum


@pytest.mark.parametrize(
    ("day", "minimum"),
    [
        (date(2023, 3, 15), None),
        (date(2023, 7, 1), 10.0),
        (date(2026, 10, 31), 10.0),
        (date(2026, 11, 1), None),
    ],
)
def test_the_minimum_is_empty_where_none_is_confirmed_or_set(
    day: date, minimum: float | None
) -> None:
    caps = caps_for(load_caps(), pd.Series([day]), pd.Series([12]))

    if minimum is None:
        assert pd.isna(caps["cap_min_uah"].iloc[0])
    else:
        assert caps["cap_min_uah"].iloc[0] == minimum


def _write_caps(path: Path, *rows: str) -> Path:
    path.write_text(",".join(FIELDS) + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_hourly_caps_apply_only_to_their_hours(tmp_path: Path) -> None:
    path = _write_caps(
        tmp_path / "caps.csv",
        "2025-01-01,,DAM,0,17,5000,10,https://example.org/a,day",
        "2025-01-01,,DAM,17,24,9000,10,https://example.org/a,evening",
    )

    caps = caps_for(load_caps(path), pd.Series([date(2025, 3, 1)] * 3), pd.Series([0, 16, 17]))

    assert caps["cap_max_uah"].tolist() == [5000.0, 5000.0, 9000.0]


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("2025-01-01,,IDM,0,24,5000,10,https://example.org/a,x", "unknown market"),
        ("2025-01-01,,DAM,5,5,5000,10,https://example.org/a,x", "not a range"),
        ("2025-01-01,,DAM,0,25,5000,10,https://example.org/a,x", "not a range"),
        (
            "2025-02-01,2025-01-01,DAM,0,24,5000,10,https://example.org/a,x",
            "valid_until is not after",
        ),
        ("2025-01-01,,DAM,0,24,10,5000,https://example.org/a,x", "min_uah is not below"),
        ("2025-01-01,,DAM,0,24,5000,10,http://example.org/a,x", "https source"),
        ("2025-01-01,,DAM,0,24,lots,10,https://example.org/a,x", "is not a number"),
        ("2025-13-01,,DAM,0,24,5000,10,https://example.org/a,x", "line 2"),
    ],
)
def test_invalid_cap_rows_name_their_line(tmp_path: Path, row: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_caps(_write_caps(tmp_path / "caps.csv", row))


def test_overlapping_caps_are_refused(tmp_path: Path) -> None:
    path = _write_caps(
        tmp_path / "caps.csv",
        "2025-01-01,2025-06-01,DAM,0,24,5000,10,https://example.org/a,x",
        "2025-05-01,,DAM,8,9,7000,10,https://example.org/b,y",
    )

    with pytest.raises(ConfigError, match="overlap"):
        load_caps(path)


def test_a_bad_header_or_missing_file_is_refused(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("from,to\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="header"):
        load_caps(bad)
    with pytest.raises(ConfigError, match="cannot read"):
        load_caps(tmp_path / "missing.csv")
