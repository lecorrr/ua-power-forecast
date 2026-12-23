from __future__ import annotations

import json
import sys
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import NoReturn

import numpy as np
import pandas as pd
import pytest
from helpers import synthetic_hourly, synthetic_tables, with_cap_hits

from ua_power_forecast import cli
from ua_power_forecast.caps import load_caps
from ua_power_forecast.contracts import KYIV
from ua_power_forecast.dataset import build_dataset
from ua_power_forecast.errors import ForecastError
from ua_power_forecast.forecast import (
    CHOSEN_RANGES,
    COLUMNS,
    QUANTILE_COLUMNS,
    TREES_ONLY,
    DayForecast,
    forecast_day,
    forecast_lines,
    missing_inputs,
)
from ua_power_forecast.store import DataStore

FIRST, LAST = date(2024, 10, 1), date(2025, 2, 10)
COMING = date(2025, 2, 11)  # its auction closes at 10:00 UTC on 10 February
BEFORE_THE_CLOSE = datetime(2025, 2, 10, 8, 0, tzinfo=UTC)
PROVENANCE: dict[str, object] = {"code": {"git_commit": "c041b8d", "git_dirty": False}}
WEATHER = ("cloud_cover", "shortwave_radiation", "temperature_2m", "wind_speed_100m")


@pytest.fixture(scope="module")
def tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return synthetic_tables(FIRST, LAST, weather_through=COMING)


@pytest.fixture(scope="module")
def coming(tables: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> DayForecast:
    dataset = with_cap_hits(build_dataset(*tables, load_caps(), through=COMING))
    return forecast_day(dataset, COMING, ranges=TREES_ONLY, calibration_days=2)


def test_a_coming_day_is_forecast_hour_by_hour_within_its_caps(coming: DayForecast) -> None:
    hours = coming.hours

    assert list(hours.columns) == list(COLUMNS)
    assert len(hours) == 24
    assert hours["local_time"].iloc[0] == pd.Timestamp("2025-02-11 00:00", tz=KYIV)
    in_order = ["low_90_uah", "low_50_uah", "forecast_uah", "high_50_uah", "high_90_uah"]
    assert (np.diff(hours[in_order].to_numpy(), axis=1) >= 0).all()
    assert (hours["high_90_uah"] <= hours["max_cap_uah"]).all()
    assert hours["p_max_cap"].between(0, 1).all()
    assert coming.calibrated_on == [date(2025, 2, 9), date(2025, 2, 10)]
    assert set(coming.models) == {*(f"gbm_q{q:02d}" for q in (5, 25, 50, 75, 95)), "cap_gbm"}


@pytest.mark.parametrize(
    ("ranges", "family"), [(TREES_ONLY, "gbm"), (CHOSEN_RANGES, "gbm+mlp")], ids=["trees", "mean"]
)
def test_a_replayed_day_gives_the_backtests_numbers(
    tmp_path: Path, request: pytest.FixtureRequest, ranges: tuple[str, ...], family: str
) -> None:
    if ranges == CHOSEN_RANGES:
        request.getfixturevalue("training")
    dataset = with_cap_hits(synthetic_hourly(FIRST, LAST))
    store = DataStore(tmp_path / "data")
    store.write_table("hourly", dataset)
    day = date(2025, 2, 5)
    command = [
        "--data-dir", str(store.root), "backtest", "--since", str(day), "--until", str(day),
        "--models", f"{','.join(ranges)},cap_gbm", "--calibration-days", "2", "--jobs", "1",
    ]  # fmt: skip
    assert cli.run(command, services=offline(BEFORE_THE_CLOSE)) == 0
    (folder,) = (store.root / "backtests").iterdir()
    saved = pd.read_parquet(folder / "forecasts.parquet")
    saved = saved.pivot(index="hour_utc", columns="model", values="forecast")

    forecast = forecast_day(dataset, day, ranges=ranges, calibration_days=2)
    hours = forecast.hours.set_index("hour_utc")
    saved.index = pd.DatetimeIndex(saved.index).as_unit(pd.DatetimeIndex(hours.index).unit)

    for column, quantile in QUANTILE_COLUMNS.items():
        expected = saved[f"{family}_q{round(quantile * 100):02d}+cap+cqr"]
        pd.testing.assert_series_equal(hours[column], expected, check_names=False)
    pd.testing.assert_series_equal(hours["p_max_cap"], saved["cap_gbm"], check_names=False)


def test_missing_inputs_are_named_with_how_to_get_them(
    tables: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    complete = build_dataset(*tables, load_caps(), through=COMING)
    coming = complete["local_date"] == COMING
    no_prices = complete.assign(
        price_uah=complete["price_uah"].where(complete["local_date"] != LAST)
    )
    no_weather = complete.copy()
    no_weather.loc[coming, [f"{name}__forecast_d2" for name in WEATHER]] = np.nan
    no_cap = complete.assign(cap_max_uah=complete["cap_max_uah"].where(~coming))

    assert missing_inputs(complete, COMING) == []
    assert missing_inputs(no_prices, COMING) == [
        "the Ukrainian prices of 2025-02-10 (`uapf fetch prices`, then `uapf build`)"
    ]
    assert missing_inputs(no_weather, COMING) == [
        f"the weather forecasts for 2025-02-11 ({', '.join(WEATHER)}) "
        "(`uapf fetch weather`, then `uapf build`)"
    ]
    # Asked for before the day before, the forecasts are not out yet, whatever was fetched.
    assert missing_inputs(no_weather, COMING, today=date(2025, 2, 9)) == [
        f"the weather forecasts for 2025-02-11 ({', '.join(WEATHER)}): they come with "
        "`uapf fetch weather` on 2025-02-10, before the auction closes at 12:00 Kyiv time"
    ]
    assert missing_inputs(no_weather, COMING, today=LAST) == missing_inputs(no_weather, COMING)
    assert missing_inputs(no_cap, COMING) == [
        "the maximum price cap of 2025-02-11 (a rule in the caps table, or `--caps`)"
    ]
    assert missing_inputs(complete, date(2025, 2, 12)) == [
        "the hours of 2025-02-12 in the hourly table"
    ]
    with pytest.raises(ForecastError, match=r"the forecast for 2025-02-11 needs the Ukrainian"):
        forecast_day(no_prices, COMING)


def test_a_day_with_some_weather_missing_is_forecast_and_says_so(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    tables: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    prices, weather, rates = tables
    # As in the night before the auction, when the forecasts for the last hours are not out yet.
    late = weather["time_utc"] >= pd.Timestamp("2025-02-11 20:00", tz="UTC")
    wind = weather["variable"] == "wind_speed_100m"
    two_days_ahead = weather["kind"] == "forecast_d2"
    weather = weather.assign(value=weather["value"].mask(late & wind & two_days_ahead))
    store = store_with_tables(tmp_path, (prices, weather, rates))

    assert forecast(store, BEFORE_THE_CLOSE, "--trees-only") == 0

    out = capsys.readouterr().out
    assert "no weather forecast for 22:00 to 23:00: wind_speed_100m\n" in out
    (folder,) = (store.root / "forecasts").iterdir()
    record = json.loads((folder / "forecast.json").read_text())
    assert record["hours_without_weather"] == {"wind_speed_100m": ["22:00", "23:00"]}


def test_too_little_history_gives_no_forecast() -> None:
    dataset = synthetic_hourly(date(2025, 1, 1), date(2025, 1, 20))

    with pytest.raises(ForecastError, match=r"they need 56 complete days of history"):
        forecast_day(dataset, date(2025, 1, 20), ranges=TREES_ONLY, calibration_days=2)


def offline(now: datetime) -> cli.Services:
    def refuse(*_: object) -> NoReturn:
        raise AssertionError("a forecast must not use the network")

    return cli.Services(
        today=now.date,
        session=refuse,
        entsoe_client=refuse,
        token=refuse,
        now=lambda: now,
        provenance=lambda: PROVENANCE,
    )


def store_with_tables(tmp_path: Path, tables: tuple[pd.DataFrame, ...]) -> DataStore:
    store = DataStore(tmp_path / "data")
    for name, table in zip(("prices", "weather", "rates"), tables, strict=True):
        store.write_table(name, table)
    return store


def forecast(store: DataStore, now: datetime, *args: str) -> int:
    command = ["--data-dir", str(store.root), "forecast", "--calibration-days", "2", *args]
    return cli.run([*command, "--jobs", "1"], services=offline(now))


def test_the_command_forecasts_the_day_after_the_last_price_and_saves_it(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    tables: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    store = store_with_tables(tmp_path, tables)

    assert forecast(store, BEFORE_THE_CLOSE, "--trees-only") == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == (
        "forecast for Tuesday 11 February 2025; its auction closes on 10 February at 12:00, "
        "Kyiv time"
    )
    assert lines[1] == (
        "from the trees alone, with ranges calibrated on the misses of 2 earlier days; prices in "
        "UAH/MWh"
    )
    assert lines[3].split()[:2] == ["time", "forecast"]
    assert [line.split()[0] for line in lines[4:28]] == [f"{hour:02d}:00" for hour in range(24)]
    folder = store.root / "forecasts" / "20250210T080000Z-2025-02-11"
    assert lines[-1] == f"saved {folder}"
    table = pd.read_csv(folder / "forecast.csv")
    assert list(table.columns) == list(COLUMNS)
    assert len(table) == 24
    record = json.loads((folder / "forecast.json").read_text())
    assert (record["day"], record["last_price_day"], record["replay"]) == (
        "2025-02-11",
        "2025-02-10",
        False,
    )
    assert record["calibrated_on"] == ["2025-02-09", "2025-02-10"]
    assert record["hours_without_weather"] == {}
    assert record["code"] == PROVENANCE["code"]
    assert record["duration_s"] >= 0


def test_the_evening_two_days_ahead_is_told_when_to_come_back(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Prices are known through 10 February and so is the weather: all there is on the 9th.
    store = store_with_tables(tmp_path, synthetic_tables(FIRST, LAST))

    assert forecast(store, datetime(2025, 2, 9, 15, 0, tzinfo=UTC)) == 1

    message = capsys.readouterr().err
    assert "the forecast for 2025-02-11 needs the weather forecasts for 2025-02-11" in message
    assert "they come with `uapf fetch weather` on 2025-02-10" in message


def test_the_command_forecasts_with_the_trees_and_the_network(
    training: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    tables: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    store = store_with_tables(tmp_path, tables)

    assert forecast(store, BEFORE_THE_CLOSE) == 0

    assert "from the trees and the network, with ranges calibrated" in capsys.readouterr().out
    folder = store.root / "forecasts" / "20250210T080000Z-2025-02-11"
    record = json.loads((folder / "forecast.json").read_text())
    trees = {f"gbm_q{level:02d}" for level in (5, 25, 50, 75, 95)}
    assert set(record["models"]) == {*trees, "mlp_range", "cap_gbm"}


def test_without_pytorch_the_command_says_so_and_can_do_without(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tables: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    store = store_with_tables(tmp_path, tables)

    assert forecast(store, BEFORE_THE_CLOSE) == 1

    error = capsys.readouterr().err
    assert "run `uv sync --extra neural`" in error
    assert "`--trees-only`" in error


def test_a_past_day_is_replayed_and_says_so(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    tables: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    store = store_with_tables(tmp_path, tables)

    assert forecast(store, BEFORE_THE_CLOSE, "--day", "2025-02-05", "--trees-only") == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == (
        "forecast for Wednesday 5 February 2025; its auction closed on 4 February at 12:00, "
        "Kyiv time"
    )
    assert lines[1] == "that is past, so this replays the forecast from what was known then"


@pytest.mark.parametrize(
    ("tables_kept", "message"),
    [
        ((), "there is no prices or weather or rates table yet"),
        (("prices", "weather", "rates"), "there are no Ukrainian prices yet"),
    ],
)
def test_the_command_needs_the_processed_tables_with_ukrainian_prices(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], tables_kept: tuple[str, ...], message: str
) -> None:
    prices, weather, rates = synthetic_tables(date(2025, 1, 1), date(2025, 1, 2))
    store = DataStore(tmp_path / "data")
    for name, table in (("prices", prices.loc[prices["zone"] != "UA_IPS"]), ("weather", weather)):
        if name in tables_kept:
            store.write_table(name, table)
    if "rates" in tables_kept:
        store.write_table("rates", rates)

    assert forecast(store, BEFORE_THE_CLOSE) == 1

    assert message in capsys.readouterr().err


def hand_made(day: date, hours: int) -> DayForecast:
    """A forecast of 1,000 to 5,000 UAH/MWh in every hour of `day`, with a chosen cap chance."""
    start = pd.Timestamp(day).tz_localize(KYIV).tz_convert(UTC)
    utc = pd.date_range(start, periods=hours, freq="h")
    table = pd.DataFrame({"hour_utc": utc, "local_time": utc.tz_convert(KYIV)})
    table = table.assign(
        forecast_uah=3000.0, low_50_uah=2000.0, high_50_uah=4000.0, low_90_uah=1000.0,
        high_90_uah=5000.0, p_max_cap=0.5, max_cap_uah=15000.0, min_cap_uah=10.0,
    )  # fmt: skip
    return DayForecast(day, table, [day - timedelta(days=1)], TREES_ONLY, {})


@pytest.mark.parametrize(
    ("probability", "shown"), [(0.001, "<1%"), (0.5, "50%"), (0.996, ">99%"), (1.0, ">99%")]
)
def test_cap_chances_are_shown_as_whole_percentages(probability: float, shown: str) -> None:
    forecast = hand_made(COMING, 24)
    forecast.hours["p_max_cap"] = probability

    row = forecast_lines(forecast, BEFORE_THE_CLOSE)[4]

    assert row.split() == ["00:00", "3,000", "2,000", "to", "4,000", "1,000", "to", "5,000",
                           shown, "15,000"]  # fmt: skip


def test_variables_without_weather_in_the_same_hours_share_a_line() -> None:
    evening = ["21:00", "22:00", "23:00"]
    lacking = {"cloud_cover": evening, "wind_speed_100m": ["03:00", "03:00", "05:00"]}
    lacking["temperature_2m"] = evening
    coming = replace(hand_made(COMING, 24), without_weather=lacking)

    lines = forecast_lines(coming, BEFORE_THE_CLOSE)

    assert lines[2:6] == [
        "no weather forecast for 21:00 to 23:00: cloud_cover, temperature_2m",
        "no weather forecast for 03:00, 05:00: wind_speed_100m",
        "to fill that in, fetch the weather and build again before the auction closes",
        "",
    ]
    # Once the auction has closed, there is nothing left to do about it.
    assert forecast_lines(coming, BEFORE_THE_CLOSE + timedelta(hours=3))[3:6] == [*lines[2:4], ""]


def test_the_hours_of_a_clock_change_day_carry_their_zone() -> None:
    lines = forecast_lines(hand_made(date(2025, 10, 26), 25), BEFORE_THE_CLOSE)

    times = [" ".join(line.split()[:2]) for line in lines[4:29]]
    assert times[3:5] == ["03:00 EEST", "03:00 EET"]
