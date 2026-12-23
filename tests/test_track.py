"""The live record: which saved forecasts it scores, and how."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import NoReturn

import numpy as np
import pandas as pd
import pytest
from helpers import synthetic_hourly

from ua_power_forecast import cli
from ua_power_forecast.contracts import KYIV
from ua_power_forecast.cutoff import auction_close
from ua_power_forecast.forecast import TREES_ONLY, DayForecast, save_forecast
from ua_power_forecast.store import DataStore
from ua_power_forecast.track import finished, live_forecasts, overall

MONDAY = date(2025, 2, 10)
TREES = {"gbm_q50": "Gbm(...)", "cap_gbm": "CapGbm(...)"}


@pytest.fixture(scope="module")
def hourly() -> pd.DataFrame:
    return synthetic_hourly(date(2025, 1, 20), date(2025, 2, 11))


def save(
    root: Path,
    hourly: pd.DataFrame,
    day: date,
    miss: float,
    *,
    hours_before: float = 2,
    models: dict[str, str] = TREES,
    without_weather: dict[str, list[str]] | None = None,
) -> None:
    """A saved forecast for `day` that is `miss` too high in every hour. Its 90% range holds
    every price and its 50% range the first 12, whatever the miss."""
    known = hourly.loc[hourly["local_date"] == day]
    price = known["price_uah"].fillna(4000).to_numpy()
    first_half = np.arange(len(known)) < 12
    table = pd.DataFrame(
        {
            "hour_utc": known["hour_utc"].to_numpy(),
            "local_time": pd.DatetimeIndex(known["hour_utc"]).tz_convert(KYIV),
            "forecast_uah": price + miss,
            "low_50_uah": np.where(first_half, price, price + 1),
            "high_50_uah": price + 2,
            "low_90_uah": price - 1,
            "high_90_uah": price,
            "p_max_cap": 0.0,
            "max_cap_uah": 15000.0,
            "min_cap_uah": 10.0,
        }
    )
    made = (auction_close(day) - pd.Timedelta(hours=hours_before)).to_pydatetime()
    record = {
        "created_utc": made.isoformat(),
        "day": day,
        "replay": hours_before <= 0,
        "models": models,
        "hours_without_weather": without_weather or {},
        "code": {"git_commit": "aead5714f3b17794", "git_dirty": False},
    }
    forecast = DayForecast(day, table, [], TREES_ONLY, {})
    save_forecast(root / f"{made:%Y%m%dT%H%M%SZ}-{day}", forecast, record)


def test_a_live_forecast_is_scored_against_the_prices_and_the_naive_forecast(
    tmp_path: Path, hourly: pd.DataFrame
) -> None:
    save(tmp_path, hourly, MONDAY, miss=100, models={**TREES, "mlp_range": "RangeNetwork(...)"})

    (row,) = live_forecasts(tmp_path, hourly).to_dict(orient="records")

    prices = hourly.set_index(["local_date", "local_hour"])["price_uah"]
    a_week_before = prices.loc[MONDAY - timedelta(days=7)]  # what naive repeats on a Monday
    assert (row["day"], row["hours"], row["source"]) == (MONDAY, 24, "trees + network")
    assert row["mae"] == pytest.approx(100, abs=0.01)  # the CSV is rounded to the kopiyka
    assert row["naive_mae"] == pytest.approx((a_week_before - prices.loc[MONDAY]).abs().mean())
    assert (row["held_50"], row["held_90"]) == (0.5, 1.0)


def test_a_replay_is_left_out(tmp_path: Path, hourly: pd.DataFrame) -> None:
    save(tmp_path, hourly, MONDAY, miss=100, hours_before=-24)

    assert live_forecasts(tmp_path, hourly).empty


def test_until_its_prices_come_a_forecast_has_no_scores(
    tmp_path: Path, hourly: pd.DataFrame
) -> None:
    save(tmp_path, hourly, MONDAY, miss=100)
    unknown = hourly.loc[hourly["local_date"] != MONDAY]
    not_yet = hourly.assign(price_uah=hourly["price_uah"].where(hourly["local_date"] != MONDAY))

    for table in (unknown, not_yet):
        live = live_forecasts(tmp_path, table)
        assert list(live["hours"]) == [0]
        assert live[["mae", "naive_mae", "held_50", "held_90"]].isna().all(axis=None)
        assert overall(live) == {}


def test_only_the_hours_whose_price_has_come_are_scored(
    tmp_path: Path, hourly: pd.DataFrame
) -> None:
    save(tmp_path, hourly, MONDAY, miss=100)
    evening = (hourly["local_date"] == MONDAY) & (hourly["local_hour"] >= 12)

    live = live_forecasts(tmp_path, hourly.assign(price_uah=hourly["price_uah"].mask(evening)))

    assert (live.at[0, "hours"], live.at[0, "held_50"]) == (12, 1.0)
    assert live.at[0, "mae"] == pytest.approx(100, abs=0.01)


def test_a_folder_left_by_an_interrupted_save_is_passed_over(
    tmp_path: Path, hourly: pd.DataFrame
) -> None:
    save(tmp_path, hourly, MONDAY, miss=100)
    (folder,) = tmp_path.iterdir()
    folder.rename(folder.with_suffix(".partial"))
    (tmp_path / "20250210T080000Z-2025-02-11").mkdir()  # not one of ours: nothing in it

    assert live_forecasts(tmp_path, hourly).empty


def test_only_a_live_forecast_by_the_same_models_with_all_its_weather_is_finished(
    tmp_path: Path, hourly: pd.DataFrame
) -> None:
    tuesday = MONDAY + timedelta(days=1)
    save(tmp_path, hourly, MONDAY, miss=0, hours_before=9, without_weather={"wind": ["23:00"]})
    save(tmp_path, hourly, MONDAY, miss=0, hours_before=8, models={**TREES, "mlp_range": "..."})
    save(tmp_path, hourly, MONDAY, miss=0, hours_before=-1)
    save(tmp_path, hourly, tuesday, miss=0)

    assert finished(tmp_path, MONDAY, set(TREES)) is None

    save(tmp_path, hourly, MONDAY, miss=0, hours_before=7)
    save(tmp_path, hourly, MONDAY, miss=0, hours_before=6)

    newest = finished(tmp_path, MONDAY, set(TREES))
    assert newest is not None
    assert newest.name == "20250209T040000Z-2025-02-10"


def test_each_day_counts_once_by_its_last_forecast_before_the_close(
    tmp_path: Path, hourly: pd.DataFrame
) -> None:
    save(tmp_path, hourly, MONDAY, miss=500, hours_before=10)
    save(tmp_path, hourly, MONDAY, miss=100, hours_before=1)
    save(tmp_path, hourly, MONDAY + timedelta(days=1), miss=300)

    live = live_forecasts(tmp_path, hourly)

    assert list(live["mae"].round()) == [300, 100, 500]  # newest first
    scores = overall(live)
    assert (scores["days"], scores["hours"]) == (2, 48)
    assert scores["mae"] == pytest.approx(200, abs=0.01)


def offline() -> cli.Services:
    def refuse(*_: object) -> NoReturn:
        raise AssertionError("the live record must not use the network")

    now = datetime(2025, 2, 12, 9, 0, tzinfo=UTC)
    return cli.Services(
        today=now.date, session=refuse, entsoe_client=refuse, token=refuse, now=lambda: now
    )


def forecasts(store: DataStore) -> int:
    return cli.run(["--data-dir", str(store.root), "forecasts"], services=offline())


def test_the_command_lists_the_live_forecasts_and_what_is_still_to_come(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], hourly: pd.DataFrame
) -> None:
    store = DataStore(tmp_path / "data")
    tuesday = MONDAY + timedelta(days=1)
    save(store.root / "forecasts", hourly, MONDAY, miss=100)
    save(store.root / "forecasts", hourly, tuesday, miss=100)
    store.write_table("hourly", hourly.loc[hourly["local_date"] <= MONDAY])

    assert forecasts(store) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split() == [
        "2025-02-11", "2025-02-10", "10:00", "trees", "aead571", "0", "-", "-", "-", "-",
    ]  # fmt: skip
    assert lines[2].split()[:6] == ["2025-02-10", "2025-02-09", "10:00", "trees", "aead571", "24"]
    assert lines[2].split()[6] == "100"
    assert lines[2].split()[-2:] == ["50%", "100%"]
    assert lines[3].startswith(
        "over 1 day, by the last forecast before each close: MAE 100 against"
    )
    assert lines[4].startswith("no prices yet for 2025-02-11: fetch them after the auction")


def test_without_forecasts_or_prices_the_command_says_what_to_do(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], hourly: pd.DataFrame
) -> None:
    store = DataStore(tmp_path / "data")
    assert forecasts(store) == 1
    assert "fetch the prices, then run `uapf build`" in capsys.readouterr().err

    store.write_table("hourly", hourly)
    assert forecasts(store) == 0
    assert "run `uapf forecast` before an auction closes" in capsys.readouterr().out
