from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest
from helpers import poisoned_after_close

from ua_power_forecast.backtest import run_backtest
from ua_power_forecast.baselines import BASELINES
from ua_power_forecast.cutoff import information_at
from ua_power_forecast.errors import DatasetError
from ua_power_forecast.evaluation import summary
from ua_power_forecast.features import MIN_DAYS
from ua_power_forecast.gbm import Gbm, gbm_rows

# Fewer, larger steps than the defaults to keep the tests quick; the code path is the same.
# The synthetic table has temperature as its only weather variable and Hungary as its neighbour.
SMALL = Gbm(rounds=100, learning_rate=0.15, weather=("temperature_2m",))
SMALL_LEVEL = Gbm(
    name="gbm_level", target="level", rounds=100, learning_rate=0.15, weather=("temperature_2m",)
)
WEEK = [date(2025, 1, 6) + timedelta(days=n) for n in range(7)]


def test_the_rows_of_a_day_describe_that_day(spring: pd.DataFrame) -> None:
    day = date(2026, 3, 20)  # a Friday
    yesterday = day - timedelta(days=1)

    rows = gbm_rows(information_at(spring, day), ("temperature_2m",), ("hu",))

    flat = rows.reset_index()
    row = flat.loc[(flat["local_date"] == day) & (flat["hour_of_day"] == 18)].iloc[0]
    by_hour = spring.set_index(["local_date", "local_hour"])
    assert row["price_d1"] == by_hour.loc[(yesterday, 18), "price_uah"]
    assert row["price_d7"] == by_hour.loc[(day - timedelta(days=7), 18), "price_uah"]
    assert row["price_d1_max"] == spring.loc[spring["local_date"] == yesterday, "price_uah"].max()
    assert row["hu_d1"] == by_hour.loc[(yesterday, 18), "price_eur_hu"]
    assert row["temperature_2m"] == by_hour.loc[(day, 18), "temperature_2m__forecast_d2"]
    assert row["cap_max"] == by_hour.loc[(day, 18), "cap_max_uah"]
    assert [row["hour"], row["weekday"], row["is_holiday"]] == [18, 4, 0]
    assert np.isnan(row["price"])  # not known at the close
    assert rows.index[-1] == (day, 23)


@pytest.mark.parametrize("model", [SMALL, SMALL_LEVEL], ids=["change", "level"])
def test_gbm_learns_what_the_naive_forecast_cannot(long_history: pd.DataFrame, model: Gbm) -> None:
    results = run_backtest(long_history, [BASELINES["naive"], model], WEEK)

    scores = summary(results, ["naive", model.name], baseline="naive")
    assert (scores.loc[[model.name], "rmae"] < 0.9).all()


def test_nothing_published_after_the_close_changes_a_gbm_forecast(
    long_history: pd.DataFrame,
) -> None:
    day = date(2025, 1, 8)

    clean = SMALL.forecast(information_at(long_history, day))
    dirty = SMALL.forecast(information_at(poisoned_after_close(long_history, day), day))

    np.testing.assert_array_equal(clean, dirty)


def test_every_process_fits_the_same_model(long_history: pd.DataFrame) -> None:
    alone = run_backtest(long_history, [SMALL], WEEK[:4])
    split = run_backtest(long_history, [SMALL], WEEK[:4], jobs=2)

    pd.testing.assert_frame_equal(alone, split)


@pytest.mark.parametrize(("day", "hours"), [(date(2024, 10, 27), 25), (date(2025, 3, 30), 23)])
def test_a_clock_change_day_gets_one_forecast_per_hour(
    long_history: pd.DataFrame, day: date, hours: int
) -> None:
    information = information_at(long_history, day)

    forecast = pd.Series(SMALL.forecast(information), index=information.target["local_hour"])

    assert len(forecast) == hours
    assert forecast.notna().all()
    if hours == 25:
        assert forecast[3].nunique() == 1  # the repeated 03:00 gets the clock hour's forecast


def test_too_little_history_gives_empty_forecasts_and_no_explanation(
    spring: pd.DataFrame,
) -> None:
    information = information_at(spring, date(2026, 4, 5))  # 35 days of prices before it

    assert np.isnan(SMALL.forecast(information)).all()
    with pytest.raises(DatasetError, match=f"fewer than {MIN_DAYS} days with prices"):
        SMALL.explain(information)


def test_without_yesterdays_prices_only_the_level_target_forecasts(
    long_history: pd.DataFrame,
) -> None:
    day = date(2025, 1, 8)
    gap = long_history.copy()
    gap.loc[gap["local_date"] == day - timedelta(days=1), "price_uah"] = np.nan
    information = information_at(gap, day)

    assert np.isnan(SMALL.forecast(information)).all()  # nothing to add the change to
    assert not np.isnan(SMALL_LEVEL.forecast(information)).any()


@pytest.mark.parametrize("model", [SMALL, SMALL_LEVEL], ids=["change", "level"])
def test_the_explanation_adds_up_to_the_forecast(long_history: pd.DataFrame, model: Gbm) -> None:
    day = date(2025, 1, 11)
    information = information_at(long_history, day)

    table = model.explain(information)

    np.testing.assert_allclose(table["forecast"], model.forecast(information), rtol=1e-9)
    np.testing.assert_allclose(table.drop(columns="forecast").sum(axis=1), table["forecast"])
    yesterday = long_history.loc[long_history["local_date"] == day - timedelta(days=1)]
    start = yesterday["price_uah"].to_numpy() if model.target == "change" else np.zeros(24)
    np.testing.assert_array_equal(table["start"], start)
    assert {"price_d1", "temperature_2m", "cap_max", "weekday"} < set(table.columns)


def test_after_a_jump_to_unseen_prices_the_change_target_keeps_up(
    long_history: pd.DataFrame,
) -> None:
    jumped = long_history.copy()
    jumped.loc[jumped["local_date"] >= date(2025, 2, 1), "price_uah"] *= 2.2
    days = [date(2025, 2, 3) + timedelta(days=n) for n in range(4)]

    results = run_backtest(jumped, [SMALL, SMALL_LEVEL], days)

    mae = summary(results, ["gbm", "gbm_level"], baseline="gbm")["mae"]
    assert mae["gbm_level"] > 2 * mae["gbm"]


def test_an_input_the_table_lacks_is_named(spring: pd.DataFrame) -> None:
    model = Gbm(weather=("snow_depth",))

    with pytest.raises(
        DatasetError, match=r"gradient-boosting model needs .*'snow_depth__forecast_d2'"
    ):
        model.forecast(information_at(spring, date(2026, 3, 20)))


def test_the_l2_loss_gives_other_forecasts(long_history: pd.DataFrame) -> None:
    information = information_at(long_history, date(2025, 1, 8))

    median = SMALL.forecast(information)
    mean = replace(SMALL, loss="l2").forecast(information)

    assert np.isfinite(mean).all()
    assert not np.allclose(median, mean)


def test_the_quantile_loss_puts_low_quantiles_below_high_ones(long_history: pd.DataFrame) -> None:
    information = information_at(long_history, date(2025, 1, 8))

    low = replace(SMALL, loss="quantile", quantile=0.1).forecast(information)
    high = replace(SMALL, loss="quantile", quantile=0.9).forecast(information)

    assert (low < high).mean() > 0.9
    assert (high - low).mean() > 100  # the made-up prices have noise of 150 at each hour


def test_settings_that_cannot_work_are_refused() -> None:
    target: Any = "price"
    with pytest.raises(ValueError, match="target must be one of change, level; got 'price'"):
        Gbm(target=target)
    loss: Any = "huber"
    with pytest.raises(ValueError, match="loss must be one of l1, l2, quantile; got 'huber'"):
        Gbm(loss=loss)
    with pytest.raises(ValueError, match=r"quantile must be between 0 and 1; got 1\.5"):
        Gbm(loss="quantile", quantile=1.5)
    with pytest.raises(ValueError, match=f"window must be at least {MIN_DAYS} days; got 30"):
        Gbm(window=30)
