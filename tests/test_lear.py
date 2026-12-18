from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from helpers import poisoned_after_close

from ua_power_forecast.backtest import run_backtest
from ua_power_forecast.baselines import BASELINES
from ua_power_forecast.cutoff import information_at
from ua_power_forecast.errors import DatasetError
from ua_power_forecast.evaluation import summary
from ua_power_forecast.lear import InvariantScaler, Lear, lear_inputs

# The synthetic table has one weather variable, temperature, and Hungary as its neighbour.
# A 200-day window fits on it: LARS with the AIC needs more complete days than LEAR's 175 inputs.
SMALL = Lear(windows=(200,), weather=("temperature_2m",))


def test_the_scaler_round_trips_and_copes_with_a_zero_mad() -> None:
    values = np.column_stack(
        [
            np.linspace(-500.0, 9000.0, 9),
            [9000.0] * 6 + [15000.0] * 3,  # a cap that changed once: more than half equal
            [7.0] * 9,  # constant
        ]
    )

    scaler = InvariantScaler.fit(values)

    np.testing.assert_allclose(scaler.inverse(scaler.transform(values)), values)
    assert scaler.scale[1] == pytest.approx(values[:, 1].std())
    assert scaler.scale[2] == 1.0
    assert np.all(scaler.transform(values)[:, 2] == 0.0)


def test_the_inputs_of_a_day_describe_that_day(spring: pd.DataFrame) -> None:
    day = date(2026, 3, 20)  # a Friday
    information = information_at(spring, day)

    inputs, prices = lear_inputs(information, ("temperature_2m",), ("hu",))

    row = inputs.loc[day]
    by_hour = spring.set_index(["local_date", "local_hour"])
    assert row["price_d1_h05"] == by_hour.loc[(day - timedelta(days=1), 5), "price_uah"]
    assert row["price_d7_h18"] == by_hour.loc[(day - timedelta(days=7), 18), "price_uah"]
    assert row["hu_d1_h00"] == by_hour.loc[(day - timedelta(days=1), 0), "price_eur_hu"]
    assert row["temperature_2m_d0_h12"] == by_hour.loc[(day, 12), "temperature_2m__forecast_d2"]
    assert row["cap_max_d0_h19"] == by_hour.loc[(day, 19), "cap_max_uah"]
    assert [row[f"weekday_{n}"] for n in range(1, 7)] == [0, 0, 0, 1, 0, 0]
    assert inputs.shape[1] == 4 * 24 + 24 + 24 + 24 + 1 + 6
    assert prices.index.max() == day - timedelta(days=1)


def test_lear_learns_what_the_naive_forecast_cannot(long_history: pd.DataFrame) -> None:
    days = [date(2025, 1, 6) + timedelta(days=n) for n in range(7)]

    results = run_backtest(long_history, [BASELINES["naive"], SMALL], days)

    scores = summary(results, ["naive", "lear"], baseline="naive")
    assert (scores.loc[["lear"], "rmae"] < 0.9).all()


def test_nothing_published_after_the_close_changes_a_lear_forecast(
    long_history: pd.DataFrame,
) -> None:
    day = date(2025, 1, 8)

    clean = SMALL.forecast(information_at(long_history, day))
    dirty = SMALL.forecast(information_at(poisoned_after_close(long_history, day), day))

    np.testing.assert_array_equal(clean, dirty)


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


def test_too_little_history_gives_empty_forecasts(spring: pd.DataFrame) -> None:
    forecast = SMALL.forecast(information_at(spring, date(2026, 4, 5)))

    assert np.isnan(forecast).all()


def test_an_input_the_table_lacks_is_named(spring: pd.DataFrame) -> None:
    model = Lear(weather=("snow_depth",))

    with pytest.raises(DatasetError, match="'snow_depth__forecast_d2'"):
        model.forecast(information_at(spring, date(2026, 3, 20)))
