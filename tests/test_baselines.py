from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from ua_power_forecast.baselines import BASELINES, clock_hour_prices
from ua_power_forecast.cutoff import information_at


def prices_on(dataset: pd.DataFrame, day: date) -> pd.Series:
    return dataset.loc[dataset["local_date"] == day].set_index("hour_index")["price_uah"]


def forecast(dataset: pd.DataFrame, model: str, day: date) -> pd.Series:
    information = information_at(dataset, day)
    values = BASELINES[model].forecast(information)
    return pd.Series(values, index=information.target["local_hour"].to_numpy())


def test_naive_d1_repeats_the_day_before_hour_by_hour(spring: pd.DataFrame) -> None:
    day = date(2026, 3, 20)

    expected = prices_on(spring, day - timedelta(days=1)).to_numpy()
    np.testing.assert_allclose(forecast(spring, "naive_d1", day).to_numpy(), expected)


@pytest.mark.parametrize(
    ("day", "days_back"),
    [
        (date(2026, 3, 16), 7),  # Monday
        (date(2026, 3, 17), 1),  # Tuesday
        (date(2026, 3, 20), 1),  # Friday
        (date(2026, 3, 21), 7),  # Saturday
        (date(2026, 3, 22), 7),  # Sunday
    ],
)
def test_naive_takes_a_week_earlier_for_mondays_and_weekends(
    spring: pd.DataFrame, day: date, days_back: int
) -> None:
    expected = prices_on(spring, day - timedelta(days=days_back)).to_numpy()
    np.testing.assert_allclose(forecast(spring, "naive", day).to_numpy(), expected)


def test_naive_d7_always_takes_the_same_weekday_a_week_earlier(spring: pd.DataFrame) -> None:
    day = date(2026, 3, 18)

    expected = prices_on(spring, day - timedelta(days=7)).to_numpy()
    np.testing.assert_allclose(forecast(spring, "naive_d7", day).to_numpy(), expected)


def test_the_hour_a_spring_day_skipped_is_the_mean_of_its_neighbours(spring: pd.DataFrame) -> None:
    skipped = spring.loc[spring["local_date"] == date(2026, 3, 29)].set_index("local_hour")
    assert 3 not in skipped.index

    result = forecast(spring, "naive_d1", date(2026, 3, 30))

    prices = skipped["price_uah"]
    assert result[3] == pytest.approx((float(prices[2]) + float(prices[4])) / 2)


def test_the_repeated_autumn_hour_is_forecast_twice(autumn: pd.DataFrame) -> None:
    source = prices_on(autumn, date(2026, 10, 24)).to_numpy()

    result = forecast(autumn, "naive_d1", date(2026, 10, 25))

    assert len(result) == 25
    assert result.loc[3].tolist() == [source[3], source[3]]


def test_a_repeated_hour_of_the_source_day_is_averaged(autumn: pd.DataFrame) -> None:
    repeated = autumn.loc[autumn["local_date"] == date(2026, 10, 25)]
    twice = repeated.loc[repeated["local_hour"] == 3, "price_uah"]
    assert len(twice) == 2

    result = forecast(autumn, "naive_d1", date(2026, 10, 26))

    assert result[3] == pytest.approx(twice.mean())


def test_a_day_missing_from_the_history_gives_empty_forecasts(spring: pd.DataFrame) -> None:
    assert forecast(spring, "naive_d7", date(2026, 3, 3)).isna().all()


def test_a_missing_price_stays_missing_rather_than_being_filled(spring: pd.DataFrame) -> None:
    gap = spring.copy()
    gap.loc[(gap["local_date"] == date(2026, 3, 19)) & (gap["local_hour"] == 18), "price_uah"] = (
        np.nan
    )

    prices = clock_hour_prices(gap, date(2026, 3, 19))

    assert np.isnan(prices[18])
    assert prices.drop(18).notna().all()
