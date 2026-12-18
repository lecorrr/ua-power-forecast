from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from ua_power_forecast.cutoff import PUBLICATION_DELAY, auction_close, information_at
from ua_power_forecast.errors import DatasetError

PUBLISHED_FOR_ITS_OWN_DAY = ("price", "price_uah", "price_eur", "eur_uah", "price_eur_hu")


@pytest.mark.parametrize(
    ("day", "close"),
    [
        (date(2026, 1, 15), "2026-01-14T10:00Z"),  # winter time, UTC+2
        (date(2026, 7, 15), "2026-07-14T09:00Z"),  # summer time, UTC+3
        (date(2026, 3, 29), "2026-03-28T10:00Z"),  # the clocks change on the delivery day
        (date(2026, 3, 30), "2026-03-29T09:00Z"),  # ...and on the day of the auction
    ],
)
def test_the_auction_closes_at_noon_kyiv_time_the_day_before(day: date, close: str) -> None:
    assert auction_close(day) == pd.Timestamp(close)


def test_the_day_itself_shows_only_what_is_known_in_advance(spring: pd.DataFrame) -> None:
    target = information_at(spring, date(2026, 3, 20)).target

    assert not set(PUBLISHED_FOR_ITS_OWN_DAY) & set(target.columns)
    assert "currency" not in target.columns
    assert "temperature_2m__actual" not in target.columns
    assert {"is_day_off", "cap_max_uah", "temperature_2m__forecast_d2"} <= set(target.columns)
    assert target["temperature_2m__forecast_d2"].notna().all()


def test_forecasts_made_one_day_ahead_are_kept_for_the_early_hours_only(
    spring: pd.DataFrame,
) -> None:
    target = information_at(spring, date(2026, 3, 20)).target

    one_day_ahead = target.set_index("local_hour")["temperature_2m__forecast_d1"]
    assert one_day_ahead.loc[:6].notna().all()
    assert one_day_ahead.loc[7:].isna().all()


def test_the_history_ends_the_day_before_without_last_weeks_actual_weather(
    spring: pd.DataFrame,
) -> None:
    day = date(2026, 3, 20)
    information = information_at(spring, day)
    history = information.history.set_index("hour_utc")
    edge = information.close - pd.Timedelta(days=7)

    assert information.history["local_date"].max() == day - timedelta(days=1)
    assert history["price_uah"].notna().all()
    assert history.loc[:edge, "temperature_2m__actual"].notna().all()
    assert history.loc[edge + pd.Timedelta(hours=1) :, "temperature_2m__actual"].isna().all()


@pytest.mark.parametrize("day", [date(2026, 3, 20), date(2026, 3, 29), date(2026, 3, 30)])
def test_nothing_published_after_the_close_reaches_a_forecast(
    spring: pd.DataFrame, day: date
) -> None:
    """Values that only became public after the close are replaced with nonsense: what a forecast
    for `day` can see must not change."""
    close = auction_close(day)
    poisoned = spring.copy()
    own_day_or_later = poisoned["local_date"] >= day
    for column in PUBLISHED_FOR_ITS_OWN_DAY:
        poisoned.loc[own_day_or_later, column] = 1e9
    poisoned.loc[own_day_or_later, "currency"] = "XXX"
    recent = poisoned["hour_utc"] > close - pd.Timedelta(days=7)
    poisoned.loc[recent, "temperature_2m__actual"] = 1e9
    for lead in (1, 2):
        made = poisoned["hour_utc"] - pd.Timedelta(days=lead)
        poisoned.loc[made + PUBLICATION_DELAY > close, f"temperature_2m__forecast_d{lead}"] = 1e9

    clean, dirty = information_at(spring, day), information_at(poisoned, day)

    pd.testing.assert_frame_equal(clean.history, dirty.history)
    pd.testing.assert_frame_equal(clean.target, dirty.target)


def test_a_delivery_day_has_as_many_hours_as_its_clock(spring: pd.DataFrame) -> None:
    assert len(information_at(spring, date(2026, 3, 29)).target) == 23
    assert len(information_at(spring, date(2026, 3, 30)).target) == 24


def test_a_column_without_a_rule_is_refused(spring: pd.DataFrame) -> None:
    with pytest.raises(DatasetError, match="'solar_output'"):
        information_at(spring.assign(solar_output=1.0), date(2026, 3, 20))


def test_a_day_missing_from_the_table_is_refused(spring: pd.DataFrame) -> None:
    with pytest.raises(DatasetError, match="no hours on 2026-05-01"):
        information_at(spring, date(2026, 5, 1))
