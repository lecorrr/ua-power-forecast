from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from helpers import poisoned_after_close, with_cap_hits

from ua_power_forecast.backtest import run_backtest
from ua_power_forecast.cap_hits import (
    AT_CAP_WITHIN_UAH,
    CapBaseRate,
    CapGbm,
    at_cap,
    cap_aware,
    cap_events,
    cap_rows,
)
from ua_power_forecast.cutoff import information_at
from ua_power_forecast.errors import BacktestError
from ua_power_forecast.evaluation import brier_diebold_mariano, probability_summary
from ua_power_forecast.features import MIN_DAYS

# Fewer rounds than the defaults to keep the tests quick; the code path is the same. The
# synthetic table has temperature as its only weather variable.
SMALL = CapGbm(rounds=100, weather=("temperature_2m",))
FORTNIGHT = [date(2025, 1, 6) + timedelta(days=n) for n in range(14)]


def at_cap_by_hand(frame: pd.DataFrame) -> np.ndarray:
    return (frame["price_uah"] >= frame["cap_max_uah"] - AT_CAP_WITHIN_UAH).to_numpy(dtype=float)


def test_a_price_within_a_hryvnia_of_its_cap_is_at_the_cap() -> None:
    prices = np.array([15000.0, 14999.5, 14998.0, 15200.0, np.nan, 9000.0])
    caps = np.array([15000.0, 15000.0, 15000.0, 15000.0, 15000.0, np.nan])

    np.testing.assert_array_equal(at_cap(prices, caps), [1.0, 1.0, 0.0, 1.0, np.nan, np.nan])


def test_the_base_rate_is_the_smoothed_share_of_recent_days_at_the_cap(
    capped_history: pd.DataFrame,
) -> None:
    day = date(2025, 1, 8)
    dates = capped_history["local_date"]
    recent = capped_history.loc[(dates >= day - timedelta(days=28)) & (dates < day)]

    forecast = CapBaseRate().forecast(information_at(capped_history, day))

    hits = pd.Series(at_cap_by_hand(recent)).groupby(recent["local_hour"].to_numpy())
    np.testing.assert_allclose(forecast, (hits.sum() + 0.5) / (hits.count() + 1))
    assert forecast[19] > forecast[3] + 0.25  # weekday evenings are planted at the cap


def test_the_cap_inputs_of_a_day_describe_that_day(capped_history: pd.DataFrame) -> None:
    # The caps changed on 1 June 2024 (17:00-23:00 from 7,500 to 9,000): the day before's
    # hours must be judged by the day before's caps.
    day = date(2024, 6, 1)

    rows = cap_rows(information_at(capped_history, day), ("temperature_2m",), ("hu",))

    today = rows.loc[rows.index.get_level_values("local_date") == day]
    dates = capped_history["local_date"]
    yesterday = capped_history.loc[dates == day - timedelta(days=1)]
    week_ago = capped_history.loc[dates == day - timedelta(days=7)]
    np.testing.assert_array_equal(today["at_cap_d1"], at_cap_by_hand(yesterday))
    np.testing.assert_array_equal(today["at_cap_d7"], at_cap_by_hand(week_ago))
    np.testing.assert_allclose(today["at_cap_share_d1"], at_cap_by_hand(yesterday).mean())
    np.testing.assert_allclose(
        today["headroom_d1"], today["cap_max"] - yesterday["price_uah"].to_numpy()
    )


def test_the_classifier_learns_what_the_base_rate_cannot(capped_history: pd.DataFrame) -> None:
    results = run_backtest(capped_history, [CapBaseRate(), SMALL], FORTNIGHT)

    events = cap_events(results, ["cap_base_rate", "cap_gbm"])
    scores = probability_summary(events, ["cap_base_rate", "cap_gbm"], baseline="cap_base_rate")
    assert scores["bss"]["cap_gbm"] > 0.1
    assert scores["log_loss"]["cap_gbm"] < scores["log_loss"]["cap_base_rate"]
    assert brier_diebold_mariano(events, "cap_base_rate", "cap_gbm") < 0.05


@pytest.mark.parametrize("model", [CapBaseRate(), SMALL], ids=["base_rate", "classifier"])
def test_nothing_published_after_the_close_changes_a_probability(
    capped_history: pd.DataFrame, model: CapBaseRate | CapGbm
) -> None:
    day = date(2025, 1, 8)

    clean = model.forecast(information_at(capped_history, day))
    dirty = model.forecast(information_at(poisoned_after_close(capped_history, day), day))

    np.testing.assert_array_equal(clean, dirty)


def test_with_no_hour_at_the_cap_the_classifier_gives_the_smoothed_share(
    long_history: pd.DataFrame,
) -> None:
    never = with_cap_hits(long_history, evening=0.0, elsewhere=0.0)

    forecast = SMALL.forecast(information_at(never, date(2025, 3, 3)))

    np.testing.assert_allclose(forecast, 0.5 / (364 + 1))  # no hit in 364 days, for every hour


@pytest.mark.parametrize(("day", "hours"), [(date(2024, 10, 27), 25), (date(2025, 3, 30), 23)])
def test_a_clock_change_day_gets_one_probability_per_hour(
    capped_history: pd.DataFrame, day: date, hours: int
) -> None:
    information = information_at(capped_history, day)

    for model in (CapBaseRate(), SMALL):
        probability = model.forecast(information)
        assert probability.shape == (hours,)
        assert ((probability > 0) & (probability < 1)).all()


def test_too_little_history_gives_empty_probabilities(spring: pd.DataFrame) -> None:
    assert np.isnan(SMALL.forecast(information_at(spring, date(2026, 4, 5)))).all()
    assert np.isnan(CapBaseRate().forecast(information_at(spring, date(2026, 3, 1)))).all()


def test_a_window_too_short_to_learn_from_is_refused() -> None:
    with pytest.raises(ValueError, match=f"window must be at least {MIN_DAYS} days; got 30"):
        CapGbm(window=30)


def evening_results(forecasts: list[float], probabilities: list[float]) -> pd.DataFrame:
    """Backtest results for six evening hours of 1 August 2025: one price model and the
    classifier, with a 15,000 cap and a floor of 10 except in the fifth hour."""
    hours = pd.DataFrame(
        {
            "local_date": date(2025, 8, 1),
            "hour_index": range(6),
            "local_hour": range(17, 23),
            "hour_utc": pd.date_range("2025-08-01 14:00", periods=6, freq="h", tz="UTC"),
            "actual": 15000.0,
            "cap_max_uah": 15000.0,
            "cap_min_uah": [10.0, 10.0, 10.0, 10.0, np.nan, 10.0],
        }
    )
    return pd.concat(
        [
            hours.assign(model="gbm", forecast=forecasts),
            hours.assign(model="cap_gbm", forecast=probabilities),
        ],
        ignore_index=True,
    )


def test_cap_aware_forecasts_keep_to_the_caps_and_take_the_cap_when_likely() -> None:
    results = evening_results(
        forecasts=[16000.0, 5.0, 9000.0, 9000.0, -50.0, np.nan],
        probabilities=[0.2, 0.1, 0.5, np.nan, 0.3, 0.9],
    )

    aware = cap_aware(results, ["gbm"], "cap_gbm")

    assert set(aware["model"]) == {"gbm+cap"}
    # above the cap; below the floor; even odds; no probability; no floor; no forecast
    expected = [15000.0, 10.0, 15000.0, 9000.0, -50.0, np.nan]
    np.testing.assert_array_equal(aware["forecast"], expected)


def test_cap_aware_forecasts_need_the_model_and_the_classifier() -> None:
    results = evening_results([9000.0] * 6, [0.5] * 6)

    with pytest.raises(BacktestError, match="no forecasts from cap_lgbm, lear"):
        cap_aware(results, ["lear", "gbm"], "cap_lgbm")
