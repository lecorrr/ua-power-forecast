from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from helpers import poisoned_after_close

from ua_power_forecast.baselines import BASELINES
from ua_power_forecast.cutoff import information_at
from ua_power_forecast.errors import BacktestError
from ua_power_forecast.ranges import (
    QUANTILES,
    NaiveQuantile,
    calibrated,
    cap_aware_quantiles,
    family_models,
    quantile_name,
    warm_up_days,
)


def test_a_family_has_one_model_per_quantile() -> None:
    assert family_models("gbm") == {
        0.05: "gbm_q05",
        0.25: "gbm_q25",
        0.5: "gbm_q50",
        0.75: "gbm_q75",
        0.95: "gbm_q95",
    }
    assert quantile_name("naive", 0.05) == "naive_q05"


@pytest.mark.parametrize("quantile", [0.05, 0.5, 0.95])
def test_the_naive_range_is_the_naive_forecast_plus_a_quantile_of_its_errors(
    spring: pd.DataFrame, quantile: float
) -> None:
    day = date(2026, 4, 8)  # a Wednesday, so naive repeats the day before
    noon = spring.loc[spring["local_hour"] == 12].set_index("local_date")["price_uah"]
    naive = BASELINES["naive"]
    errors = [
        noon[past] - noon[naive.source_day(past)]
        for past in (day - timedelta(days=n) for n in range(56, 0, -1))
        if past in noon.index and naive.source_day(past) in noon.index
    ]

    forecast = NaiveQuantile("naive_q", quantile).forecast(information_at(spring, day))

    expected = noon[day - timedelta(days=1)] + np.quantile(errors, quantile)
    assert forecast[12] == pytest.approx(expected)


def test_too_few_past_errors_give_no_naive_range(spring: pd.DataFrame) -> None:
    forecast = NaiveQuantile("naive_q95", 0.95).forecast(information_at(spring, date(2026, 3, 20)))

    assert np.isnan(forecast).all()  # 19 days of history, fewer than half the 56-day window


def test_nothing_published_after_the_close_changes_the_naive_range(spring: pd.DataFrame) -> None:
    day = date(2026, 4, 8)
    model = NaiveQuantile("naive_q95", 0.95)

    clean = model.forecast(information_at(spring, day))
    dirty = model.forecast(information_at(poisoned_after_close(spring, day), day))

    np.testing.assert_array_equal(clean, dirty)


def quantile_results(raw: list[list[float]], probabilities: list[float]) -> pd.DataFrame:
    """Backtest results for one evening hour per row of `raw` (its five quantile forecasts),
    with a 15,000 cap, a floor of 10, and the classifier's probabilities."""
    rows = []
    for n, (quantiles, probability) in enumerate(zip(raw, probabilities, strict=True)):
        hour = {
            "local_date": date(2025, 8, 1),
            "hour_index": n,
            "local_hour": 17 + n,
            "hour_utc": pd.Timestamp("2025-08-01 14:00", tz="UTC") + pd.Timedelta(hours=n),
            "actual": 15000.0,
            "cap_max_uah": 15000.0,
            "cap_min_uah": 10.0,
        }
        for quantile, forecast in zip(QUANTILES, quantiles, strict=True):
            rows.append(hour | {"model": quantile_name("gbm", quantile), "forecast": forecast})
        rows.append(hour | {"model": "cap_gbm", "forecast": probability})
    return pd.DataFrame(rows)


def test_cap_aware_quantiles_keep_to_the_caps_take_the_cap_and_stay_in_order() -> None:
    results = quantile_results(
        raw=[
            [100.0, 50.0, 200.0, 300.0, 20000.0],  # crossed, and above the cap
            [1000.0, 2000.0, 3000.0, 4000.0, 5000.0],  # 30% at the cap: q75 and q95 take it
            [5.0, np.nan, 3000.0, 4000.0, 5000.0],  # below the floor; one quantile missing
        ],
        probabilities=[0.02, 0.3, 0.6],
    )

    aware = cap_aware_quantiles(results, "gbm", "cap_gbm")

    table = aware.pivot(index="hour_index", columns="model", values="forecast")
    names = [quantile_name("gbm", quantile) + "+cap" for quantile in QUANTILES]
    expected = [
        [50.0, 100.0, 200.0, 300.0, 15000.0],
        [1000.0, 2000.0, 3000.0, 15000.0, 15000.0],
        [10.0, np.nan, 15000.0, 15000.0, 15000.0],
    ]
    np.testing.assert_array_equal(table[names].to_numpy(), expected)


def test_cap_aware_quantiles_need_the_whole_family_and_the_classifier() -> None:
    results = quantile_results([[1.0, 2.0, 3.0, 4.0, 5.0]], [0.1])
    results = results.loc[results["model"] != "gbm_q75"]

    with pytest.raises(BacktestError, match="no forecasts from cap_lgbm, gbm_q75"):
        cap_aware_quantiles(results, "gbm", "cap_lgbm")


def noon_results(actuals: list[float], cap: float = 1000.0) -> pd.DataFrame:
    """One noon hour a day from 1 January 2025, with the same quantile forecasts each day:
    90, 95, 100, 105 and 110."""
    rows = []
    for n, actual in enumerate(actuals):
        hour = {
            "local_date": date(2025, 1, 1) + timedelta(days=n),
            "hour_index": 12,
            "local_hour": 12,
            "hour_utc": pd.Timestamp("2025-01-01 10:00", tz="UTC") + pd.Timedelta(days=n),
            "actual": actual,
            "cap_max_uah": cap,
            "cap_min_uah": 10.0,
        }
        for quantile, forecast in zip(QUANTILES, [90.0, 95.0, 100.0, 105.0, 110.0], strict=True):
            rows.append(hour | {"model": quantile_name("gbm", quantile), "forecast": forecast})
    return pd.DataFrame(rows)


def forecasts_on(rows: pd.DataFrame, day: date) -> dict[str, float]:
    """Each model's forecast on the day, by model name."""
    today = rows.loc[rows["local_date"] == day]
    return dict(zip(today["model"], today["forecast"], strict=True))


ALTERNATING = [100.0, 120.0] * 8  # 16 days: the ranges miss every other day by 10 or 15
CALIBRATED = [quantile_name("gbm", quantile) + "+cqr" for quantile in QUANTILES]


def test_calibration_widens_each_range_by_how_far_it_missed_before() -> None:
    rows = calibrated(noon_results(ALTERNATING), family_models("gbm"))

    # Day 15 has 14 earlier days, seven at 100 and seven at 120. The 90% range [90, 110] missed
    # 120 by 10 and held 100 with 10 to spare: misses -10 and 10, so it widens by 10. The 50%
    # range [95, 105] missed 120 by 15: misses -5 and 15, so it widens by 15.
    expected = [80.0, 80.0, 100.0, 120.0, 120.0]
    for day in (date(2025, 1, 15), date(2025, 1, 16)):
        assert [forecasts_on(rows, day)[name] for name in CALIBRATED] == expected
    # Day 14 has 13 earlier days, under half of the 28 the calibration looks back.
    assert np.isnan(list(forecasts_on(rows, date(2025, 1, 14)).values())).all()


def test_a_calibrated_range_never_sees_its_own_day() -> None:
    clean = calibrated(noon_results(ALTERNATING), family_models("gbm"))
    changed = calibrated(noon_results([*ALTERNATING[:14], 5000.0, 5000.0]), family_models("gbm"))

    assert forecasts_on(clean, date(2025, 1, 15)) == forecasts_on(changed, date(2025, 1, 15))
    assert forecasts_on(clean, date(2025, 1, 16)) != forecasts_on(changed, date(2025, 1, 16))


def test_calibrated_ranges_keep_to_the_caps() -> None:
    rows = calibrated(noon_results(ALTERNATING, cap=115.0), family_models("gbm"))

    day_15 = forecasts_on(rows, date(2025, 1, 15))
    assert (day_15["gbm_q75+cqr"], day_15["gbm_q95+cqr"]) == (115.0, 115.0)


def test_calibration_needs_the_whole_family() -> None:
    results = noon_results(ALTERNATING)

    with pytest.raises(BacktestError, match="no forecasts from gbm_q25"):
        calibrated(results.loc[results["model"] != "gbm_q25"], family_models("gbm"))


def test_the_warm_up_is_the_days_just_before_that_the_table_has() -> None:
    available = {date(2025, 1, day) for day in (1, 2, 4, 5, 6)}

    assert warm_up_days(date(2025, 1, 6), available, window=4) == [
        date(2025, 1, 2),
        date(2025, 1, 4),
        date(2025, 1, 5),
    ]
