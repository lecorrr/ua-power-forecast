from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from ua_power_forecast.errors import BacktestError
from ua_power_forecast.evaluation import diebold_mariano, summary


def results(
    actual: list[float], forecasts: dict[str, list[float]], per_day: int = 4
) -> pd.DataFrame:
    """Backtest results in the long shape run_backtest returns, `per_day` hours a day."""
    hours = len(actual)
    frame = pd.DataFrame(
        {
            "local_date": [date(2025, 1, 1) + timedelta(days=n // per_day) for n in range(hours)],
            "hour_index": [n % per_day for n in range(hours)],
            "local_hour": [n % per_day for n in range(hours)],
            "hour_utc": pd.date_range("2025-01-01", periods=hours, freq="h", tz="UTC"),
            "actual": actual,
        }
    )
    return pd.concat(
        [frame.assign(model=model, forecast=values) for model, values in forecasts.items()],
        ignore_index=True,
    )


def test_the_scores_match_a_hand_calculation() -> None:
    table = summary(
        results(
            [100.0, 200.0, 300.0, 400.0],
            {"model": [110.0, 190.0, 330.0, 400.0], "naive": [100.0, 100.0, 100.0, 100.0]},
        ),
        ["naive", "model"],
        baseline="naive",
    )

    assert table.loc["model", "hours"] == 4
    assert table.loc["model", "mae"] == pytest.approx(12.5)
    assert table.loc["model", "rmse"] == pytest.approx(math.sqrt(275))
    assert table.loc["model", "smape"] == pytest.approx(100 * (20 / 210 + 20 / 390 + 60 / 630) / 4)
    assert table.loc["model", "rmae"] == pytest.approx(12.5 / 150)
    assert table.loc["naive", "rmae"] == pytest.approx(1.0)


def test_models_are_scored_on_the_hours_all_of_them_cover() -> None:
    table = summary(
        results(
            [100.0, 200.0, 300.0, 400.0],
            {"model": [110.0, 190.0, 330.0, 400.0], "naive": [100.0, np.nan, 100.0, 100.0]},
        ),
        ["naive", "model"],
        baseline="naive",
    )

    assert table["hours"].tolist() == [3, 3]
    assert table.loc["model", "mae"] == pytest.approx((10 + 30 + 0) / 3)


def test_scores_need_at_least_one_hour_with_a_price() -> None:
    frame = results([np.nan, np.nan], {"naive": [1.0, 2.0]})

    with pytest.raises(BacktestError, match="no hour has a price and a forecast"):
        summary(frame, ["naive"], baseline="naive")


def test_a_model_missing_from_the_results_is_named() -> None:
    with pytest.raises(BacktestError, match="no forecasts from lear"):
        summary(results([1.0], {"naive": [1.0]}), ["lear"], baseline="naive")


def noisy_errors(days: int, mean: float, seed: int) -> list[float]:
    return list(np.random.default_rng(seed).normal(mean, 5.0, days * 4))


def test_identical_forecasts_give_no_evidence_either_way() -> None:
    same = noisy_errors(10, 50.0, seed=1)
    frame = results([0.0] * 40, {"a": same, "b": same})

    assert diebold_mariano(frame, "a", "b") == pytest.approx(0.5)


def test_a_model_better_every_day_is_significantly_better() -> None:
    frame = results(
        [0.0] * 80, {"a": noisy_errors(20, 50.0, seed=1), "b": noisy_errors(20, 20.0, seed=2)}
    )

    assert diebold_mariano(frame, "a", "b") < 0.001
    assert diebold_mariano(frame, "b", "a") > 0.999


def test_a_constant_advantage_is_certain() -> None:
    frame = results([0.0] * 8, {"a": [10.0] * 8, "b": [5.0] * 8})

    assert diebold_mariano(frame, "a", "b") == 0.0
    assert diebold_mariano(frame, "b", "a") == 1.0


def test_the_significance_test_needs_two_days() -> None:
    with pytest.raises(BacktestError, match="at least two days"):
        diebold_mariano(results([0.0] * 4, {"a": [1.0] * 4, "b": [2.0] * 4}), "a", "b")
