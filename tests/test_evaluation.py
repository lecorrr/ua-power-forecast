from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from ua_power_forecast.errors import BacktestError
from ua_power_forecast.evaluation import (
    brier_diebold_mariano,
    diebold_mariano,
    probability_summary,
    reliability,
    summary,
)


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


def events(outcomes: list[int], probabilities: dict[str, list[float]]) -> pd.DataFrame:
    """Hours with an outcome and probabilities, in the shape cap_events returns, two a day."""
    days = [date(2025, 1, 1) + timedelta(days=n // 2) for n in range(len(outcomes))]
    return pd.DataFrame({"local_date": days, "event": outcomes, **probabilities})


def test_probabilities_are_scored_by_hand() -> None:
    table = probability_summary(
        events([1, 0, 1, 0], {"model": [0.9, 0.2, 0.6, 0.0], "base": [0.5] * 4}),
        ["base", "model"],
        baseline="base",
    )

    assert table.loc["model", "hours"] == 4
    assert table.loc["model", "events"] == 2
    assert table.loc["model", "brier"] == pytest.approx((0.01 + 0.04 + 0.16 + 0.0) / 4)
    assert table.loc["model", "bss"] == pytest.approx(1 - 0.0525 / 0.25)
    log_loss = -(math.log(0.9) + math.log(0.8) + math.log(0.6) + math.log(1 - 1e-6)) / 4
    assert table.loc["model", "log_loss"] == pytest.approx(log_loss)
    assert table.loc["base", "log_loss"] == pytest.approx(math.log(2))
    assert table.loc["base", "bss"] == 0.0


def test_a_probability_outside_0_and_1_is_refused() -> None:
    frame = events([1, 0], {"model": [1.2, 0.0], "base": [0.5, 0.5]})

    with pytest.raises(BacktestError, match="model gave probabilities outside 0 to 1"):
        probability_summary(frame, ["model"], baseline="base")


def test_probabilities_without_hours_to_score_are_refused() -> None:
    with pytest.raises(BacktestError, match="no hour has an outcome and a probability"):
        probability_summary(events([], {"model": [], "base": []}), ["model"], baseline="base")


def test_reliability_groups_the_hours_by_their_probability() -> None:
    frame = events([0, 1, 1, 0, 1, 1], {"model": [0.05, 0.07, 1.0, 0.55, 0.95, 0.99]})

    table = reliability(frame, "model")

    expected = pd.DataFrame(
        {
            "low": [0.0, 0.5, 0.9],
            "high": [0.1, 0.6, 1.0],
            "hours": [2, 1, 3],
            "forecast": [0.06, 0.55, (1.0 + 0.95 + 0.99) / 3],
            "observed": [0.5, 0.0, 1.0],
        }
    )
    pd.testing.assert_frame_equal(table, expected)


def test_the_brier_test_tells_better_probabilities_from_chance() -> None:
    frame = events(
        [1, 0] * 6,
        {
            "sharp": [0.9, 0.1] * 6,
            "vague": [0.6, 0.4, 0.7, 0.3, 0.5, 0.5, 0.6, 0.45, 0.65, 0.35, 0.55, 0.4],
        },
    )

    assert brier_diebold_mariano(frame, "vague", "sharp") < 0.01
    assert brier_diebold_mariano(frame, "sharp", "vague") > 0.99
    assert brier_diebold_mariano(frame, "sharp", "sharp") == 0.5
