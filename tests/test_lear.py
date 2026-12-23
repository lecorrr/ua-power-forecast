from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from helpers import poisoned_after_close
from sklearn.linear_model import lars_path

from ua_power_forecast import lear
from ua_power_forecast.backtest import run_backtest
from ua_power_forecast.baselines import BASELINES
from ua_power_forecast.cutoff import information_at
from ua_power_forecast.errors import DatasetError
from ua_power_forecast.evaluation import summary
from ua_power_forecast.features import InvariantScaler
from ua_power_forecast.lear import Lear, distinct, fit_lasso_aic, lear_inputs

# The synthetic table has one weather variable, temperature, and Hungary as its neighbour.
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


def test_the_penalty_is_the_one_the_papers_code_chose() -> None:
    # Nearly as many inputs as days, as in the real archive's first months.
    rng = np.random.default_rng(3)
    x = rng.normal(size=(80, 60))
    y = x[:, :3] @ np.array([2.0, -1.0, 0.5]) + rng.normal(size=80)

    model = fit_lasso_aic(x, y)

    # scikit-learn before 1.0.2, which the paper's code (epftoolbox) ran on: the AIC with the
    # variance of the target standing in for the noise.
    centred_x, centred_y = x - x.mean(axis=0), y - y.mean()
    alphas, _, coefs = lars_path(centred_x, centred_y, method="lasso", max_iter=2500)
    mse = ((centred_y[:, None] - centred_x @ coefs) ** 2).mean(axis=0)
    df = (np.abs(coefs) > np.finfo(float).eps).sum(axis=0)
    criterion = len(y) * mse / (np.var(y) + np.finfo(np.float64).eps) + 2 * df
    assert model.alpha_ == pytest.approx(alphas[np.argmin(criterion)])


def test_an_input_that_repeats_an_earlier_one_is_not_distinct() -> None:
    rng = np.random.default_rng(3)
    first, second = rng.standard_normal((2, 50))
    columns = [first, 3 * first - 40, second, -second, first + 1e-3 * second]

    assert distinct(np.column_stack(columns)).tolist() == [True, False, True, False, True]
    assert distinct(first[:, None]).tolist() == [True]


def test_the_fit_without_repeats_is_a_lasso_on_all_the_inputs() -> None:
    # A cap that rose after 20 days is an input six times, once for every hour of its band. Given
    # all six, scikit-learn's LARS returns coefficients that are no LASSO solution here: the
    # conditions below miss by 0.064.
    rng = np.random.default_rng(157)
    days = 60
    raised = (np.arange(days) >= 20).astype(float)
    others = rng.standard_normal((days, 6)) + 0.6 * rng.standard_normal((days, 1))
    x = np.column_stack([others, *[raised] * 6])
    matters = rng.standard_normal(6) * (rng.random(6) < 0.5)
    y = others @ matters + 0.5 * raised + rng.standard_normal(days)

    kept = distinct(x)
    model = fit_lasso_aic(x[:, kept], y)

    assert kept.tolist() == [True] * 7 + [False] * 5
    residual = y - (x[:, kept] @ model.coef_ + model.intercept_)
    pull = (x - x.mean(axis=0)).T @ residual / days  # no input pulls harder than the penalty,
    assert np.abs(pull).max() <= model.alpha_ + 1e-9
    chosen = model.coef_ != 0  # and those in the model exactly as hard
    np.testing.assert_allclose(np.abs(pull[kept][chosen]), model.alpha_, atol=1e-9)


def test_lear_gives_the_solver_no_input_twice(
    long_history: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    evening = long_history["local_hour"].between(17, 22)
    raised = evening & (long_history["local_date"] >= date(2024, 11, 1))
    caps = long_history["cap_max_uah"].mask(raised, 15000.0)
    given = []

    def spy(x: np.ndarray, y: np.ndarray) -> object:
        given.append(x)
        return fit_lasso_aic(x, y)

    monkeypatch.setattr(lear, "fit_lasso_aic", spy)
    SMALL.forecast(information_at(long_history.assign(cap_max_uah=caps), date(2025, 1, 8)))

    assert len(given) == 24
    for x in given:
        assert np.abs(np.triu(np.corrcoef(x, rowvar=False), k=1)).max() < 1 - 1e-6


def test_a_constant_price_is_forecast_as_that_price() -> None:
    x = np.random.default_rng(4).normal(size=(60, 5))

    model = fit_lasso_aic(x, np.full(60, 2.5))

    assert model.predict(x[:3]) == pytest.approx([2.5, 2.5, 2.5])  # type: ignore[no-untyped-call]  # scikit-learn is untyped


def test_a_window_with_fewer_days_than_inputs_is_fitted(long_history: pd.DataFrame) -> None:
    short = Lear(windows=(100,), weather=("temperature_2m",))  # 100 days, 175 inputs

    forecast = short.forecast(information_at(long_history, date(2025, 1, 8)))

    assert np.isfinite(forecast).all()
