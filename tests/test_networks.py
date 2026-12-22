"""The neural networks: the inputs they are given, which needs no PyTorch, and how they learn."""

from __future__ import annotations

import sys
from dataclasses import replace
from datetime import date, timedelta
from statistics import NormalDist
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from helpers import poisoned_after_close

from ua_power_forecast import networks
from ua_power_forecast.backtest import run_backtest
from ua_power_forecast.baselines import BASELINES
from ua_power_forecast.cap_hits import cap_rows
from ua_power_forecast.cutoff import information_at
from ua_power_forecast.errors import ConfigError, ForecastError
from ua_power_forecast.evaluation import summary
from ua_power_forecast.features import MIN_DAYS
from ua_power_forecast.networks import (
    DayNetwork,
    HourNetwork,
    Plan,
    RangeNetwork,
    day_inputs,
    hour_inputs,
)
from ua_power_forecast.ranges import QUANTILES

# One small network instead of three, to keep the tests quick; the code path is the same.
QUICK = Plan(passes=20, learning_rate=1e-2, networks=1)
NETWORKS: dict[str, DayNetwork | HourNetwork] = {
    "dnn": DayNetwork(hidden=(64,), plan=QUICK),
    "mlp": HourNetwork(hidden=(16, 16), plan=QUICK),
    "gru": HourNetwork(name="gru", recurrent=8, hidden=(8,), plan=QUICK),
}
each_network = pytest.mark.parametrize("model", NETWORKS.values(), ids=NETWORKS)
WEEK = [date(2025, 1, 6) + timedelta(days=n) for n in range(7)]


# -- the inputs -------------------------------------------------------------------------------

OTHERS = ("hu_d1", "temperature_2m")
FRIDAY = date(2026, 3, 20)


@pytest.fixture
def rows(spring: pd.DataFrame) -> pd.DataFrame:
    """19 days to learn from and the Friday to forecast, one row per clock hour."""
    return cap_rows(information_at(spring, FRIDAY), ("temperature_2m",), ("hu",))


def by_hand(value: float, known: pd.Series, median: float | None = None) -> float:
    """`value` minus the median of what is known, over its median absolute deviation, in asinh."""
    known = known.dropna()
    spread = 1.4826 * float((known - known.median()).abs().median())
    middle = float(known.median()) if median is None else median
    return float(np.arcsinh((value - middle) / spread))


def test_an_hours_inputs_describe_that_hour(rows: pd.DataFrame) -> None:
    inputs = hour_inputs(rows, OTHERS)

    assert inputs.shape == (20, 24, 26)
    before, six_pm = rows.iloc[:-24], rows.iloc[18 - 24]
    prices = ["price_d1", "price_d2", "price_d3", "price_d7"]
    prices += ["price_d1_mean", "price_d1_min", "price_d1_max", "cap_max"]
    expected = [by_hand(six_pm[name], before["price"]) for name in prices]
    expected += [by_hand(six_pm["headroom_d1"], before["price"], median=0.0)]
    expected += [0, 0, 0, 0]  # not at the cap the day or the week before, and not a holiday
    expected += [by_hand(six_pm[name], before[name]) for name in OTHERS]
    expected += [-1, 0, 0, -1]  # the sine and cosine of 270 degrees and of 540
    expected += [0, 0, 0, 0, 1, 0, 0]
    np.testing.assert_allclose(inputs[-1, 18], expected, atol=1e-12)


def test_a_missing_input_counts_as_its_median(rows: pd.DataFrame) -> None:
    rows.loc[(FRIDAY, 18), "hu_d1"] = np.nan
    rows["temperature_2m"] = np.nan  # as before a forecast archive begins

    inputs = hour_inputs(rows, OTHERS)

    assert inputs[-1, 18, 13] == 0
    assert (inputs[:, :, 14] == 0).all()


def test_the_day_to_forecast_does_not_set_the_scales(rows: pd.DataFrame) -> None:
    louder = rows.copy()
    louder.loc[FRIDAY, ["price_d1", *OTHERS]] = louder.loc[FRIDAY, ["price_d1", *OTHERS]] * 100

    np.testing.assert_array_equal(hour_inputs(louder, OTHERS)[:-1], hour_inputs(rows, OTHERS)[:-1])


def test_the_day_networks_inputs_are_scaled_and_a_constant_one_is_left_out() -> None:
    table = pd.DataFrame(
        {
            "price_d1_h00": [1.0, 2.0, 3.0, 4.0, 50.0],
            "cap_max_d0_h00": [9000.0, 9000.0, 9000.0, 9000.0, 15000.0],
            "is_holiday": [0.0, 1.0, 0.0, 0.0, 1.0],
            "hu_d1_h00": [5.0, np.nan, 7.0, 9.0, np.nan],
        }
    )

    inputs = day_inputs(table)

    price, hungary = table["price_d1_h00"][:4], table["hu_d1_h00"][:4]
    expected = {
        "price": [by_hand(value, price) for value in table["price_d1_h00"]],
        "holiday": [0, 1, 0, 0, 1],
        "hungary": [by_hand(5, hungary), 0, by_hand(7, hungary), by_hand(9, hungary), 0],
    }
    np.testing.assert_allclose(inputs, pd.DataFrame(expected))


class LastChangeAgain:
    """Stands in for `training`: forecasts the last of the targets it is given, for every
    quantile."""

    @staticmethod
    def fit_and_forecast(
        build: object, inputs: np.ndarray, targets: np.ndarray, today: np.ndarray, plan: Plan
    ) -> np.ndarray:
        assert len(inputs) == len(targets)
        return np.tile(targets[-1][:, None], len(plan.quantiles))


@each_network
def test_the_change_a_network_forecasts_is_added_to_yesterdays_price(
    long_history: pd.DataFrame, model: DayNetwork | HourNetwork, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(networks, "training_module", lambda: LastChangeAgain)
    day = WEEK[2]
    prices = long_history.set_index(["local_date", "local_hour"])["price_uah"]
    yesterday, before = (prices.loc[day - timedelta(days=n)].to_numpy() for n in (1, 2))

    forecast = model.forecast(information_at(long_history, day))

    np.testing.assert_allclose(forecast, yesterday + (yesterday - before))


@each_network
def test_too_little_history_gives_empty_forecasts(
    spring: pd.DataFrame, model: DayNetwork | HourNetwork
) -> None:
    assert np.isnan(model.forecast(information_at(spring, date(2026, 4, 5)))).all()  # 35 days


@each_network
def test_without_pytorch_the_error_says_how_to_install_it(
    long_history: pd.DataFrame,
    model: DayNetwork | HourNetwork,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)

    with pytest.raises(ConfigError, match="need PyTorch, which is optional: run `uv sync"):
        model.forecast(information_at(long_history, WEEK[0]))


@each_network
def test_a_window_too_short_to_learn_from_is_refused(model: DayNetwork | HourNetwork) -> None:
    with pytest.raises(ValueError, match=f"window must be at least {MIN_DAYS} days; got 30"):
        replace(model, window=30)


@pytest.mark.parametrize("setting", ["passes", "days_per_step", "networks"])
def test_a_plan_that_trains_nothing_is_refused(setting: str) -> None:
    changes: dict[str, Any] = {setting: 0}

    with pytest.raises(ValueError, match="at least one pass, one day per step and one network"):
        Plan(**changes)


@pytest.mark.parametrize("quantiles", [(), (0.5, 1.0), (0.0,)])
def test_quantiles_must_lie_between_0_and_1(quantiles: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="quantiles must lie between 0 and 1"):
        Plan(quantiles=quantiles)


# -- the training -----------------------------------------------------------------------------


@pytest.fixture
def sunny_history(long_history: pd.DataFrame) -> pd.DataFrame:
    """long_history with its own amount of sunshine each day, which takes up to 2,800 UAH off
    the price around noon: the forecasts of radiation know it, the earlier prices do not."""
    table = long_history.copy()
    days = table["local_date"].unique()
    share = dict(zip(days, np.random.default_rng(2).uniform(0, 1, len(days)), strict=True))
    for column in [name for name in table.columns if name.startswith("shortwave_radiation")]:
        table[column] *= table["local_date"].map(share)
    table["price_uah"] -= 4 * table["shortwave_radiation__actual"]
    return table


@each_network
def test_a_network_learns_from_the_weather_what_earlier_prices_cannot_tell(
    training: ModuleType, sunny_history: pd.DataFrame, model: DayNetwork | HourNetwork
) -> None:
    results = run_backtest(sunny_history, [BASELINES["naive"], model], WEEK)

    assert summary(results, ["naive", model.name], baseline="naive")["rmae"][model.name] < 0.8


def test_the_networks_ranges_are_five_quantiles_around_its_forecast(
    training: ModuleType, sunny_history: pd.DataFrame
) -> None:
    network = HourNetwork(hidden=(16, 16), plan=replace(QUICK, quantiles=QUANTILES))

    results = run_backtest(sunny_history, [RangeNetwork(network=network)], WEEK)

    wide = results.pivot(index="hour_utc", columns="model", values="forecast")
    assert list(wide.columns) == [f"mlp_q{level}" for level in ("05", "25", "50", "75", "95")]
    actual = results.drop_duplicates("hour_utc").set_index("hour_utc")["actual"]
    held = ((wide["mlp_q05"] <= actual) & (actual <= wide["mlp_q95"])).mean()
    assert 0.7 < held < 1
    assert (wide["mlp_q05"] < wide["mlp_q95"]).mean() > 0.99


@each_network
def test_nothing_published_after_the_close_changes_a_networks_forecast(
    training: ModuleType, long_history: pd.DataFrame, model: DayNetwork | HourNetwork
) -> None:
    day = date(2025, 1, 8)

    clean = model.forecast(information_at(long_history, day))
    dirty = model.forecast(information_at(poisoned_after_close(long_history, day), day))

    np.testing.assert_array_equal(clean, dirty)


@each_network
def test_days_before_the_window_do_not_matter(
    training: ModuleType, long_history: pd.DataFrame, model: DayNetwork | HourNetwork
) -> None:
    short = replace(model, window=100)
    # The first days of the window still look a week back.
    ancient = long_history["local_date"] < WEEK[0] - timedelta(days=107)
    changed = long_history.copy()
    changed.loc[ancient, "price_uah"] *= 3

    before, after = (
        short.forecast(information_at(table, WEEK[0])) for table in (long_history, changed)
    )

    np.testing.assert_array_equal(before, after)


def test_every_process_trains_the_same_networks(
    training: ModuleType, long_history: pd.DataFrame
) -> None:
    models = list(NETWORKS.values())

    alone = run_backtest(long_history, models, WEEK[:2])
    split = run_backtest(long_history, models, WEEK[:2], jobs=2)

    pd.testing.assert_frame_equal(alone, split)


@pytest.mark.parametrize(("day", "hours"), [(date(2024, 10, 27), 25), (date(2025, 3, 30), 23)])
@each_network
def test_a_clock_change_day_gets_one_forecast_per_hour(
    training: ModuleType,
    long_history: pd.DataFrame,
    model: DayNetwork | HourNetwork,
    day: date,
    hours: int,
) -> None:
    information = information_at(long_history, day)

    forecast = pd.Series(model.forecast(information), index=information.target["local_hour"])

    assert len(forecast) == hours
    assert forecast.notna().all()
    if hours == 25:
        assert forecast[3].nunique() == 1  # the repeated 03:00 gets the clock hour's forecast


@each_network
def test_an_hour_without_yesterdays_price_has_nothing_to_add_the_change_to(
    training: ModuleType, long_history: pd.DataFrame, model: DayNetwork | HourNetwork
) -> None:
    gap = long_history.copy()
    yesterday = gap["local_date"] == WEEK[0] - timedelta(days=1)
    gap.loc[yesterday & (gap["local_hour"] == 7), "price_uah"] = np.nan

    forecast = model.forecast(information_at(gap, WEEK[0]))

    assert list(np.flatnonzero(np.isnan(forecast))) == [7]


def test_the_training_fits_a_pattern_that_bends(training: ModuleType) -> None:
    inputs = np.random.default_rng(0).uniform(-1, 1, size=(256, 3))
    targets = np.stack([np.abs(inputs[:, 0]), inputs[:, 1] - inputs[:, 2]], axis=1)
    plan = Plan(passes=60, learning_rate=1e-2, networks=1)

    forecast = training.fit_and_forecast(
        lambda: training.feed_forward(3, (32,), 2, dropout=0.0),
        inputs,
        targets,
        np.array([-0.6, 0.5, -0.2]),
        plan,
    )

    np.testing.assert_allclose(forecast, [[0.6], [0.7]], atol=0.05)


def test_the_networks_quantiles_are_those_of_the_targets(training: ModuleType) -> None:
    rng = np.random.default_rng(4)
    inputs = rng.integers(0, 2, size=(4000, 1)).astype(float)
    # Around 0 with a spread of 1 when the input is 0, around 5 with a spread of 3 when it is 1.
    noise = rng.normal(size=(4000, 2))
    targets = 5 * inputs + (1 + 2 * inputs) * noise
    quantiles = (0.05, 0.5, 0.95)

    forecast = training.fit_and_forecast(
        lambda: training.feed_forward(1, (32,), 6, dropout=0.0),
        inputs,
        targets,
        np.array([1.0]),
        Plan(passes=20, days_per_step=100, learning_rate=1e-2, networks=1, quantiles=quantiles),
    )

    expected = [5 + 3 * NormalDist().inv_cdf(q) for q in quantiles]
    np.testing.assert_allclose(forecast, [expected, expected], atol=0.5)


def test_a_network_forecasts_nothing_beyond_what_it_learned_from(training: ModuleType) -> None:
    inputs = np.random.default_rng(5).uniform(-1, 1, size=(256, 1))
    targets = 3 * inputs

    def forecast(today: float) -> float:
        output = training.fit_and_forecast(
            lambda: training.feed_forward(1, (16,), 1, dropout=0.0),
            inputs,
            targets,
            np.array([today]),
            Plan(passes=20, learning_rate=1e-2, networks=2),
        )
        return float(output[0, 0])

    assert forecast(0.5) == pytest.approx(1.5, abs=0.1)
    assert forecast(20.0) == pytest.approx(targets.max())
    assert forecast(-20.0) == pytest.approx(targets.min())


def test_dropout_is_for_the_training_only(training: ModuleType) -> None:
    import torch

    inputs = np.random.default_rng(3).normal(size=(80, 4))
    network = training.feed_forward(4, (16,), 1, dropout=0.5)

    forecast = training.fit_and_forecast(
        lambda: network, inputs, inputs[:, :1], inputs[0], Plan(passes=2, networks=1)
    )

    with torch.no_grad():
        whole = network.eval()(torch.tensor(inputs[:1], dtype=torch.float32))
    assert float(forecast[0, 0]) == pytest.approx(float(whole[0, 0]), rel=1e-6)


def test_several_networks_forecast_their_mean(training: ModuleType) -> None:
    inputs = np.random.default_rng(1).normal(size=(80, 4))

    def forecast(networks: int, seed: int) -> float:
        output = training.fit_and_forecast(
            lambda: training.feed_forward(4, (8,), 1, dropout=0.1),
            inputs,
            inputs[:, :1],
            inputs[0],
            Plan(passes=2, networks=networks, seed=seed),
        )
        return float(output[0, 0])

    first, second = forecast(1, seed=5), forecast(1, seed=6)
    assert first != second
    assert forecast(2, seed=5) == pytest.approx((first + second) / 2, rel=1e-12)


def test_training_leaves_the_callers_random_numbers_and_threads_alone(
    training: ModuleType, long_history: pd.DataFrame
) -> None:
    import torch

    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        torch.manual_seed(7)
        expected = torch.rand(3)
        torch.manual_seed(7)

        NETWORKS["mlp"].forecast(information_at(long_history, WEEK[0]))

        assert torch.equal(torch.rand(3), expected)
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(threads)


def test_only_the_recurrent_network_reads_the_other_hours(training: ModuleType) -> None:
    import torch

    torch.manual_seed(0)
    hours = torch.rand(1, 24, 5)
    changed = hours.clone()
    changed[0, 10] += 1

    def moved(network: torch.nn.Module) -> set[int]:
        network.eval()
        with torch.no_grad():
            difference = (network(changed) - network(hours))[0]
        return {hour for hour in range(24) if abs(float(difference[hour])) > 1e-6}

    assert moved(training.feed_forward(5, (8,), 1, dropout=0.1)) == {10}
    assert {9, 10, 11} <= moved(training.HourReader(5, 8, (8,), 1, dropout=0.1))


def test_training_that_diverges_is_an_error_not_a_missing_forecast(training: ModuleType) -> None:
    inputs = np.random.default_rng(2).normal(size=(64, 3))

    with pytest.raises(ForecastError, match="training diverged"):
        training.fit_and_forecast(
            lambda: training.feed_forward(3, (4,), 1, dropout=0.0),
            inputs,
            inputs[:, :1],
            inputs[0],
            Plan(passes=5, learning_rate=1e30, networks=1),
        )


@pytest.mark.parametrize("gap", ["inputs", "targets", "today"])
def test_missing_values_are_refused_before_the_training(training: ModuleType, gap: str) -> None:
    data = {"inputs": np.ones((64, 3)), "targets": np.ones((64, 1)), "today": np.ones(3)}
    data[gap][-1] = np.nan

    with pytest.raises(ForecastError, match="cannot learn from missing or infinite values"):
        training.fit_and_forecast(
            lambda: training.feed_forward(3, (4,), 1, dropout=0.0), **data, plan=QUICK
        )
