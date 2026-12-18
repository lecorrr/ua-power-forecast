"""Gradient-boosted trees (LightGBM): one model for the 24 prices of a day.

Each row is one clock hour of one day, with what is known about it at the auction close:

- the hour, the weekday and whether the day is a public holiday;
- Ukrainian prices at the same hour 1, 2, 3 and 7 days before, and the mean, lowest and highest
  price of the day before;
- two-day-ahead weather forecasts for the hour (temperature, radiation and wind at 100 m by
  default);
- the neighbours' prices at the same hour the day before (Hungary by default);
- the hour's maximum price cap.

By default the model forecasts the change from the price at the same hour the day before, not
the price itself. Trees cannot forecast values beyond the ones they were trained on, and Ukrainian
prices sit at caps that the regulator raises: after a raise, a model of the price would keep
forecasting the old cap until enough days at the new level enter its window, while a model of
the change follows the new level from the second day. `target="level"` forecasts the price
itself, for comparison.

The model is fitted again every day on the last 364 days. `explain` splits a forecast into the
contribution of each input with TreeSHAP (Lundberg et al. 2020), computed by LightGBM itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Literal, Protocol

import lightgbm as lgb
import numpy as np
import pandas as pd

from ua_power_forecast.cutoff import Information
from ua_power_forecast.errors import DatasetError
from ua_power_forecast.features import CLOCK_HOURS, MIN_DAYS, daily_matrix, require_column

MODEL = "the gradient-boosting model"
PRICE_LAGS = (1, 2, 3, 7)
TARGETS = ("change", "level")
# l1 aims at the median, the forecast with the lowest absolute error; l2 at the mean; quantile
# at the `quantile` of the price.
LOSSES = ("l1", "l2", "quantile")


class TreeSettings(Protocol):
    """The settings every tree model of this project has."""

    @property
    def learning_rate(self) -> float: ...
    @property
    def leaves(self) -> int: ...
    @property
    def min_rows_in_leaf(self) -> int: ...
    @property
    def seed(self) -> int: ...


def lightgbm_parameters(
    objective: str, trees: TreeSettings, alpha: float | None = None
) -> dict[str, object]:
    """LightGBM settings shared by the trees of this project; `alpha` is the quantile of the
    quantile objective."""
    quantile = {} if alpha is None else {"alpha": alpha}
    return quantile | {
        "objective": objective,
        "learning_rate": trees.learning_rate,
        "num_leaves": trees.leaves,
        "min_data_in_leaf": trees.min_rows_in_leaf,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "seed": trees.seed,
        # The same model every run and in every process; the backtest's processes, not threads,
        # use the cores.
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": 1,
        "verbosity": -1,
    }


def _by_hour(matrix: pd.DataFrame) -> np.ndarray:
    """A day-by-hour matrix as one value per row of the long table: day by day, hours 0 to 23."""
    return matrix.to_numpy(dtype=float).ravel()


def _by_day(values: pd.Series) -> np.ndarray:
    """One value per day, repeated for each of its 24 rows."""
    return np.repeat(values.to_numpy(dtype=float), len(CLOCK_HOURS))


def gbm_rows(
    information: Information, weather: tuple[str, ...], neighbours: tuple[str, ...]
) -> pd.DataFrame:
    """One row per Kyiv day and clock hour, from the first day of the history to the forecast
    day: the model's inputs, and the price, which is empty on the forecast day."""
    history, target = information.history, information.target
    known = pd.concat([history, target], ignore_index=True)
    first = min(known["local_date"])
    days = [first + timedelta(days=n) for n in range((information.day - first).days + 1)]
    prices = daily_matrix(history, "price_uah").reindex(days)
    yesterday = prices.shift(1)
    holiday = known.groupby("local_date")["is_holiday"].first().reindex(days)
    columns: dict[str, np.ndarray] = {
        "hour": np.tile(np.asarray(CLOCK_HOURS, dtype=float), len(days)),
        "weekday": _by_day(pd.Series([day.weekday() for day in days])),
        "is_holiday": _by_day(holiday.astype(float)),
    }
    for lag in PRICE_LAGS:
        columns[f"price_d{lag}"] = _by_hour(prices.shift(lag))
    columns["price_d1_mean"] = _by_day(yesterday.mean(axis=1))
    columns["price_d1_min"] = _by_day(yesterday.min(axis=1))
    columns["price_d1_max"] = _by_day(yesterday.max(axis=1))
    for variable in weather:
        column = require_column(known, f"{variable}__forecast_d2", MODEL)
        columns[variable] = _by_hour(daily_matrix(known, column).reindex(days))
    for zone in neighbours:
        column = require_column(history, f"price_eur_{zone}", MODEL)
        columns[f"{zone}_d1"] = _by_hour(daily_matrix(history, column).reindex(days).shift(1))
    columns["cap_max"] = _by_hour(daily_matrix(known, "cap_max_uah").reindex(days))
    columns["price"] = _by_hour(prices)
    index = pd.MultiIndex.from_product([days, CLOCK_HOURS], names=["local_date", "hour_of_day"])
    return pd.DataFrame(columns, index=index)


@dataclass(frozen=True)
class Gbm:
    name: str = "gbm"
    target: Literal["change", "level"] = "change"
    loss: Literal["l1", "l2", "quantile"] = "l1"
    window: int = 364
    weather: tuple[str, ...] = ("temperature_2m", "shortwave_radiation", "wind_speed_100m")
    neighbours: tuple[str, ...] = ("hu",)
    rounds: int = 400
    learning_rate: float = 0.05
    leaves: int = 31
    min_rows_in_leaf: int = 50
    seed: int = 0
    quantile: float = 0.5  # with loss="quantile": which quantile of the price to forecast

    def __post_init__(self) -> None:
        if self.target not in TARGETS:
            raise ValueError(f"target must be one of {', '.join(TARGETS)}; got {self.target!r}")
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {', '.join(LOSSES)}; got {self.loss!r}")
        if not 0 < self.quantile < 1:
            raise ValueError(f"quantile must be between 0 and 1; got {self.quantile}")
        if self.window < MIN_DAYS:
            raise ValueError(f"window must be at least {MIN_DAYS} days; got {self.window}")

    def forecast(self, information: Information) -> np.ndarray:
        fitted = self._fit(information)
        if fitted is None:
            by_hour = pd.Series(np.nan, index=list(CLOCK_HOURS))
        else:
            booster, day = fitted
            inputs = day.drop(columns="price").to_numpy(dtype=float)
            predicted = np.asarray(booster.predict(inputs, num_threads=1), dtype=float)
            by_hour = pd.Series(self._start(day) + predicted, index=list(CLOCK_HOURS))
        return information.target["local_hour"].map(by_hour).to_numpy(dtype=float)

    def explain(self, information: Information) -> pd.DataFrame:
        """How the inputs moved the forecast of each clock hour, by TreeSHAP.

        Columns: `start` (the price at the same hour the day before for the change target, zero
        for the level target), `expected` (the model's average output over its training rows),
        one column per input, and `forecast`, their sum.
        """
        fitted = self._fit(information)
        if fitted is None:
            raise DatasetError(
                f"{information.day} has fewer than {MIN_DAYS} days with prices in the "
                f"{self.window} days before it; nothing to explain"
            )
        booster, day = fitted
        inputs = day.drop(columns="price")
        contributions = np.asarray(
            booster.predict(inputs.to_numpy(dtype=float), pred_contrib=True, num_threads=1),
            dtype=float,
        )
        table = pd.DataFrame(contributions[:, :-1], index=list(CLOCK_HOURS), columns=inputs.columns)
        table.insert(0, "expected", contributions[:, -1])
        table.insert(0, "start", self._start(day))
        table["forecast"] = table.sum(axis=1, skipna=False)
        table.index.name = "hour_of_day"
        return table

    def _start(self, day: pd.DataFrame) -> np.ndarray:
        """What the model's output is added to: the price the day before, or nothing."""
        if self.target == "change":
            return day["price_d1"].to_numpy(dtype=float)
        return np.zeros(len(day))

    def _fit(self, information: Information) -> tuple[lgb.Booster, pd.DataFrame] | None:
        """The model fitted on the days before the forecast day, and that day's rows; None if
        the window holds fewer than MIN_DAYS days with a price to learn from."""
        rows = gbm_rows(information, self.weather, self.neighbours)
        dates = pd.Index(rows.index.get_level_values("local_date"))
        day = information.day
        train = rows.loc[(dates >= day - timedelta(days=self.window)) & (dates < day)]
        label = train["price"] - pd.Series(self._start(train), index=train.index)
        usable = label.notna()
        if train.index.get_level_values("local_date")[usable].nunique() < MIN_DAYS:
            return None
        inputs = train.loc[usable].drop(columns="price")
        dataset = lgb.Dataset(
            inputs.to_numpy(dtype=float),
            label=label.loc[usable].to_numpy(dtype=float),
            feature_name=list(inputs.columns),
        )
        # Adding the day before's price to a quantile of the change gives that quantile of the
        # price, so the quantile loss works with either target.
        alpha = self.quantile if self.loss == "quantile" else None
        parameters = lightgbm_parameters(self.loss, self, alpha=alpha)
        booster = lgb.train(parameters, dataset, num_boost_round=self.rounds)
        return booster, rows.loc[dates == day]
