"""Neural networks for the 24 prices of a day, trained with PyTorch.

Three of them, each trained again every day on all the days before it, up to `window`:

- `dnn` has the shape of the benchmark network of Lago, Marcjasz, De Schutter and Weron (2021):
  everything LEAR knows about the day goes in at once and its 24 prices come out;
- `mlp` forecasts one hour at a time. One network serves all the hours, with the inputs of the
  trees and of the cap classifier, so every day teaches it 24 times;
- `gru` is `mlp` behind a recurrent layer that reads the hours of the day in order, forwards and
  backwards, so each hour is forecast with the others in view.

All three forecast the change from the price at the same hour the day before, as `gbm` does and
for the same reason. The change is divided by its typical size and passed through asinh, so that
a few violent days do not rule the training. Training on the absolute error still aims at the
median of the price, because asinh keeps the order of values. The inputs are scaled as LEAR's
are; one that is missing counts as its median.

`dnn` differs from the paper's network in its inputs (LEAR's, for the same reason as LEAR), in
forecasting the change, and in its settings: the paper searched for them on four years of
history, and here a handful were compared on the validation year.

`mlp` also comes as a range family: `RangeNetwork` trains the same network on five quantiles of
the price at once, with the pinball loss.

This module prepares the data and works without PyTorch; `training` holds the networks.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from types import ModuleType

import numpy as np
import pandas as pd

from ua_power_forecast.cap_hits import cap_rows
from ua_power_forecast.cutoff import Information
from ua_power_forecast.errors import ConfigError
from ua_power_forecast.features import (
    CLOCK_HOURS,
    MAD_TO_SD,
    MIN_DAYS,
    InvariantScaler,
    require_window,
)
from ua_power_forecast.lear import BINARY_INPUTS, lear_inputs
from ua_power_forecast.ranges import QUANTILES, quantile_name

DAY = len(CLOCK_HOURS)
# Three years. The prices start in 2023, so for the validation year this is all of them.
WINDOW = 3 * 364
WEATHER = ("temperature_2m", "shortwave_radiation", "wind_speed_100m")
NEIGHBOURS = ("hu",)
# Inputs in UAH that share the scale of the price, so that the network can compare them.
PRICE_INPUTS = (
    "price_d1",
    "price_d2",
    "price_d3",
    "price_d7",
    "price_d1_mean",
    "price_d1_min",
    "price_d1_max",
    "cap_max",
)
FLAGS = ("at_cap_d1", "at_cap_d7", "at_cap_share_d1", "is_holiday")


@dataclass(frozen=True)
class Plan:
    """How the networks behind one forecast are trained; `training.fit_and_forecast` follows it."""

    passes: int = 30  # over the training days
    days_per_step: int = 64
    learning_rate: float = 3e-3
    weight_decay: float = 1e-2
    networks: int = 3  # from different starting weights; the forecast is their mean
    seed: int = 0
    quantiles: tuple[float, ...] = (0.5,)  # of the price, which one network forecasts together

    def __post_init__(self) -> None:
        if min(self.passes, self.days_per_step, self.networks) < 1:
            raise ValueError("a plan needs at least one pass, one day per step and one network")
        if not self.quantiles or not all(0 < quantile < 1 for quantile in self.quantiles):
            raise ValueError(f"quantiles must lie between 0 and 1; got {self.quantiles}")


def training_module() -> ModuleType:
    """`training`, which needs PyTorch, or an error that says how to install it."""
    if importlib.util.find_spec("torch") is None:
        raise ConfigError(
            "the neural networks need PyTorch, which is optional: run `uv sync --extra neural`"
        )
    from ua_power_forecast import training

    return training


def _clock() -> np.ndarray:
    """The hour as a place on the clock, for each of the 24: the sine and cosine of its angle
    and of twice its angle, so that 23:00 and 00:00 are neighbours."""
    angle = np.asarray(CLOCK_HOURS, dtype=float) / DAY * 2 * np.pi
    return np.stack([f(n * angle) for n in (1, 2) for f in (np.sin, np.cos)], axis=1)


def hour_inputs(rows: pd.DataFrame, others: tuple[str, ...]) -> np.ndarray:
    """The inputs of the hour-by-hour networks from whole days of `cap_rows`, as days by hours
    by inputs. The last day is the one to forecast, and the scales are taken from the others:
    one for the prices, the cap and the room between them, and one for each of the `others`
    (weather, neighbours)."""
    learn = len(rows) - DAY
    price = InvariantScaler.fit(rows[["price"]].to_numpy(dtype=float)[:learn])
    room = InvariantScaler(median=np.zeros(1), scale=price.scale)
    columns = [
        price.transform(rows[list(PRICE_INPUTS)].to_numpy(dtype=float)),
        room.transform(rows[["headroom_d1"]].to_numpy(dtype=float)),
        rows[list(FLAGS)].to_numpy(dtype=float),
    ]
    for name in others:
        values = rows[[name]].to_numpy(dtype=float)
        columns.append(InvariantScaler.fit(values[:learn]).transform(values))
    columns.append(np.tile(_clock(), (len(rows) // DAY, 1)))
    columns.append(np.eye(7)[rows["weekday"].to_numpy(dtype=int)])
    table: np.ndarray = np.nan_to_num(np.concatenate(columns, axis=1), nan=0.0)
    return table.reshape(-1, DAY, table.shape[1])


def day_inputs(table: pd.DataFrame) -> np.ndarray:
    """LEAR's inputs scaled for the day-at-once network, days by inputs. The last day is the one
    to forecast, and the scales are taken from the others; an input that never changes in them
    says nothing and is left out."""
    table = table.loc[:, table.iloc[:-1].std() > 0]
    values = table.to_numpy(dtype=float).copy()
    scaled = ~np.isin(table.columns, BINARY_INPUTS)
    values[:, scaled] = InvariantScaler.fit(values[:-1, scaled]).transform(values[:, scaled])
    return np.asarray(np.nan_to_num(values, nan=0.0), dtype=float)


def _forecast(
    build: Callable[[ModuleType], object],
    inputs: np.ndarray,
    changes: np.ndarray,
    yesterday: np.ndarray,
    plan: Plan,
) -> np.ndarray:
    """Yesterday's price plus the change forecast for it, a row per clock hour and a column per
    quantile of the plan.

    The last row of `inputs` is the forecast day; the rows before it, one per row of `changes`,
    are the days to learn from. Empty when fewer than MIN_DAYS of them have all their prices.
    `build` makes one network from the `training` module.
    """
    known = ~np.isnan(changes).any(axis=1)
    if known.sum() < MIN_DAYS:
        return np.full((DAY, len(plan.quantiles)), np.nan)
    training = training_module()
    size = MAD_TO_SD * float(np.median(np.abs(changes[known])))
    targets = np.arcsinh(changes[known] / size)
    output: np.ndarray = training.fit_and_forecast(
        lambda: build(training), inputs[:-1][known], targets, inputs[-1], plan
    )
    return np.asarray(yesterday[:, None] + np.sinh(output) * size, dtype=float)


def _on_the_clock(information: Information, by_clock_hour: np.ndarray) -> np.ndarray:
    """The row of its clock hour for each hour of the forecast day, clock changes included."""
    rows: np.ndarray = by_clock_hour[information.target["local_hour"].to_numpy(dtype=int)]
    return rows


@dataclass(frozen=True)
class DayNetwork:
    """The whole day at once: LEAR's inputs in, 24 prices out."""

    name: str = "dnn"
    hidden: tuple[int, ...] = (256, 128)
    dropout: float = 0.1
    window: int = WINDOW
    weather: tuple[str, ...] = WEATHER
    neighbours: tuple[str, ...] = NEIGHBOURS
    plan: Plan = Plan(passes=40, learning_rate=1e-3)

    def __post_init__(self) -> None:
        require_window(self.window)

    def forecast(self, information: Information) -> np.ndarray:
        table, prices = lear_inputs(information, self.weather, self.neighbours)
        first = information.day - timedelta(days=self.window)
        learn = np.asarray(pd.Index(prices.index) >= first)
        table = table.loc[np.append(learn, True)]  # its last row is the forecast day
        inputs = day_inputs(table)
        by_clock_hour = _forecast(
            lambda training: training.feed_forward(inputs.shape[1], self.hidden, DAY, self.dropout),
            inputs,
            prices.diff().loc[learn].to_numpy(dtype=float),
            prices.iloc[-1].to_numpy(dtype=float),
            self.plan,
        )
        (forecast,) = _on_the_clock(information, by_clock_hour).T
        return np.asarray(forecast, dtype=float)


@dataclass(frozen=True)
class HourNetwork:
    """One hour at a time, one network for all of them; with `recurrent`, behind a layer of that
    size which reads the hours of the day in order."""

    name: str = "mlp"
    recurrent: int | None = None
    hidden: tuple[int, ...] = (64, 64)
    dropout: float = 0.1
    window: int = WINDOW
    weather: tuple[str, ...] = WEATHER
    neighbours: tuple[str, ...] = NEIGHBOURS
    plan: Plan = Plan()

    def __post_init__(self) -> None:
        require_window(self.window)

    def forecast(self, information: Information) -> np.ndarray:
        (forecast,) = self.by_quantile(information).T
        return np.asarray(forecast, dtype=float)

    def by_quantile(self, information: Information) -> np.ndarray:
        """The plan's quantiles of each hour's price: a row per hour, a column per quantile."""
        rows = cap_rows(information, self.weather, self.neighbours)
        days = pd.Index(rows.index.get_level_values("local_date"))
        rows = rows.loc[np.asarray(days >= information.day - timedelta(days=self.window))]
        inputs = hour_inputs(rows, (*(f"{zone}_d1" for zone in self.neighbours), *self.weather))
        yesterday = rows["price_d1"].to_numpy(dtype=float).reshape(-1, DAY)
        changes = rows["price"].to_numpy(dtype=float).reshape(-1, DAY) - yesterday
        by_clock_hour = _forecast(
            lambda training: self._build(training, inputs.shape[2]),
            inputs,
            changes[:-1],
            yesterday[-1],
            self.plan,
        )
        return _on_the_clock(information, by_clock_hour)

    def _build(self, training: ModuleType, width: int) -> object:
        outputs = len(self.plan.quantiles)
        if self.recurrent is None:
            return training.feed_forward(width, self.hidden, outputs, self.dropout)
        return training.HourReader(width, self.recurrent, self.hidden, outputs, self.dropout)


@dataclass(frozen=True)
class RangeNetwork:
    """The five quantiles of a range family, `<family>_q05` to `<family>_q95`, from one network
    trained on all of them at once, which takes no longer than the median alone."""

    name: str = "mlp_range"
    family: str = "mlp"
    network: HourNetwork = HourNetwork(plan=Plan(quantiles=QUANTILES))

    def forecast(self, information: Information) -> dict[str, np.ndarray]:
        columns = self.network.by_quantile(information).T
        names = [quantile_name(self.family, quantile) for quantile in self.network.plan.quantiles]
        return dict(zip(names, columns, strict=True))
