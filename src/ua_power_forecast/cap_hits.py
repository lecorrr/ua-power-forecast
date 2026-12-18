"""Hours at the price cap: the probability that an hour of the delivery day clears at the maximum.

Ukrainian day-ahead prices often clear at the maximum cap in the evening peak. Two models give
each hour of the day a probability of doing so:

- `CapBaseRate`: the share of the last 28 days on which that clock hour cleared at the cap,
  pulled towards one half by half a day (a Jeffreys prior), so that it is never 0 or 1;
- `CapGbm`: a LightGBM classifier on the inputs of `gbm.Gbm` and four about the cap: whether the
  same hour was at the cap the day before and a week before, the share of the day before's hours
  that were, and how far the price the day before was below the hour's cap.

An hour is at the cap when its price is within AT_CAP_WITHIN_UAH of the maximum cap, or above it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd

from ua_power_forecast.cutoff import Information
from ua_power_forecast.evaluation import common_hours
from ua_power_forecast.features import CLOCK_HOURS, daily_matrix
from ua_power_forecast.gbm import MIN_DAYS, gbm_rows, lightgbm_parameters

# Prices are published to the kopiyka, and one at the cap equals it; a hryvnia of room also
# counts a price that stopped just short of it.
AT_CAP_WITHIN_UAH = 1.0
DAY = len(CLOCK_HOURS)  # rows of the long table per day


def at_cap(prices: np.ndarray, caps: np.ndarray) -> np.ndarray:
    """1.0 where a price is at its cap or above, 0.0 where it is below, NaN where either one is
    unknown. Works element by element on arrays of any shape."""
    prices, caps = np.asarray(prices, dtype=float), np.asarray(caps, dtype=float)
    hit = (prices >= caps - AT_CAP_WITHIN_UAH).astype(float)
    return np.where(np.isnan(prices) | np.isnan(caps), np.nan, hit)


def _smoothed_share(hits: np.ndarray) -> np.ndarray:
    """Per column of a days-by-hours array of 1, 0 and NaN: the share of ones with half a day
    added to each side; NaN for a column without values."""
    counted = (~np.isnan(hits)).sum(axis=0)
    share = (np.nansum(hits, axis=0) + 0.5) / (counted + 1)
    return np.where(counted > 0, share, np.nan)


def cap_events(results: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Backtest results as one row per hour that every model gave a probability for and whose
    price and cap are known: `local_date`, `event` (1 if the hour cleared at the cap) and a column
    of probabilities per model."""
    wide = common_hours(results, models, with_columns=("cap_max_uah",))
    event = at_cap(wide["actual"].to_numpy(), wide["cap_max_uah"].to_numpy())
    return wide.assign(event=event).dropna(subset=["event"])


@dataclass(frozen=True)
class CapBaseRate:
    name: str = "cap_base_rate"
    days: int = 28

    def forecast(self, information: Information) -> np.ndarray:
        history = information.history
        recent = history.loc[history["local_date"] >= information.day - timedelta(days=self.days)]
        prices = daily_matrix(recent, "price_uah")
        caps = daily_matrix(recent, "cap_max_uah").reindex(prices.index)
        hits = at_cap(prices.to_numpy(), caps.to_numpy())
        by_hour = pd.Series(_smoothed_share(hits), index=list(CLOCK_HOURS))
        return information.target["local_hour"].map(by_hour).to_numpy(dtype=float)


def cap_rows(
    information: Information, weather: tuple[str, ...], neighbours: tuple[str, ...]
) -> pd.DataFrame:
    """`gbm.gbm_rows` with four inputs about the cap. The long table holds whole days of 24 clock
    hours, so moving down by 24 rows reaches the same hour a day later."""
    rows = gbm_rows(information, weather, neighbours)
    cap = rows["cap_max"]
    hit_d1 = at_cap(rows["price_d1"].to_numpy(), cap.shift(DAY).to_numpy())
    rows["at_cap_d1"] = hit_d1
    rows["at_cap_d7"] = at_cap(rows["price_d7"].to_numpy(), cap.shift(7 * DAY).to_numpy())
    share = pd.Series(hit_d1, index=rows.index).groupby(level="local_date").transform("mean")
    rows["at_cap_share_d1"] = share
    rows["headroom_d1"] = cap - rows["price_d1"]
    return rows


@dataclass(frozen=True)
class CapGbm:
    name: str = "cap_gbm"
    window: int = 364
    weather: tuple[str, ...] = ("temperature_2m", "shortwave_radiation", "wind_speed_100m")
    neighbours: tuple[str, ...] = ("hu",)
    # More cautious than the price model: boosted trees push probabilities towards 0 and 1,
    # and with the price model's 400 rounds and 50-row leaves the log loss on made-up data was
    # worse than the base rate's. 200 rounds at 0.05 learn about as much as LightGBM's defaults.
    rounds: int = 200
    learning_rate: float = 0.05
    leaves: int = 31
    min_rows_in_leaf: int = 100
    seed: int = 0

    def __post_init__(self) -> None:
        if self.window < MIN_DAYS:
            raise ValueError(f"window must be at least {MIN_DAYS} days; got {self.window}")

    def forecast(self, information: Information) -> np.ndarray:
        rows = cap_rows(information, self.weather, self.neighbours)
        dates = pd.Index(rows.index.get_level_values("local_date"))
        day = information.day
        train = rows.loc[(dates >= day - timedelta(days=self.window)) & (dates < day)]
        labels = at_cap(train["price"].to_numpy(), train["cap_max"].to_numpy())
        usable = ~np.isnan(labels)
        if train.index.get_level_values("local_date")[usable].nunique() < MIN_DAYS:
            by_hour = np.full(DAY, np.nan)
        elif np.unique(labels[usable]).size < 2:
            # Every hour of the window on one side of the cap: nothing to tell apart, so each
            # clock hour gets its smoothed share, as the base rate would over this window.
            by_hour = _smoothed_share(labels.reshape(-1, DAY))
        else:
            inputs = train.loc[usable].drop(columns="price")
            dataset = lgb.Dataset(
                inputs.to_numpy(dtype=float),
                label=labels[usable],
                feature_name=list(inputs.columns),
            )
            parameters = lightgbm_parameters(
                "binary", self.learning_rate, self.leaves, self.min_rows_in_leaf, self.seed
            )
            booster = lgb.train(parameters, dataset, num_boost_round=self.rounds)
            today = rows.loc[dates == day].drop(columns="price").to_numpy(dtype=float)
            by_hour = np.asarray(booster.predict(today, num_threads=1), dtype=float)
        mapped = pd.Series(by_hour, index=list(CLOCK_HOURS))
        return information.target["local_hour"].map(mapped).to_numpy(dtype=float)
