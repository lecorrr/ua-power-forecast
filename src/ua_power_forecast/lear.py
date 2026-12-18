"""LEAR, the LASSO-estimated autoregressive benchmark of Lago, Marcjasz, De Schutter and Weron
(2021), with inputs that are known when the Ukrainian auction closes.

Each clock hour gets its own LASSO regression on the same inputs:

- Ukrainian prices 1, 2, 3 and 7 days before, all 24 hours of each;
- two-day-ahead weather forecasts for the day (temperature, radiation and wind at 100 m by
  default), all 24 hours;
- the neighbours' prices of the day before (Hungary by default), all 24 hours;
- the day's maximum price cap by hour, whether it is a public holiday, and its weekday as six
  dummies with Monday as the reference.

Prices and inputs are scaled by their median and MAD and passed through asinh, the paper's
"invariant" transformation; the penalty is chosen by LARS and the AIC, as the paper's code
chose it (see `fit_lasso_aic`). The regressions are fitted again every day on the last year and
on the last two years, and the forecast is the mean of the two.

Where this differs from the paper: the exogenous inputs (the paper used load and renewables
forecasts, which Ukraine does not publish) and the windows, since the paper's three- and
four-year windows are longer than the Ukrainian price history.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoLarsIC

from ua_power_forecast.cutoff import Information
from ua_power_forecast.features import CLOCK_HOURS, MIN_DAYS, daily_matrix, require_column

PRICE_LAGS = (1, 2, 3, 7)
# Tuesday to Sunday; with the intercept, a seventh dummy would only repeat it. Holidays are a
# separate input: under martial law they are working days, so "day off" would repeat the
# weekend dummies.
WEEKDAYS = range(1, 7)
BINARY_INPUTS = ("is_holiday", *(f"weekday_{day}" for day in WEEKDAYS))
# What LARS says when inputs are collinear and when the path nears a perfect fit, both far
# from where the AIC picks the penalty; any other convergence warning still shows.
LARS_NOTICES = ("Regressors in active set degenerate", "Early stopping the lars path")
MAD_TO_SD = 1.4826  # the MAD of normally distributed data times this is its standard deviation


def fit_lasso_aic(x: np.ndarray, y: np.ndarray) -> LassoLarsIC:
    """A LASSO fitted by LARS at the penalty with the lowest AIC, the noise variance in the AIC
    being the variance of the target.

    That is what scikit-learn did before 1.0.2 and what the paper's code (epftoolbox) ran on.
    Later versions estimate the noise variance from a least-squares fit on every input: that
    needs more days than inputs, and with not many more (about 290 days for 223 inputs in the
    first months of the forecast archive) it comes out small, and the AIC keeps far more inputs.
    The machine epsilon keeps a constant target from dividing by zero, as the old code did.
    """
    noise_variance = float(np.var(y)) + float(np.finfo(np.float64).eps)
    model = LassoLarsIC(criterion="aic", max_iter=2500, noise_variance=noise_variance)  # type: ignore[no-untyped-call]  # scikit-learn is untyped
    fitted: LassoLarsIC = model.fit(x, y)
    return fitted


@dataclass(frozen=True)
class InvariantScaler:
    """Median and MAD scaling followed by asinh, column by column."""

    median: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> InvariantScaler:
        median = np.median(values, axis=0)
        mad = MAD_TO_SD * np.median(np.abs(values - median), axis=0)
        # Half or more equal values give a MAD of zero, as a cap that changed once in the window
        # does: the standard deviation stands in, and a constant column keeps a scale of one.
        std = values.std(axis=0)
        return cls(median=median, scale=np.where(mad > 0, mad, np.where(std > 0, std, 1.0)))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(np.arcsinh((values - self.median) / self.scale), dtype=float)

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(np.sinh(values) * self.scale + self.median, dtype=float)


def lear_inputs(
    information: Information, weather: Sequence[str], neighbours: Sequence[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """LEAR's inputs for every day up to the forecast day, and the prices of the days before it.

    Rows are consecutive Kyiv days. Prices and neighbours come from the history; the weather
    forecasts, the caps and the calendar also from the forecast day itself.
    """
    history, target = information.history, information.target
    known = pd.concat([history, target], ignore_index=True)
    first = min(known["local_date"])
    days = [first + timedelta(days=n) for n in range((information.day - first).days + 1)]
    prices = daily_matrix(history, "price_uah").reindex(days)
    blocks = {f"price_d{lag}": prices.shift(lag) for lag in PRICE_LAGS}
    for variable in weather:
        column = require_column(known, f"{variable}__forecast_d2", "LEAR")
        blocks[f"{variable}_d0"] = daily_matrix(known, column).reindex(days)
    for zone in neighbours:
        column = require_column(history, f"price_eur_{zone}", "LEAR")
        blocks[f"{zone}_d1"] = daily_matrix(history, column).reindex(days).shift(1)
    blocks["cap_max_d0"] = daily_matrix(known, "cap_max_uah").reindex(days)
    hourly = pd.concat(blocks, axis=1)
    blocks_and_hours = zip(
        hourly.columns.get_level_values(0), hourly.columns.get_level_values(1), strict=True
    )
    hourly.columns = [f"{block}_h{hour:02d}" for block, hour in blocks_and_hours]
    holiday = known.groupby("local_date")["is_holiday"].first().reindex(days).astype(float)
    weekday = pd.DataFrame(
        {f"weekday_{n}": [float(day.weekday() == n) for day in days] for n in WEEKDAYS},
        index=days,
    )
    inputs = pd.concat([hourly, holiday.rename("is_holiday"), weekday], axis=1)
    return inputs, prices.iloc[:-1]


@dataclass(frozen=True)
class Lear:
    name: str = "lear"
    windows: tuple[int, ...] = (364, 728)
    weather: tuple[str, ...] = ("temperature_2m", "shortwave_radiation", "wind_speed_100m")
    neighbours: tuple[str, ...] = ("hu",)

    def forecast(self, information: Information) -> np.ndarray:
        inputs, prices = lear_inputs(information, self.weather, self.neighbours)
        forecasts = [
            forecast
            for window in self.windows
            if (forecast := self._fit_window(inputs, prices, information.day, window)) is not None
        ]
        by_hour = pd.Series(
            np.mean(forecasts, axis=0) if forecasts else np.nan, index=list(CLOCK_HOURS)
        )
        return information.target["local_hour"].map(by_hour).to_numpy(dtype=float)

    def _fit_window(
        self, inputs: pd.DataFrame, prices: pd.DataFrame, day: date, window: int
    ) -> np.ndarray | None:
        """The 24 clock-hour forecasts of the regressions fitted on `window` days, if at least
        MIN_DAYS of them are complete."""
        dates = pd.Index(inputs.index)
        rows = inputs.loc[(dates >= day - timedelta(days=window)) & (dates < day)]
        targets = prices.reindex(rows.index)
        complete = rows.notna().all(axis=1) & targets.notna().all(axis=1)
        varying = (rows.loc[complete].std() > 0).to_numpy()  # a constant input says nothing
        x = rows.loc[complete].to_numpy(dtype=float)[:, varying]
        y = targets.loc[complete].to_numpy(dtype=float)
        if len(x) < MIN_DAYS:
            return None
        binary = np.isin(inputs.columns[varying], BINARY_INPUTS)
        scaler = InvariantScaler.fit(x[:, ~binary])
        price_scaler = InvariantScaler.fit(y)
        day_row = inputs.loc[day].to_numpy(dtype=float)[varying][None, :]
        x_scaled, day_scaled = x.copy(), day_row.copy()
        x_scaled[:, ~binary] = scaler.transform(x[:, ~binary])
        # An input missing on the forecast day takes its median in the window: zero after scaling.
        day_scaled[:, ~binary] = np.nan_to_num(scaler.transform(day_row[:, ~binary]), nan=0.0)
        y_scaled = price_scaler.transform(y)
        predicted = np.empty((1, len(CLOCK_HOURS)))
        with warnings.catch_warnings():
            for notice in LARS_NOTICES:
                warnings.filterwarnings("ignore", message=notice, category=ConvergenceWarning)
            for hour in CLOCK_HOURS:
                model = fit_lasso_aic(x_scaled, y_scaled[:, hour])
                predicted[0, hour] = model.predict(day_scaled)[0]  # type: ignore[no-untyped-call]  # scikit-learn is untyped
        result: np.ndarray = price_scaler.inverse(predicted)[0]
        return result
