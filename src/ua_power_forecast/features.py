"""What the models share: day-by-hour matrices from the hourly table, with one row per Kyiv day
and one column per clock hour, and the scaling of LEAR and the networks.

Models that think in clock hours (the naive forecasts, LEAR's 24 regressions) read the hourly
table through `daily_matrix`, so the clock changes are handled in one place: the autumn change
repeats 03:00 and the two values are averaged; the spring change skips 03:00 and it takes the
mean of its neighbours. A value that is missing from the data stays missing.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ua_power_forecast.errors import DatasetError

CLOCK_HOURS = range(24)
# Eight weeks, the shortest window in the LEAR paper; with fewer days a model learns the noise.
MIN_DAYS = 56
MAD_TO_SD = 1.4826  # the MAD of normally distributed data times this is its standard deviation


def require_window(days: int) -> None:
    """Refuses a training window too short for any model to learn from."""
    if days < MIN_DAYS:
        raise ValueError(f"window must be at least {MIN_DAYS} days; got {days}")


@dataclass(frozen=True)
class InvariantScaler:
    """Median and MAD scaling followed by asinh, column by column: the LEAR paper's "invariant"
    transformation. Missing values are left out of the scales and stay missing, and so does a
    column without a single value."""

    median: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> InvariantScaler:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # numpy on a column without values
            median = np.nanmedian(values, axis=0)
            mad = MAD_TO_SD * np.nanmedian(np.abs(values - median), axis=0)
            std = np.nanstd(values, axis=0)
        # Half or more equal values give a MAD of zero, as a cap that changed once in the window
        # does: the standard deviation stands in, and a constant column keeps a scale of one.
        return cls(median=median, scale=np.where(mad > 0, mad, np.where(std > 0, std, 1.0)))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(np.arcsinh((values - self.median) / self.scale), dtype=float)

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(np.sinh(values) * self.scale + self.median, dtype=float)


def require_column(frame: pd.DataFrame, name: str, model: str) -> str:
    """`name`, if `frame` has that column; otherwise an error saying which model needs it."""
    if name not in frame.columns:
        raise DatasetError(
            f"{model} needs the column {name!r}, which the hourly table does not have"
        )
    return name


def daily_matrix(hourly: pd.DataFrame, column: str) -> pd.DataFrame:
    """`column` by Kyiv day (rows, in date order) and clock hour 0-23 (columns)."""
    grouped = hourly.groupby(["local_date", "local_hour"])[column]
    values = grouped.mean().unstack("local_hour").reindex(columns=CLOCK_HOURS)
    rows = grouped.size().unstack("local_hour").reindex(columns=CLOCK_HOURS)
    skipped = rows.isna()  # no row at all for that clock hour: the spring clock change
    neighbours = (values.shift(1, axis=1) + values.shift(-1, axis=1)) / 2
    matrix = values.mask(skipped, neighbours).sort_index()
    matrix.columns.name = None
    return matrix
