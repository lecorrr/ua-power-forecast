"""Day-by-hour matrices from the hourly table: one row per Kyiv day, one column per clock hour.

Models that think in clock hours (the naive forecasts, LEAR's 24 regressions) read the hourly
table through `daily_matrix`, so the clock changes are handled in one place: the autumn change
repeats 03:00 and the two values are averaged; the spring change skips 03:00 and it takes the
mean of its neighbours. A value that is missing from the data stays missing.
"""

from __future__ import annotations

import pandas as pd

CLOCK_HOURS = range(24)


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
