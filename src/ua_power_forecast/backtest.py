"""Day-by-day forecasts over a period, each made only with what was known at its auction close.

Models are compared and tuned on the validation year. The test year that follows it is for the
final word and is opened as rarely as possible: every run that touches it is added to a ledger,
so the number of looks is on record.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from ua_power_forecast.cutoff import Information, information_at
from ua_power_forecast.errors import BacktestError

RESULT_COLUMNS = (
    "model",
    "local_date",
    "hour_index",
    "local_hour",
    "hour_utc",
    "actual",
    "forecast",
)


class Forecaster(Protocol):
    """A model as the backtest sees it: one value per hour of `information.target`."""

    @property
    def name(self) -> str: ...

    def forecast(self, information: Information) -> np.ndarray: ...


@dataclass(frozen=True)
class Period:
    name: str
    first: date
    last: date  # included

    def days(self) -> list[date]:
        return [self.first + timedelta(days=n) for n in range((self.last - self.first).days + 1)]

    def overlaps(self, days: Sequence[date]) -> bool:
        return any(self.first <= day <= self.last for day in days)


VALIDATION = Period("validation", date(2024, 12, 1), date(2025, 11, 30))
TEST = Period("test", date(2025, 12, 1), date(2026, 11, 30))
PERIODS: dict[str, Period] = {period.name: period for period in (VALIDATION, TEST)}


def window(period: Period, since: date | None = None, until: date | None = None) -> Period:
    """The period itself, or the days from `since` to `until` instead, kept apart as "custom"."""
    first, last = since or period.first, until or period.last
    if last < first:
        raise BacktestError(f"the backtest would end on {last}, before it starts on {first}")
    if (first, last) == (period.first, period.last):
        return period
    return Period("custom", first, last)


def run_backtest(
    dataset: pd.DataFrame, forecasters: Sequence[Forecaster], days: Sequence[date]
) -> pd.DataFrame:
    """Forecasts of every model for every hour of `days`, next to the actual price."""
    if not forecasters or not days:
        raise BacktestError("a backtest needs at least one model and one day")
    present = set(dataset["local_date"])
    missing = [day for day in days if day not in present]
    if missing:
        raise BacktestError(
            f"the hourly table has no hours on {len(missing)} of the {len(days)} days, "
            f"the first is {missing[0]}"
        )
    frames = []
    for day in days:
        information = information_at(dataset, day)
        hours = dataset.loc[
            dataset["local_date"] == day,
            ["local_date", "hour_index", "local_hour", "hour_utc", "price_uah"],
        ].rename(columns={"price_uah": "actual"})
        for forecaster in forecasters:
            values = np.asarray(forecaster.forecast(information), dtype=float)
            if values.shape != (len(hours),):
                raise BacktestError(
                    f"{forecaster.name} gave {values.size} values for the {len(hours)} hours "
                    f"of {day}"
                )
            if np.isinf(values).any():
                raise BacktestError(f"{forecaster.name} gave an infinite forecast for {day}")
            frames.append(hours.assign(model=forecaster.name, forecast=values))
    return pd.concat(frames, ignore_index=True)[list(RESULT_COLUMNS)]


def save_run(folder: Path, results: pd.DataFrame, record: Mapping[str, object]) -> Path:
    """Write the forecasts and the run record into `folder`, both or neither."""
    if folder.exists():
        raise BacktestError(f"{folder} already exists")
    partial = folder.with_name(f"{folder.name}.partial")
    shutil.rmtree(partial, ignore_errors=True)  # left by an interrupted run
    partial.mkdir(parents=True)
    results.to_parquet(partial / "forecasts.parquet", index=False)
    text = json.dumps(record, indent=2, default=str) + "\n"
    (partial / "run.json").write_text(text, encoding="utf-8")
    partial.replace(folder)
    return folder


def record_test_use(ledger: Path, entry: Mapping[str, object]) -> int:
    """Add a run that touched the test period to the ledger; returns how many came before it."""
    earlier = len(ledger.read_text(encoding="utf-8").splitlines()) if ledger.exists() else 0
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return earlier
