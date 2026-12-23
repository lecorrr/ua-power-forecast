"""Day-by-day forecasts over a period, each made only with what was known at its auction close.

Models are compared and tuned on the validation year. The test year that follows it is for the
final word and is opened as rarely as possible: every run that touches it is added to a ledger,
so the number of looks is on record.
"""

from __future__ import annotations

import json
import multiprocessing
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from functools import partial
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ua_power_forecast.cutoff import Information, information_at
from ua_power_forecast.errors import BacktestError
from ua_power_forecast.evaluation import require_models
from ua_power_forecast.store import save_folder

RESULT_COLUMNS = (
    "model",
    "local_date",
    "hour_index",
    "local_hour",
    "hour_utc",
    "actual",
    "cap_max_uah",
    "cap_min_uah",
    "forecast",
)


class Forecaster(Protocol):
    """A model as the backtest sees it: one value per hour of `information.target`, saved under
    the model's name, or several sets of them by the names to save them under."""

    @property
    def name(self) -> str: ...

    def forecast(self, information: Information) -> np.ndarray | Mapping[str, np.ndarray]: ...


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


def _forecast_day(
    dataset: pd.DataFrame, forecasters: Sequence[Forecaster], day: date
) -> list[pd.DataFrame]:
    information = information_at(dataset, day)
    hours = dataset.loc[
        dataset["local_date"] == day,
        [
            "local_date",
            "hour_index",
            "local_hour",
            "hour_utc",
            "price_uah",
            "cap_max_uah",
            "cap_min_uah",
        ],
    ].rename(columns={"price_uah": "actual"})
    frames = []
    for forecaster in forecasters:
        try:
            given = forecaster.forecast(information)
        except Exception as error:
            error.add_note(f"{forecaster.name} failed on {day}")
            raise
        named = given if isinstance(given, Mapping) else {forecaster.name: given}
        for name, forecast in named.items():
            values = np.asarray(forecast, dtype=float)
            if values.shape != (len(hours),):
                raise BacktestError(
                    f"{name} gave {values.size} values for the {len(hours)} hours of {day}"
                )
            if np.isinf(values).any():
                raise BacktestError(f"{name} gave an infinite forecast for {day}")
            frames.append(hours.assign(model=name, forecast=values))
    return frames


# In a worker process, what it does with a day. The table and the models are in it, so that they
# are sent to the process once and not again with every day.
_task: list[Callable[[date], list[pd.DataFrame]]] = []


def _start_worker(  # pragma: no cover (runs in worker processes, unseen by coverage)
    dataset: pd.DataFrame, forecasters: Sequence[Forecaster]
) -> None:
    _task.append(partial(_forecast_day, dataset, forecasters))


def _forecast_day_alone(  # pragma: no cover (runs in worker processes, unseen by coverage)
    day: date,
) -> list[pd.DataFrame]:
    """`_forecast_day` in a worker process, with one thread for the numerical libraries: many
    workers each starting a thread per core would only make them wait for each other."""
    with threadpool_limits(limits=1):  # type: ignore[no-untyped-call]  # untyped library
        return _task[0](day)


def _each_day(
    dataset: pd.DataFrame, forecasters: Sequence[Forecaster], days: Sequence[date], jobs: int
) -> Iterator[list[pd.DataFrame]]:
    """The forecasts of each day, in order, as they are made."""
    workers = max(1, min(jobs, len(days)))
    if workers == 1:
        for day in days:
            yield _forecast_day(dataset, forecasters, day)
        return
    # A fresh interpreter per worker: forking a process that already runs threads (the
    # numerical libraries start them) can deadlock.
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_start_worker,
        initargs=(dataset, forecasters),
    ) as pool:
        # A day at a time, so that a day that fails stops the rest: `map` then drops the days not
        # yet started, and only those under way are waited for.
        yield from pool.map(_forecast_day_alone, days)


def run_backtest(
    dataset: pd.DataFrame,
    forecasters: Sequence[Forecaster],
    days: Sequence[date],
    jobs: int = 1,
    progress: Callable[[int], None] = lambda done: None,
) -> pd.DataFrame:
    """Forecasts of every model for every hour of `days`, next to the actual price.

    With `jobs` above one, that many processes share the days; the result is the same as with
    one job. `progress` is told after each day how many are done. When a model fails, the run
    stops there, and the error carries a note with the model and the day.
    """
    if not forecasters or not days:
        raise BacktestError("a backtest needs at least one model and one day")
    present = set(dataset["local_date"])
    missing = [day for day in days if day not in present]
    if missing:
        raise BacktestError(
            f"the hourly table has no hours on {len(missing)} of the {len(days)} days, "
            f"the first is {missing[0]}"
        )
    frames: list[pd.DataFrame] = []
    for done, forecasts in enumerate(_each_day(dataset, forecasters, days, jobs), start=1):
        frames += forecasts
        progress(done)
    return pd.concat(frames, ignore_index=True)[list(RESULT_COLUMNS)]


def averaged(results: pd.DataFrame, models: Sequence[str], name: str) -> pd.DataFrame:
    """The mean of the forecasts of `models` in backtest results, as rows named `name`. An hour
    that one of them has no forecast for has none here."""
    require_models(results, models)
    forecasts = results.pivot(index="hour_utc", columns="model", values="forecast")
    mean = forecasts[list(models)].mean(axis=1, skipna=False)
    rows = results.loc[results["model"] == models[0]]
    return rows.assign(model=name, forecast=rows["hour_utc"].map(mean))


def save_run(folder: Path, results: pd.DataFrame, record: Mapping[str, object]) -> Path:
    """Write the forecasts and the run record into `folder`, both or neither."""

    def write(partial: Path) -> None:
        results.to_parquet(partial / "forecasts.parquet", index=False)
        text = json.dumps(record, indent=2, default=str) + "\n"
        (partial / "run.json").write_text(text, encoding="utf-8")

    return save_folder(folder, write)


def record_test_use(ledger: Path, entry: Mapping[str, object]) -> int:
    """Add a run that touched the test period to the ledger; returns how many came before it."""
    earlier = len(ledger.read_text(encoding="utf-8").splitlines()) if ledger.exists() else 0
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return earlier
