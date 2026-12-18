"""Breaking down saved backtest runs: where each model's errors come from.

The exploration notebooks use these; nothing here fits a model except `mean_abs_shap`, which
refits the trees for the days it explains, exactly as the backtest did.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Literal

import pandas as pd

from ua_power_forecast.cap_hits import at_cap
from ua_power_forecast.cutoff import information_at
from ua_power_forecast.errors import BacktestError
from ua_power_forecast.evaluation import common_hours
from ua_power_forecast.gbm import Gbm

Breakdown = Literal["month", "hour", "at_cap"]


def find_run(backtests: Path, period: str, models: Sequence[str]) -> Path:
    """The newest saved run of `period` that scored every model, cap model and range family in
    `models`. Run folders are named by their UTC start time, so the last in name order is the
    newest."""
    for folder in sorted(backtests.glob(f"*-{period}"), reverse=True):
        record = json.loads((folder / "run.json").read_text())
        scored = {
            *record.get("scores", {}),
            *record.get("cap_scores", {}),
            *record.get("range_scores", {}),
        }
        if set(models) <= scored:
            return folder
    raise BacktestError(
        f"no saved {period} run in {backtests} scored {', '.join(models)}; run `uapf backtest`"
    )


def read_run(folder: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    """A saved run's forecasts and its record."""
    record: dict[str, object] = json.loads((folder / "run.json").read_text())
    return pd.read_parquet(folder / "forecasts.parquet"), record


def error_breakdown(
    results: pd.DataFrame, models: Sequence[str], by: Breakdown, baseline: str | None = "naive"
) -> pd.DataFrame:
    """Each model's MAE by month, by clock hour, or by whether the hour cleared at its maximum
    cap, on the hours every model (and the baseline) forecast. Divided by the baseline's MAE in
    the same group, unless `baseline` is None."""
    names = list(dict.fromkeys([*([baseline] if baseline else []), *models]))
    wide = common_hours(results, names, with_columns=("local_hour", "cap_max_uah"))
    if by == "month":
        groups = pd.to_datetime(wide["local_date"]).dt.to_period("M")
    elif by == "hour":
        groups = wide["local_hour"]
    else:
        hit = at_cap(wide["actual"].to_numpy(), wide["cap_max_uah"].to_numpy())
        groups = pd.Series(hit, index=wide.index).map({1.0: True, 0.0: False})
    errors = wide[names].sub(wide["actual"], axis=0).abs()
    mae = errors.groupby(groups.rename(by)).mean()
    if baseline is None:
        return mae[list(models)]
    return mae[list(models)].div(mae[baseline], axis=0)


def mean_abs_shap(model: Gbm, dataset: pd.DataFrame, days: Sequence[date]) -> pd.Series:
    """The mean absolute SHAP value of each of the model's inputs over every hour of `days`,
    largest first: how far each input moved the forecasts, whichever way."""
    tables = [model.explain(information_at(dataset, day)) for day in days]
    inputs = pd.concat(tables).drop(columns=["start", "expected", "forecast"])
    return inputs.abs().mean().sort_values(ascending=False)
