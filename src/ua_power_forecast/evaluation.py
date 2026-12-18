"""How far forecasts are from the prices, and whether one model beats another by more than chance.

Models are always compared on the same hours: those with a price and a forecast from every
model in the comparison.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import NormalDist

import numpy as np
import pandas as pd

from ua_power_forecast.errors import BacktestError

SCORE_COLUMNS = ("hours", "mae", "rmse", "smape", "rmae")


def common_hours(results: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """One row per hour with the price and a column per model, where every value is present."""
    missing = sorted(set(models) - set(results["model"]))
    if missing:
        raise BacktestError(f"no forecasts from {', '.join(missing)} in these results")
    hours = results.drop_duplicates("hour_utc").set_index("hour_utc")[["local_date", "actual"]]
    forecasts = results.pivot(index="hour_utc", columns="model", values="forecast")
    wide = hours.join(forecasts[list(models)])
    return wide.dropna(subset=["actual", *models])


def summary(results: pd.DataFrame, models: Sequence[str], baseline: str) -> pd.DataFrame:
    """MAE and RMSE in UAH/MWh, sMAPE in percent, and rMAE: MAE relative to the baseline's.

    sMAPE and rMAE are defined as in Lago et al. (2021). Every model is scored on the hours
    that all of them and the baseline cover.
    """
    compared = list(dict.fromkeys([*models, baseline]))
    wide = common_hours(results, compared)
    if wide.empty:
        raise BacktestError("no hour has a price and a forecast from every model")
    actual = wide["actual"].to_numpy()
    baseline_mae = float(np.mean(np.abs(wide[baseline].to_numpy() - actual)))
    rows = {}
    for model in models:
        forecast = wide[model].to_numpy()
        errors = forecast - actual
        mae = float(np.mean(np.abs(errors)))
        rows[model] = {
            "hours": len(wide),
            "mae": mae,
            "rmse": math.sqrt(float(np.mean(errors**2))),
            "smape": 100 * float(np.mean(2 * np.abs(errors) / (np.abs(actual) + np.abs(forecast)))),
            "rmae": mae / baseline_mae if baseline_mae > 0 else math.nan,
        }
    return pd.DataFrame.from_dict(rows, orient="index")[list(SCORE_COLUMNS)]


def diebold_mariano(results: pd.DataFrame, model_a: str, model_b: str) -> float:
    """One-sided p-value that `model_b` forecasts more accurately than `model_a`.

    The multivariate test of Lago et al. (2021) with absolute errors: each day counts once, by
    the difference of the two models' mean absolute errors that day, and the mean difference is
    tested against zero with a normal approximation. A small value means that model_b's
    advantage is unlikely to be chance.
    """
    wide = common_hours(results, [model_a, model_b])
    actual = wide["actual"]
    days = wide["local_date"]
    loss_a = (wide[model_a] - actual).abs().groupby(days).mean()
    loss_b = (wide[model_b] - actual).abs().groupby(days).mean()
    differences = (loss_a - loss_b).to_numpy()
    if differences.size < 2:
        raise BacktestError("a significance test needs at least two days")
    mean = float(differences.mean())
    variance = float(differences.var())
    if variance == 0:
        return 0.5 if mean == 0 else float(mean < 0)
    return 1.0 - NormalDist().cdf(mean / math.sqrt(variance / differences.size))
