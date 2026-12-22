"""How far forecasts are from the prices, how good probabilities of an event and ranges of prices
are, and whether one model beats another by more than chance.

Models are always compared on the same hours: those with a price and a forecast from every
model in the comparison.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from statistics import NormalDist

import numpy as np
import pandas as pd

from ua_power_forecast.errors import BacktestError

SCORE_COLUMNS = ("hours", "mae", "rmse", "smape", "rmae")
PROBABILITY_SCORE_COLUMNS = ("hours", "events", "brier", "log_loss", "bss")
# A family of quantile forecasts: its models by quantile. A range: its coverage and the quantiles
# of its ends, (0.05, 0.95) for 90%.
Family = Mapping[float, str]
Ranges = Mapping[float, tuple[float, float]]
# A probability of 0 or 1 that turns out wrong has an infinite log loss; for that score alone
# probabilities are kept this far from both ends.
LOG_LOSS_FLOOR = 1e-6


def require_models(results: pd.DataFrame, models: Collection[str]) -> None:
    """An error that names the models without forecasts in backtest results."""
    missing = sorted(set(models) - set(results["model"]))
    if missing:
        raise BacktestError(f"no forecasts from {', '.join(missing)} in these results")


def common_hours(
    results: pd.DataFrame, models: Sequence[str], with_columns: Sequence[str] = ()
) -> pd.DataFrame:
    """One row per hour with the price, `with_columns` and a column per model, where the price
    and every forecast are present."""
    require_models(results, models)
    hours = results.drop_duplicates("hour_utc").set_index("hour_utc")
    hours = hours[["local_date", "actual", *with_columns]]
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
    return dm_p_value((loss_a - loss_b).to_numpy())


def dm_p_value(differences: np.ndarray) -> float:
    """One-sided p-value that the second model's loss is lower, from the daily differences of
    the first model's loss minus the second's, with a normal approximation."""
    if differences.size < 2:
        raise BacktestError("a significance test needs at least two days")
    mean = float(differences.mean())
    variance = float(differences.var())
    if variance == 0:
        return 0.5 if mean == 0 else float(mean < 0)
    return 1.0 - NormalDist().cdf(mean / math.sqrt(variance / differences.size))


def _probabilities(events: pd.DataFrame, model: str) -> np.ndarray:
    values = events[model].to_numpy(dtype=float)
    if ((values < 0) | (values > 1)).any():
        raise BacktestError(f"{model} gave probabilities outside 0 to 1")
    return values


def probability_summary(events: pd.DataFrame, models: Sequence[str], baseline: str) -> pd.DataFrame:
    """Brier score, log loss and Brier skill score against the baseline's, for probabilities.

    `events` has one row per hour: `event`, 1 if it happened and 0 if not, and a column of
    probabilities per model, all present. The Brier score is the mean squared difference between
    probability and outcome; its skill score is the share of the baseline's that a model removes.
    """
    if events.empty:
        raise BacktestError("no hour has an outcome and a probability from every model")
    outcome = events["event"].to_numpy(dtype=float)
    baseline_brier = float(np.mean((_probabilities(events, baseline) - outcome) ** 2))
    rows = {}
    for model in models:
        probability = _probabilities(events, model)
        brier = float(np.mean((probability - outcome) ** 2))
        kept = np.clip(probability, LOG_LOSS_FLOOR, 1 - LOG_LOSS_FLOOR)
        log_loss = -float(np.mean(outcome * np.log(kept) + (1 - outcome) * np.log(1 - kept)))
        rows[model] = {
            "hours": len(events),
            "events": int(outcome.sum()),
            "brier": brier,
            "log_loss": log_loss,
            "bss": 1 - brier / baseline_brier if baseline_brier > 0 else math.nan,
        }
    return pd.DataFrame.from_dict(rows, orient="index")[list(PROBABILITY_SCORE_COLUMNS)]


def brier_diebold_mariano(events: pd.DataFrame, model_a: str, model_b: str) -> float:
    """One-sided p-value that `model_b`'s probabilities beat `model_a`'s: the test above with
    each day counted by the two models' mean Brier scores that day."""
    days = events["local_date"]
    loss_a = (events[model_a] - events["event"]).pow(2).groupby(days).mean()
    loss_b = (events[model_b] - events["event"]).pow(2).groupby(days).mean()
    return dm_p_value((loss_a - loss_b).to_numpy())


def reliability(events: pd.DataFrame, model: str, bins: int = 10) -> pd.DataFrame:
    """How often the event happened in the hours given each range of probabilities.

    Columns: `low` and `high`, the range; `hours`; `forecast`, the mean probability given; and
    `observed`, the share of those hours with the event. Ranges without hours are left out.
    """
    probability = _probabilities(events, model)
    frame = pd.DataFrame(
        {
            "bin": np.minimum((probability * bins).astype(int), bins - 1),
            "forecast": probability,
            "observed": events["event"].to_numpy(dtype=float),
        }
    )
    table = frame.groupby("bin").agg(
        hours=("forecast", "size"), forecast=("forecast", "mean"), observed=("observed", "mean")
    )
    table.insert(0, "high", (table.index + 1) / bins)
    table.insert(0, "low", table.index / bins)
    return table.reset_index(drop=True)


def pinball(forecast: np.ndarray, actual: np.ndarray, quantile: float) -> np.ndarray:
    """The pinball loss of quantile forecasts: the quantile times the shortfall when the price is
    above the forecast, and one minus it times the excess when it is below."""
    error = actual - forecast
    loss: np.ndarray = np.maximum(quantile * error, (quantile - 1) * error)
    return loss


def _pinball_by_hour(wide: pd.DataFrame, family: Family) -> np.ndarray:
    actual = wide["actual"].to_numpy(dtype=float)
    losses = [pinball(wide[model].to_numpy(dtype=float), actual, q) for q, model in family.items()]
    mean: np.ndarray = np.mean(losses, axis=0)
    return mean


def range_summary(
    results: pd.DataFrame, families: Mapping[str, Family], ranges: Ranges
) -> pd.DataFrame:
    """For each family of quantile forecasts, on the hours that every model forecast: how often
    each range held the price (`cover_50`) and how wide it was on average (`width_50`); its
    Winkler score, the width plus 2/alpha times any miss, alpha being one minus the coverage
    (`winkler_50`); and the pinball loss averaged over the family's quantiles (`pinball`)."""
    models = list(dict.fromkeys(model for family in families.values() for model in family.values()))
    wide = common_hours(results, models)
    if wide.empty:
        raise BacktestError("no hour has a price and a forecast from every range model")
    actual = wide["actual"].to_numpy(dtype=float)
    rows: dict[str, dict[str, float]] = {}
    for name, family in families.items():
        row = {"hours": float(len(wide))}
        for coverage, (low_q, high_q) in ranges.items():
            low = wide[family[low_q]].to_numpy(dtype=float)
            high = wide[family[high_q]].to_numpy(dtype=float)
            alpha = 1 - coverage
            miss = np.maximum(low - actual, 0) + np.maximum(actual - high, 0)
            label = f"{round(coverage * 100)}"
            row[f"cover_{label}"] = float(np.mean((low <= actual) & (actual <= high)))
            row[f"width_{label}"] = float(np.mean(high - low))
            row[f"winkler_{label}"] = float(np.mean(high - low + 2 / alpha * miss))
        row["pinball"] = float(np.mean(_pinball_by_hour(wide, family)))
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def pinball_diebold_mariano(results: pd.DataFrame, family_a: Family, family_b: Family) -> float:
    """One-sided p-value that family `b`'s quantiles beat family `a`'s: the test above with each
    day counted by the two families' mean pinball loss that day."""
    wide = common_hours(results, list(dict.fromkeys([*family_a.values(), *family_b.values()])))
    days = wide["local_date"]
    loss_a = pd.Series(_pinball_by_hour(wide, family_a), index=wide.index).groupby(days).mean()
    loss_b = pd.Series(_pinball_by_hour(wide, family_b), index=wide.index).groupby(days).mean()
    return dm_p_value((loss_a - loss_b).to_numpy())
