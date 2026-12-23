"""A forecast for one delivery day, made the way `uapf backtest` scores the chosen models.

The chosen models are the quantile trees and the network that aims at the same quantiles. The
mean of the two is made cap-aware, with the cap classifier's probabilities, and calibrated
(`gbm+mlp+cap+cqr` in the backtest's tables), and the forecast is the median of those ranges. On
the validation year it scored an MAE of 791.5, as good as the 791.1 of `gbm+mlp+cap`, and unlike
that one it always lies inside its own ranges, which `gbm+mlp+cap` missed in 0.4% of the hours.
The trees alone (TREES_ONLY) do without PyTorch.

Calibrating needs the misses of the days before, so those days are forecast too, each from what
was known at its own auction close; a replayed past day gives the backtest's numbers exactly.

A forecast learns from every day before its own, the test year included, as a model in service
would. It shows no score for those days, so it is not a use of the test year.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from ua_power_forecast.backtest import Forecaster, run_backtest
from ua_power_forecast.cap_hits import CAP_AWARE_SUFFIX
from ua_power_forecast.contracts import KYIV
from ua_power_forecast.cutoff import auction_close
from ua_power_forecast.errors import ForecastError
from ua_power_forecast.features import MIN_DAYS
from ua_power_forecast.models import (
    AVERAGED_RANGES,
    CAP_CLASSIFIER,
    CAP_FORECASTERS,
    RANGE_FAMILIES,
)
from ua_power_forecast.ranges import (
    CALIBRATED_SUFFIX,
    CALIBRATION_DAYS,
    averaged_quantiles,
    calibrated,
    cap_aware_quantiles,
    family_models,
    warm_up_days,
)
from ua_power_forecast.store import save_folder

# The range families whose mean is the chosen forecast, and the one that needs no PyTorch.
CHOSEN_RANGES = AVERAGED_RANGES
TREES_ONLY = ("gbm_range",)


def _base(ranges: Sequence[str]) -> str:
    """The family these make in the backtest's tables: `gbm`, or `gbm+mlp` for their mean."""
    return "+".join(RANGE_FAMILIES[name][0] for name in ranges)


# The chosen ranges as the backtest's tables name them.
CHOSEN_FAMILY = f"{_base(CHOSEN_RANGES)}{CAP_AWARE_SUFFIX}{CALIBRATED_SUFFIX}"
# The weather forecasts every hour of a day has at its close: started two days ahead (cutoff).
WEATHER_FORECAST_SUFFIX = "__forecast_d2"
# The forecast's columns from the chosen quantiles, in the order a reader goes through them.
QUANTILE_COLUMNS = {
    "forecast_uah": 0.5,
    "low_50_uah": 0.25,
    "high_50_uah": 0.75,
    "low_90_uah": 0.05,
    "high_90_uah": 0.95,
}
COLUMNS = (
    "hour_utc",
    "local_time",
    *QUANTILE_COLUMNS,
    "p_max_cap",
    "max_cap_uah",
    "min_cap_uah",
)


@dataclass(frozen=True)
class DayForecast:
    """The forecast for one delivery day: one row per delivery hour, with the COLUMNS."""

    day: date
    hours: pd.DataFrame
    calibrated_on: list[date]  # the earlier days whose misses calibrated the ranges
    ranges: tuple[str, ...]  # the range families it is the mean of
    without_weather: dict[str, list[str]]  # what `hours_without_weather` found

    @property
    def models(self) -> dict[str, str]:
        """The settings of every model that made it, by name."""
        return {model.name: repr(model) for model in _models(self.ranges)}


def _models(ranges: Sequence[str]) -> list[Forecaster]:
    """The models behind a forecast from these range families, the cap classifier included."""
    quantiles = [model for name in ranges for model in RANGE_FAMILIES[name][1]]
    return [*quantiles, CAP_FORECASTERS[CAP_CLASSIFIER]]


def model_names(ranges: Sequence[str]) -> set[str]:
    """The names a forecast from these range families has in its record's `models`."""
    return {model.name for model in _models(ranges)}


def chosen_quantiles(ranges: Sequence[str] = CHOSEN_RANGES) -> dict[float, str]:
    """The names in backtest results of the quantiles a forecast is made of: gbm+mlp_q05+cap+cqr
    and so on. The forecast is the one for the median."""
    suffix = CAP_AWARE_SUFFIX + CALIBRATED_SUFFIX
    return {q: model + suffix for q, model in family_models(_base(ranges)).items()}


def missing_inputs(dataset: pd.DataFrame, day: date, today: date | None = None) -> list[str]:
    """What a forecast for `day` needs and the hourly table lacks, with how to get it: the
    day's hours, the Ukrainian prices of the day before, a weather forecast made two days ahead
    for each weather variable, and the maximum cap of every hour. Those weather forecasts are
    complete on the day before; asked for earlier, `today` tells when to come back for them."""
    hours = dataset.loc[dataset["local_date"] == day]
    if hours.empty:
        return [f"the hours of {day} in the hourly table"]
    missing = []
    before = day - timedelta(days=1)
    if dataset.loc[dataset["local_date"] == before, "price_uah"].isna().all():
        missing.append(f"the Ukrainian prices of {before} (`uapf fetch prices`, then `uapf build`)")
    weather = [column for column in dataset.columns if column.endswith(WEATHER_FORECAST_SUFFIX)]
    absent = [column for column in weather if hours[column].isna().all()]
    if not weather or absent:
        names = ", ".join(column.removesuffix(WEATHER_FORECAST_SUFFIX) for column in absent)
        how = (
            f": they come with `uapf fetch weather` on {before}, before the auction closes at "
            "12:00 Kyiv time"
            if today is not None and today < before
            else " (`uapf fetch weather`, then `uapf build`)"
        )
        missing.append(f"the weather forecasts for {day}{f' ({names})' if names else ''}{how}")
    if hours["cap_max_uah"].isna().any():
        missing.append(f"the maximum price cap of {day} (a rule in the caps table, or `--caps`)")
    return missing


def hours_without_weather(dataset: pd.DataFrame, day: date) -> dict[str, list[str]]:
    """The hours of `day`, in Kyiv time, that lack a weather forecast made two days ahead, by
    weather variable. The models forecast such an hour all the same, as they do in the backtest,
    but know less about it."""
    hours = dataset.loc[dataset["local_date"] == day]
    clock = hours["local_hour"].map("{:02d}:00".format)
    gaps = {
        column.removesuffix(WEATHER_FORECAST_SUFFIX): list(clock[hours[column].isna()])
        for column in dataset.columns
        if column.endswith(WEATHER_FORECAST_SUFFIX)
    }
    return {variable: missing for variable, missing in gaps.items() if missing}


def require_inputs(dataset: pd.DataFrame, day: date, today: date | None = None) -> None:
    """An error that names what `missing_inputs` finds, if anything."""
    missing = missing_inputs(dataset, day, today)
    if missing:
        raise ForecastError(f"the forecast for {day} needs " + "; ".join(missing))


def _hours_of(results: pd.DataFrame, day: date, chosen: dict[float, str]) -> pd.DataFrame:
    """The day's rows of backtest results as one row per hour with the COLUMNS."""
    rows = results.loc[results["local_date"] == day]
    wide = rows.pivot(index="hour_utc", columns="model", values="forecast")
    caps = rows.loc[rows["model"] == CAP_CLASSIFIER].set_index("hour_utc")
    table = pd.DataFrame(index=pd.DatetimeIndex(caps.index.sort_values()))
    table["local_time"] = pd.DatetimeIndex(table.index).tz_convert(KYIV)
    for column, quantile in QUANTILE_COLUMNS.items():
        table[column] = wide[chosen[quantile]]
    table["p_max_cap"] = wide[CAP_CLASSIFIER]
    table["max_cap_uah"] = caps["cap_max_uah"]
    table["min_cap_uah"] = caps["cap_min_uah"]
    return table.rename_axis("hour_utc").reset_index()[list(COLUMNS)]


def forecast_day(
    dataset: pd.DataFrame,
    day: date,
    *,
    ranges: tuple[str, ...] = CHOSEN_RANGES,
    jobs: int = 1,
    calibration_days: int = CALIBRATION_DAYS,
) -> DayForecast:
    """The forecast for delivery day `day` from the hourly table, which must run through it: the
    mean of the range families in `ranges`, made cap-aware and calibrated."""
    require_inputs(dataset, day)
    earlier = warm_up_days(day, set(dataset["local_date"]), calibration_days)
    results = run_backtest(dataset, _models(ranges), [*earlier, day], jobs=jobs)
    base = _base(ranges)
    if len(ranges) > 1:
        members = [RANGE_FAMILIES[name][0] for name in ranges]
        mean = averaged_quantiles(results, members, base)
        results = pd.concat([results, mean], ignore_index=True)
    aware = cap_aware_quantiles(results, base, CAP_CLASSIFIER)
    results = pd.concat([results, aware], ignore_index=True)
    aware_family = {q: model + CAP_AWARE_SUFFIX for q, model in family_models(base).items()}
    results = pd.concat(
        [results, calibrated(results, aware_family, calibration_days)], ignore_index=True
    )
    hours = _hours_of(results, day, chosen_quantiles(ranges))
    if hours.drop(columns="min_cap_uah").isna().any(axis=None):
        raise ForecastError(
            f"the models gave no forecast for some hours of {day}: they need {MIN_DAYS} "
            f"complete days of history, and the ranges at least {calibration_days / 2:g} "
            "earlier days with prices to calibrate on"
        )
    return DayForecast(day, hours, earlier, ranges, hours_without_weather(dataset, day))


def chance_text(probability: float) -> str:
    """A probability as a whole percentage, with <1% and >99% for those that round to 0 or 100."""
    if probability < 0.005:
        return "<1%"
    return ">99%" if probability > 0.995 else f"{probability:.0%}"


def _spans(hours: Sequence[str]) -> str:
    """Clock hours in order, with those that follow each other as one span."""
    spans: list[list[str]] = []
    for hour in hours:
        if spans and int(hour[:2]) - int(spans[-1][-1][:2]) <= 1:  # 03:00 repeats in October
            spans[-1].append(hour)
        else:
            spans.append([hour])
    return ", ".join(
        span[0] if span[0] == span[-1] else f"{span[0]} to {span[-1]}" for span in spans
    )


def _weather_lines(without_weather: dict[str, list[str]], *, replay: bool) -> list[str]:
    """What the forecast had to do without, and how to get it while there is still time."""
    by_hours: dict[tuple[str, ...], list[str]] = {}
    for variable, hours in without_weather.items():
        by_hours.setdefault(tuple(hours), []).append(variable)
    lines = [
        f"no weather forecast for {_spans(hours)}: {', '.join(variables)}"
        for hours, variables in by_hours.items()
    ]
    if lines and not replay:
        lines.append("to fill that in, fetch the weather and build again before the auction closes")
    return lines


def forecast_lines(forecast: DayForecast, now: datetime) -> list[str]:
    """The forecast as the command prints it, in Kyiv time and UAH/MWh. A forecast made after
    its auction closed says that it replays one."""
    close = auction_close(forecast.day).tz_convert(KYIV)
    replay = now >= close
    day = forecast.day
    lines = [
        f"forecast for {day:%A} {day.day} {day:%B %Y}; its auction "
        f"{'closed' if replay else 'closes'} on {close.day} {close:%B} at {close:%H:%M}, "
        "Kyiv time"
    ]
    if replay:
        lines.append("that is past, so this replays the forecast from what was known then")
    source = "the trees alone" if forecast.ranges == TREES_ONLY else "the trees and the network"
    lines += [
        f"from {source}, with ranges calibrated on the misses of "
        f"{len(forecast.calibrated_on)} earlier days; prices in UAH/MWh",
        *_weather_lines(forecast.without_weather, replay=replay),
        "",
        f"{'time':<10}{'forecast':>9}{'50% range':>20}{'90% range':>20}"
        f"{'at the cap':>12}{'max cap':>9}",
    ]
    hours = forecast.hours
    clock_change = len(hours) != 24
    for row in hours.to_dict(orient="records"):
        local = row["local_time"]
        time = f"{local:%H:%M}" + (f" {local:%Z}" if clock_change else "")
        middle = f"{row['low_50_uah']:,.0f} to {row['high_50_uah']:,.0f}"
        wide = f"{row['low_90_uah']:,.0f} to {row['high_90_uah']:,.0f}"
        lines.append(
            f"{time:<10}{row['forecast_uah']:>9,.0f}{middle:>20}{wide:>20}"
            f"{chance_text(float(row['p_max_cap'])):>12}{row['max_cap_uah']:>9,.0f}"
        )
    lines.append("at the cap: the chance that the hour clears at the maximum cap")
    return lines


def save_forecast(folder: Path, forecast: DayForecast, record: Mapping[str, object]) -> Path:
    """Write the forecast as CSV, prices rounded to the kopiyka, next to its record, both or
    neither."""
    table = forecast.hours.copy()
    prices = [*QUANTILE_COLUMNS, "max_cap_uah", "min_cap_uah"]
    table[prices] = table[prices].round(2)
    table["p_max_cap"] = table["p_max_cap"].round(4)

    def write(partial: Path) -> None:
        table.to_csv(partial / "forecast.csv", index=False)
        text = json.dumps(record, indent=2, default=str) + "\n"
        (partial / "forecast.json").write_text(text, encoding="utf-8")

    return save_folder(folder, write)
