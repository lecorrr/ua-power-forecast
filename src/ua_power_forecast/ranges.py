"""Price ranges: five quantiles of each hour's price, from which the 50% and 90% ranges come.

A range family is five forecasts, one per quantile, named `<family>_q05` to `<family>_q95`:

- `naive`: the naive forecast plus that quantile of its own errors at the same clock hour over
  the last 56 days, the usual baseline for forecasts of ranges;
- `gbm`: the trees of `gbm.Gbm` fitted with the quantile loss, one model per quantile;
- `mlp`: the network of `networks.HourNetwork`, trained on the five quantiles at once.

`averaged_quantiles` makes a family of the mean of others, quantile by quantile (`gbm+mlp`).

`cap_aware_quantiles` makes a family respect the caps, as `cap_aware` does a point forecast:
each quantile kept within the hour's caps, the τ-quantile set to the maximum cap where the cap
classifier gives the hour at least 1 - τ of clearing there (that much probability then sits at
the cap, so the cap is the τ-quantile), and each hour's quantiles put back in order, since the
quantile models are fitted apart and can cross.

`calibrated` then makes the ranges hold the price as often as they claim, by conformalized
quantile regression (Romano, Patterson and Candes 2019): each day, each range is widened, or
narrowed, by how far the same ranges missed the price on the CALIBRATION_DAYS before it. Only
earlier days count, whose prices were known when the day's auction closed; a day with fewer
than half that many earlier days of forecasts gets no calibrated range, so a backtest also
forecasts the days before its first (`warm_up_days`).
"""

from __future__ import annotations

import warnings
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ua_power_forecast.backtest import averaged
from ua_power_forecast.baselines import BASELINES
from ua_power_forecast.cap_hits import CAP_AWARE_SUFFIX
from ua_power_forecast.cutoff import Information
from ua_power_forecast.evaluation import require_models
from ua_power_forecast.features import CLOCK_HOURS, daily_matrix

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
# The central ranges these quantiles give: coverage -> (lower, upper).
RANGES = {0.5: (0.25, 0.75), 0.9: (0.05, 0.95)}
CALIBRATED_SUFFIX = "+cqr"
# Four weeks. On the validation year four and eight weeks did about equally well; the shorter
# window follows a change, such as a raised cap, sooner.
CALIBRATION_DAYS = 28


def quantile_name(family: str, quantile: float) -> str:
    return f"{family}_q{round(quantile * 100):02d}"


def family_models(family: str) -> dict[float, str]:
    """The models of a range family, by quantile."""
    return {quantile: quantile_name(family, quantile) for quantile in QUANTILES}


@dataclass(frozen=True)
class NaiveQuantile:
    """The naive forecast plus the `quantile` of its errors at the same clock hour over the last
    `window` days; no forecast for an hour with errors on fewer than half those days."""

    name: str
    quantile: float
    window: int = 56

    def forecast(self, information: Information) -> np.ndarray:
        naive = BASELINES["naive"]
        prices = daily_matrix(information.history, "price_uah")
        day = information.day
        past = [day - timedelta(days=n) for n in range(self.window, 0, -1)]
        forecasts = prices.reindex([naive.source_day(past_day) for past_day in past])
        errors = prices.reindex(past).to_numpy() - forecasts.to_numpy()
        counted = (~np.isnan(errors)).sum(axis=0)
        with warnings.catch_warnings():
            # An hour without a single error gives NaN and a warning; it is left out below.
            warnings.simplefilter("ignore", RuntimeWarning)
            spread = np.nanquantile(errors, self.quantile, axis=0)
        point = prices.reindex([naive.source_day(day)]).to_numpy()[0]
        by_hour = pd.Series(
            np.where(counted >= self.window / 2, point + spread, np.nan), index=list(CLOCK_HOURS)
        )
        return information.target["local_hour"].map(by_hour).to_numpy(dtype=float)


def averaged_quantiles(results: pd.DataFrame, families: Sequence[str], name: str) -> pd.DataFrame:
    """The mean of several families' forecasts in backtest results, quantile by quantile, as the
    rows of a family called `name`."""
    means = [
        averaged(results, [quantile_name(family, q) for family in families], quantile_name(name, q))
        for q in QUANTILES
    ]
    return pd.concat(means, ignore_index=True)


def cap_aware_quantiles(results: pd.DataFrame, family: str, classifier: str) -> pd.DataFrame:
    """The quantile forecasts of `family` in backtest results made to respect the caps, as rows
    named `<family>_qNN+cap` (see the module's description). An hour without a forecast stays
    without one."""
    models = family_models(family)
    require_models(results, [*models.values(), classifier])
    probability = results.loc[results["model"] == classifier].set_index("hour_utc")["forecast"]
    hours = results.loc[results["model"] == models[QUANTILES[0]]].drop(
        columns=["model", "forecast"]
    )
    hours = hours.set_index("hour_utc")
    kept = pd.DataFrame(index=hours.index)
    for quantile, model in models.items():
        forecast = results.loc[results["model"] == model].set_index("hour_utc")["forecast"]
        forecast = forecast.reindex(hours.index)
        bounded = forecast.clip(lower=hours["cap_min_uah"], upper=hours["cap_max_uah"])
        likely = (probability.reindex(hours.index) >= 1 - quantile) & bounded.notna()
        kept[quantile] = bounded.where(~likely, hours["cap_max_uah"])
    complete = kept.notna().all(axis=1)
    kept.loc[complete] = np.sort(kept.loc[complete].to_numpy(), axis=1)
    rows = []
    for quantile, model in models.items():
        part = hours.assign(model=model + CAP_AWARE_SUFFIX, forecast=kept[quantile]).reset_index()
        rows.append(part[results.columns])
    return pd.concat(rows, ignore_index=True)


def _family_table(results: pd.DataFrame, family: Mapping[float, str]) -> pd.DataFrame:
    """One row per hour of the family's first model: its date, price and caps, and a column of
    forecasts per quantile."""
    first = results.loc[results["model"] == family[QUANTILES[0]]]
    table = first.set_index("hour_utc")[["local_date", "actual", "cap_max_uah", "cap_min_uah"]]
    for quantile, model in family.items():
        forecast = results.loc[results["model"] == model].set_index("hour_utc")["forecast"]
        table[quantile] = forecast.reindex(table.index)
    return table


def calibrated(
    results: pd.DataFrame, family: Mapping[float, str], window: int = CALIBRATION_DAYS
) -> pd.DataFrame:
    """The family's quantiles in backtest results calibrated as the module's description says,
    as rows named `<model>+cqr`, kept within the caps and in order; the median is unchanged."""
    require_models(results, family.values())
    table = _family_table(results, family)
    known = table.dropna(subset=["actual", *QUANTILES])
    out = pd.DataFrame(np.nan, index=table.index, columns=list(QUANTILES))
    for day in sorted(set(table["local_date"])):
        earlier = known.loc[(known["local_date"] >= day - timedelta(days=window))]
        earlier = earlier.loc[earlier["local_date"] < day]
        if earlier["local_date"].nunique() < window / 2:
            continue
        today = table["local_date"] == day
        out.loc[today, 0.5] = table.loc[today, 0.5]
        for coverage, (low, high) in RANGES.items():
            misses = np.maximum(earlier[low] - earlier["actual"], earlier["actual"] - earlier[high])
            level = min(1.0, coverage * (1 + 1 / len(misses)))
            widen = float(np.quantile(misses, level, method="higher"))
            out.loc[today, low] = table.loc[today, low] - widen
            out.loc[today, high] = table.loc[today, high] + widen
    out = out.clip(lower=table["cap_min_uah"], upper=table["cap_max_uah"], axis=0)
    complete = out.notna().all(axis=1)
    out.loc[complete] = np.sort(out.loc[complete].to_numpy(), axis=1)
    hours = results.loc[results["model"] == family[QUANTILES[0]]].set_index("hour_utc")
    rows = []
    for quantile, model in family.items():
        part = hours.assign(model=model + CALIBRATED_SUFFIX, forecast=out[quantile])
        rows.append(part.reset_index()[results.columns])
    return pd.concat(rows, ignore_index=True)


def warm_up_days(
    first_day: date, available: Collection[date], window: int = CALIBRATION_DAYS
) -> list[date]:
    """The days before `first_day` whose forecasts calibrate its ranges: as many of the `window`
    days before it as are `available`."""
    days = [first_day - timedelta(days=back) for back in range(window, 0, -1)]
    return [day for day in days if day in available]
