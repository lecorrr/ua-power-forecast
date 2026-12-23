"""The live record: forecasts saved before their auction closed, against the prices that came.

Replays of past days are left out. The backtest scores past days, and scoring replays here would
be a way to look at the test year that its ledger does not see.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterator
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ua_power_forecast.baselines import BASELINES
from ua_power_forecast.cutoff import information_at
from ua_power_forecast.models import NEURAL

COLUMNS = (
    "day",
    "created_utc",
    "source",
    "commit",
    "dirty",
    "hours",
    "mae",
    "naive_mae",
    "held_50",
    "held_90",
)


def _live(forecasts: Path) -> Iterator[tuple[Path, dict[str, Any]]]:
    """The folder and the record of every forecast saved before its auction closed, newest first."""
    for folder in sorted(forecasts.glob("*"), reverse=True):
        if folder.suffix == ".partial" or not (folder / "forecast.json").is_file():
            continue
        record = json.loads((folder / "forecast.json").read_text(encoding="utf-8"))
        if not record["replay"]:
            yield folder, record


def finished(forecasts: Path, day: date, models: Collection[str]) -> Path | None:
    """The newest live forecast for `day` that needs no other: made by these models, with a
    weather forecast for every hour."""
    for folder, record in _live(forecasts):
        same_models = set(record["models"]) == set(models)
        if record["day"] == str(day) and same_models and not record.get("hours_without_weather"):
            return folder
    return None


def _scores(table: pd.DataFrame, hourly: pd.DataFrame, day: date) -> dict[str, float]:
    """How a saved forecast did on the hours of `day` whose price is known."""
    known = hourly.loc[hourly["local_date"] == day]
    if known["price_uah"].isna().all():
        return {"hours": 0}
    naive = BASELINES["naive"].forecast(information_at(hourly, day))
    came = pd.DataFrame(
        {"price": known["price_uah"].to_numpy(), "naive": naive},
        index=pd.DatetimeIndex(known["hour_utc"]),
    )
    hours = table.set_index("hour_utc").join(came).dropna(subset=["price", "naive"])
    price = hours["price"]
    return {
        "hours": len(hours),
        "mae": float((hours["forecast_uah"] - price).abs().mean()),
        "naive_mae": float((hours["naive"] - price).abs().mean()),
        "held_50": float(price.between(hours["low_50_uah"], hours["high_50_uah"]).mean()),
        "held_90": float(price.between(hours["low_90_uah"], hours["high_90_uah"]).mean()),
    }


def live_forecasts(forecasts: Path, hourly: pd.DataFrame) -> pd.DataFrame:
    """One row per forecast saved before its auction closed, newest first: its day, when it was
    made, from what and by which commit, and its scores in the hours whose price has come, next
    to the naive forecast's error in the same hours. Until then it has no `hours` and no scores."""
    rows = []
    for folder, record in _live(forecasts):
        day = date.fromisoformat(record["day"])
        code = record.get("code") or {}
        table = pd.read_csv(folder / "forecast.csv", parse_dates=["hour_utc"])
        rows.append(
            {
                "day": day,
                "created_utc": pd.Timestamp(record["created_utc"]),
                "source": "trees + network" if set(NEURAL) & set(record["models"]) else "trees",
                "commit": code.get("git_commit"),
                "dirty": code.get("git_dirty"),
                **_scores(table, hourly, day),
            }
        )
    return pd.DataFrame(rows, columns=list(COLUMNS))


def overall(live: pd.DataFrame) -> dict[str, float]:
    """The scores over every day with prices, by the last forecast made before each close: the
    one there was to act on. Empty when no price has come yet."""
    last = live.loc[live["hours"] > 0].drop_duplicates("day")  # newest first
    if last.empty:
        return {}
    weights = last["hours"].to_numpy(dtype=float)
    scores = {
        name: float(np.average(last[name].to_numpy(dtype=float), weights=weights))
        for name in ("mae", "naive_mae", "held_50", "held_90")
    }
    return {"days": len(last), "hours": int(weights.sum()), **scores}
