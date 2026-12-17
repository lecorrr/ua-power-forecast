"""The regulator's price caps (граничні ціни) on the day-ahead market, from data/price_caps.csv.

NEURC (НКРЕКП) sets a maximum and a minimum price, sometimes different by hour of the day, and
changes them several times a year. Prices pile up at the maximum in tight hours, so the cap is
both a data check and a feature. Each row cites the decision or report it comes from; a period
with no row has unknown caps (NaN), never a guessed value.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import date
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd

from ua_power_forecast.errors import ConfigError

FIELDS = (
    "valid_from",
    "valid_until",
    "market",
    "hour_from",
    "hour_to",
    "max_uah",
    "min_uah",
    "source",
    "note",
)
MARKETS = frozenset({"DAM"})


@dataclass(frozen=True)
class CapRule:
    valid_from: date
    valid_until: date | None  # exclusive; None while the rule is in force
    market: str
    hour_from: int  # Kyiv clock hours, [hour_from, hour_to)
    hour_to: int
    max_uah: float | None
    min_uah: float | None
    source: str

    def covers_dates(self, other: CapRule) -> bool:
        ends_after_other_starts = self.valid_until is None or self.valid_until > other.valid_from
        starts_before_other_ends = other.valid_until is None or self.valid_from < other.valid_until
        return ends_after_other_starts and starts_before_other_ends

    def covers_hours(self, other: CapRule) -> bool:
        return self.hour_from < other.hour_to and other.hour_from < self.hour_to


def _optional_float(text: str, line: int, name: str) -> float | None:
    if not text.strip():
        return None
    try:
        return float(text)
    except ValueError:
        raise ConfigError(f"price caps line {line}: {name} {text!r} is not a number") from None


def _parse_row(row: dict[str, str], line: int) -> CapRule:
    try:
        rule = CapRule(
            valid_from=date.fromisoformat(row["valid_from"]),
            valid_until=date.fromisoformat(row["valid_until"])
            if row["valid_until"].strip()
            else None,
            market=row["market"].strip(),
            hour_from=int(row["hour_from"]),
            hour_to=int(row["hour_to"]),
            max_uah=_optional_float(row["max_uah"], line, "max_uah"),
            min_uah=_optional_float(row["min_uah"], line, "min_uah"),
            source=row["source"].strip(),
        )
    except (KeyError, ValueError) as error:
        raise ConfigError(f"price caps line {line}: {error}") from None
    problems = []
    if rule.market not in MARKETS:
        problems.append(f"unknown market {rule.market!r}")
    if not 0 <= rule.hour_from < rule.hour_to <= 24:
        problems.append(f"hours {rule.hour_from}-{rule.hour_to} are not a range within 0-24")
    if rule.valid_until is not None and rule.valid_until <= rule.valid_from:
        problems.append("valid_until is not after valid_from")
    if rule.max_uah is not None and rule.min_uah is not None and rule.min_uah >= rule.max_uah:
        problems.append("min_uah is not below max_uah")
    if not rule.source.startswith("https://"):
        problems.append("every cap needs an https source")
    if problems:
        raise ConfigError(f"price caps line {line}: {'; '.join(problems)}")
    return rule


def default_caps_text() -> str:
    """The cap history shipped with the package (src/ua_power_forecast/data/price_caps.csv)."""
    return files("ua_power_forecast").joinpath("data/price_caps.csv").read_text(encoding="utf-8")


def load_caps(path: Path | None = None) -> list[CapRule]:
    """The rules in `path`, or the shipped history when no path is given."""
    try:
        text = path.read_text(encoding="utf-8") if path is not None else default_caps_text()
    except OSError as error:
        raise ConfigError(f"cannot read the price caps file {path}: {error}") from error
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if tuple(reader.fieldnames or ()) != FIELDS:
        raise ConfigError(f"{path or 'price_caps.csv'}: the header must be {','.join(FIELDS)}")
    rules = [_parse_row(row, line) for line, row in enumerate(reader, start=2)]
    for index, rule in enumerate(rules):
        for other in rules[index + 1 :]:
            if (
                rule.market == other.market
                and rule.covers_dates(other)
                and rule.covers_hours(other)
            ):
                raise ConfigError(
                    f"{path or 'price_caps.csv'}: the caps from {rule.valid_from} "
                    f"and {other.valid_from} overlap"
                )
    return rules


def caps_for(
    rules: list[CapRule], local_dates: pd.Series, local_hours: pd.Series, market: str = "DAM"
) -> pd.DataFrame:
    """cap_max_uah and cap_min_uah for each Kyiv date and clock hour; NaN where no rule applies."""
    dates = pd.to_datetime(local_dates).dt.date.to_numpy()
    hours = local_hours.to_numpy()
    cap_max = np.full(len(dates), np.nan)
    cap_min = np.full(len(dates), np.nan)
    for rule in (r for r in rules if r.market == market):
        in_force = dates >= rule.valid_from
        if rule.valid_until is not None:
            in_force &= dates < rule.valid_until
        mask = in_force & (hours >= rule.hour_from) & (hours < rule.hour_to)
        if rule.max_uah is not None:
            cap_max[mask] = rule.max_uah
        if rule.min_uah is not None:
            cap_min[mask] = rule.min_uah
    return pd.DataFrame({"cap_max_uah": cap_max, "cap_min_uah": cap_min}, index=local_dates.index)
