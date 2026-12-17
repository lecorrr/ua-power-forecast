"""Calendar-month arithmetic shared by the downloaders."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ua_power_forecast.errors import ConfigError


@dataclass(frozen=True)
class Period:
    """The days to fetch, [since, until], and the day it is now in Kyiv."""

    since: date
    until: date
    today: date

    def __post_init__(self) -> None:
        if self.until < self.since:
            raise ConfigError(f"the period ends ({self.until}) before it starts ({self.since})")


def first_of_month(day: date) -> date:
    return day.replace(day=1)


def next_month(month: date) -> date:
    """The first day of the month after the one `month` falls in."""
    return date(month.year + month.month // 12, month.month % 12 + 1, 1)


def months_between(since: date, until: date) -> list[date]:
    """First days of every month that overlaps [since, until]."""
    if until < since:
        raise ConfigError(f"the period ends ({until}) before it starts ({since})")
    months = [first_of_month(since)]
    while next_month(months[-1]) <= until:
        months.append(next_month(months[-1]))
    return months
