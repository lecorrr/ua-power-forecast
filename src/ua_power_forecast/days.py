"""Kyiv delivery days: weekends, public holidays, martial law and the clock changes.

Under martial law, in force since 24 February 2022, public holidays are working days in Ukraine
(the law took effect for holidays from 15 March 2022), so a holiday no longer looks like a Sunday
to the power system. The `holidays` package lists days off under its public category and the
holidays that stay working days under its workday category; the calendar keeps both.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta

import holidays
import pandas as pd

from ua_power_forecast.contracts import KYIV
from ua_power_forecast.errors import ConfigError

MARTIAL_LAW_START = date(2022, 2, 24)


def hours_in_day(day: date) -> int:
    """23, 24 or 25: the length of the Kyiv day, measured in UTC so the clock change counts."""
    start = datetime.combine(day, time(0), tzinfo=KYIV).astimezone(UTC)
    end = datetime.combine(day + timedelta(days=1), time(0), tzinfo=KYIV).astimezone(UTC)
    return int((end - start).total_seconds() // 3600)


def build_calendar(since: date, until: date) -> pd.DataFrame:
    """One row per Kyiv date in [since, until]."""
    if until < since:
        raise ConfigError(f"the calendar ends ({until}) before it starts ({since})")
    years = range(since.year, until.year + 1)
    days_off = holidays.country_holidays("UA", years=years, language="en_US")
    working_holidays = holidays.country_holidays(
        "UA", years=years, language="en_US", categories=("workday",)
    )
    rows = []
    day = since
    while day <= until:
        name = days_off.get(day) or working_holidays.get(day)
        weekend = day.weekday() >= 5
        rows.append(
            {
                "date": day,
                "weekday": day.weekday(),
                "is_weekend": weekend,
                "holiday": name or "",
                "is_holiday": name is not None,
                "martial_law": day >= MARTIAL_LAW_START,
                "is_day_off": weekend or day in days_off,
                "hours_in_day": hours_in_day(day),
            }
        )
        day += timedelta(days=1)
    return pd.DataFrame(rows)
