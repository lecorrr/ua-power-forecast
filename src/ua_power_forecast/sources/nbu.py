"""The National Bank of Ukraine's official euro rate, one request per calendar year.

The official rate is set on a business day and applies from the next one; the source lists it
under the date it applies to (`exchangedate`), which is the date used here. Days without an
entry (weekends, holidays) keep the last rate in the dataset builder.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime

import pandas as pd
import requests

from ua_power_forecast.contracts import RATE_COLUMNS
from ua_power_forecast.errors import SourceError
from ua_power_forecast.periods import Period
from ua_power_forecast.sources.http import FetchOptions, get_with_retry
from ua_power_forecast.store import DataStore

log = logging.getLogger(__name__)

SOURCE = "nbu"
RANGE_URL = "https://bank.gov.ua/NBU_Exchange/exchange_site"
CURRENCY = "EUR"
SETTLE_DAYS = 3


def raw_key(year: int) -> str:
    return f"{SOURCE}/{CURRENCY.lower()}/{year}.json"


def range_url(start: date, end: date) -> str:
    # The service wants a bare `json` flag, which `requests` cannot express as a parameter.
    return (
        f"{RANGE_URL}?start={start:%Y%m%d}&end={end:%Y%m%d}"
        f"&valcode={CURRENCY.lower()}&sort=exchangedate&order=asc&json"
    )


def download_year(
    session: requests.Session, year: int, until: date, sleep: Callable[[float], None] = time.sleep
) -> bytes:
    start, end = date(year, 1, 1), min(date(year, 12, 31), until)
    response = get_with_retry(session, range_url(start, end), sleep=sleep)
    if response.status_code != 200:
        raise SourceError(f"NBU euro rates for {year}: HTTP {response.status_code}")
    try:
        document = response.json()
    except ValueError as error:
        raise SourceError(f"NBU euro rates for {year}: the answer is not JSON") from error
    if not isinstance(document, list):
        raise SourceError(
            f"NBU euro rates for {year}: expected a list, got {type(document).__name__}"
        )
    return response.content


@dataclass
class FetchReport:
    downloaded: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)


def fetch_rates(
    store: DataStore,
    session: requests.Session,
    period: Period,
    options: FetchOptions = FetchOptions(),  # noqa: B008 (a frozen value object)
) -> FetchReport:
    report = FetchReport()
    for year in range(period.since.year, period.until.year + 1):
        key = raw_key(year)
        settled = date(year + 1, 1, SETTLE_DAYS) <= period.today
        if settled and not options.refresh and store.has_raw(key):
            report.kept.append(key)
            continue
        content = download_year(session, year, period.until, options.sleep)
        store.write_raw(key, content, SOURCE, {"year": str(year), "currency": CURRENCY})
        report.downloaded.append(key)
        log.info("%s: %s bytes", key, f"{len(content):,}")
        options.sleep(options.pause_s)
    return report


def parse_rates(content: bytes) -> pd.DataFrame:
    """date, eur_uah: hryvnias per euro, from the per-unit rate."""
    try:
        rows = json.loads(content)
        records = []
        for row in rows:
            if str(row.get("cc", CURRENCY)).upper() != CURRENCY:
                raise SourceError(f"expected only {CURRENCY} rates, got {row.get('cc')!r}")
            units = float(row.get("units", 1))
            rate = (
                float(row["rate_per_unit"])
                if "rate_per_unit" in row
                else float(row["rate"]) / units
            )
            day = datetime.strptime(row["exchangedate"], "%d.%m.%Y").date()  # noqa: DTZ007 (a date)
            records.append((day, rate))
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise SourceError(f"not a readable NBU rate list: {error}") from error
    frame = pd.DataFrame(records, columns=list(RATE_COLUMNS))
    if (frame["eur_uah"] <= 0).any():
        raise SourceError("the NBU rate list has a rate that is not positive")
    return frame


def build_rates(store: DataStore) -> pd.DataFrame:
    frames = [
        parse_rates(store.read_raw(key)) for key in store.raw_keys(f"{SOURCE}/{CURRENCY.lower()}")
    ]
    if not frames:
        return pd.DataFrame(columns=list(RATE_COLUMNS))
    rates = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date"], keep="last")
    return rates.sort_values("date", ignore_index=True)
