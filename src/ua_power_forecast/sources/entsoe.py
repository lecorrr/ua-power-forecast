"""ENTSO-E day-ahead prices: one XML download per zone and month, parsed into hourly prices.

The XML is parsed with entsoe-py, which also expands ENTSO-E's compressed curves (curve type
A03 leaves out points that repeat the previous price). Since 1 October 2025 the EU markets
publish 15-minute prices; each hour here is the mean of its points, and the number of points
is kept so an incomplete hour is visible.
"""

from __future__ import annotations

import logging
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Protocol

import pandas as pd
import requests
from bs4 import XMLParsedAsHTMLWarning
from entsoe.entsoe import EntsoeRawClient
from entsoe.exceptions import NoMatchingDataError
from entsoe.parsers import parse_prices

from ua_power_forecast.contracts import PRICE_COLUMNS
from ua_power_forecast.errors import ConfigError, SourceError
from ua_power_forecast.periods import Period, months_between, next_month
from ua_power_forecast.sources.http import RETRY_STATUSES, FetchOptions, RetryPolicy
from ua_power_forecast.store import DataStore

log = logging.getLogger(__name__)

SOURCE = "entsoe"
DOCUMENT_TYPE = "A44"  # day-ahead prices
NO_DATA = (
    b"NO_MATCHING_DATA\n"  # stored for months ENTSO-E has nothing for, so they are not asked again
)
RESOLUTION_MINUTES = {"15min": 15, "30min": 30, "60min": 60}
# A finished month is kept as it is once this many days have passed, which leaves time for late
# publications and corrections.
SETTLE_DAYS = 2


class DayAheadClient(Protocol):
    def query_day_ahead_prices(
        self, country_code: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> str:
        """The A44 document for the zone and period, or NoMatchingDataError when there is none."""
        ...


def make_client(token: str, session: requests.Session | None = None) -> EntsoeRawClient:
    if not token.strip():
        raise ConfigError(
            "the ENTSO-E token is empty: save one with `uapf token`, set ENTSOE_API_TOKEN or enter "
            "it when asked"
        )
    return EntsoeRawClient(
        api_key=token.strip(), session=session, retry_count=3, retry_delay=10, timeout=60
    )


def raw_key(zone: str, month: date) -> str:
    return f"{SOURCE}/{zone}/{month:%Y-%m}.xml"


ENTSOE_RETRY = RetryPolicy(attempts=4, backoff_s=5.0)
# entsoe-py also counts 527 and 599, its gateway's timeouts, as worth trying again.
ENTSOE_RETRY_STATUSES = RETRY_STATUSES | {527, 599}


def download_month(
    client: DayAheadClient,
    zone: str,
    month: date,
    *,
    policy: RetryPolicy = ENTSOE_RETRY,
    sleep: Callable[[float], None] = time.sleep,
) -> bytes:
    """The month's A44 document as bytes, or NO_DATA when ENTSO-E has no prices for it."""
    start = pd.Timestamp(datetime(month.year, month.month, 1, tzinfo=UTC))
    following = next_month(month)
    end = pd.Timestamp(datetime(following.year, following.month, 1, tzinfo=UTC))
    for attempt in range(1, policy.attempts + 1):
        try:
            return client.query_day_ahead_prices(zone, start=start, end=end).encode("utf-8")
        except NoMatchingDataError:
            return NO_DATA
        except requests.HTTPError as error:
            status = error.response.status_code if error.response is not None else None
            if status == 401:
                raise SourceError(
                    "ENTSO-E does not accept the token (HTTP 401): make a new one under My Account "
                    "on its site and save it with `uapf token`"
                ) from None
            if status not in ENTSOE_RETRY_STATUSES or attempt == policy.attempts:
                raise SourceError(f"ENTSO-E prices for {zone} {month:%Y-%m}: {error}") from None
            reason = f"answered HTTP {status}"
        except (requests.Timeout, requests.ConnectionError) as error:
            # entsoe-py retries a dropped connection three times but never an answer that does
            # not come; both are the server being busy, and both get the outage treatment.
            if attempt == policy.attempts:
                raise SourceError(
                    f"ENTSO-E prices for {zone} {month:%Y-%m}: no answer after "
                    f"{policy.attempts} tries ({error}); run the command again later"
                ) from None
            reason = "did not answer" if isinstance(error, requests.Timeout) else "dropped us"
        wait_s = policy.wait_s(attempt)
        log.warning(
            "ENTSO-E %s for %s %s; retrying in %.0f s", reason, zone, f"{month:%Y-%m}", wait_s
        )
        sleep(wait_s)
    raise AssertionError("unreachable: the loop returns or raises")  # pragma: no cover


@dataclass
class FetchReport:
    downloaded: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)
    empty: list[str] = field(default_factory=list)


def fetch_prices(
    store: DataStore,
    client: DayAheadClient,
    zones: Sequence[str],
    period: Period,
    options: FetchOptions = FetchOptions(),  # noqa: B008 (a frozen value object)
) -> FetchReport:
    """Downloads every zone-month in the period that is not already stored and settled."""
    report = FetchReport()
    for zone in zones:
        for month in months_between(period.since, period.until):
            key = raw_key(zone, month)
            settled = next_month(month) + timedelta(days=SETTLE_DAYS) <= period.today
            if settled and not options.refresh and store.has_raw(key):
                report.kept.append(key)
                continue
            content = download_month(client, zone, month, sleep=options.sleep)
            store.write_raw(
                key,
                content,
                SOURCE,
                {"zone": zone, "month": f"{month:%Y-%m}", "document": DOCUMENT_TYPE},
            )
            empty = content == NO_DATA
            (report.empty if empty else report.downloaded).append(key)
            log.info("%s: %s", key, "no data" if empty else f"{len(content):,} bytes")
            options.sleep(options.pause_s)
    return report


def parse_day_ahead(document: bytes) -> pd.DataFrame:
    """Points of one A44 document: start_utc, price, currency, resolution_min."""
    columns = ["start_utc", "price", "currency", "resolution_min"]
    if document == NO_DATA:
        return pd.DataFrame(
            {
                name: pd.Series(dtype=dtype)
                for name, dtype in zip(
                    columns, ["datetime64[ns, UTC]", "float64", "str", "int64"], strict=True
                )
            }
        )
    try:
        with warnings.catch_warnings():
            # entsoe-py reads the XML with BeautifulSoup's HTML parser on purpose; the warning
            # about that choice says nothing about the document.
            warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
            by_resolution = parse_prices(document.decode("utf-8"), include_currency=True)
    except (AttributeError, ValueError, TypeError) as error:
        raise SourceError(f"not a readable ENTSO-E price document: {error}") from error
    frames = []
    for resolution, frame in by_resolution.items():
        if frame is None or len(frame) == 0:
            continue
        index = pd.DatetimeIndex(frame.index).tz_convert("UTC")
        frames.append(
            pd.DataFrame(
                {
                    "start_utc": index,
                    "price": frame["Price"].to_numpy(dtype="float64"),
                    "currency": frame["Currency"].astype("str").to_numpy(),
                    "resolution_min": RESOLUTION_MINUTES[resolution],
                }
            )
        )
    if not frames:
        raise SourceError("the ENTSO-E document holds no price points")
    points = pd.concat(frames, ignore_index=True).drop_duplicates()
    clashes = points.duplicated(subset=["start_utc", "resolution_min"], keep=False)
    if clashes.any():
        first = points.loc[clashes, "start_utc"].iloc[0]
        raise SourceError(f"the ENTSO-E document has two different prices for {first}")
    return points.sort_values(["start_utc", "resolution_min"], ignore_index=True)


def to_hourly(zone: str, points: pd.DataFrame) -> pd.DataFrame:
    """Hourly mean prices; where an hour has points at two resolutions, the finer one is used."""
    if points.empty:
        return pd.DataFrame(columns=list(PRICE_COLUMNS))
    frame = points.assign(hour_utc=points["start_utc"].dt.floor("h"))
    finest = frame.groupby("hour_utc")["resolution_min"].transform("min")
    frame = frame[frame["resolution_min"] == finest]
    currencies = frame.groupby("hour_utc")["currency"].nunique()
    if (currencies > 1).any():
        raise SourceError(
            f"{zone} has prices in two currencies within the hour {currencies.idxmax()}"
        )
    hourly = (
        frame.groupby("hour_utc")
        .agg(
            price=("price", "mean"),
            currency=("currency", "first"),
            points=("price", "size"),
            resolution_min=("resolution_min", "first"),
        )
        .reset_index()
    )
    hourly["expected_points"] = 60 // hourly["resolution_min"]
    hourly["zone"] = zone
    return hourly[list(PRICE_COLUMNS)]


def build_prices(store: DataStore, zones: Sequence[str]) -> pd.DataFrame:
    """Hourly prices of every zone from the stored downloads, in the PRICE_COLUMNS layout."""
    frames = []
    for zone in zones:
        documents = [
            parse_day_ahead(store.read_raw(key)) for key in store.raw_keys(f"{SOURCE}/{zone}")
        ]
        non_empty = [document for document in documents if not document.empty]
        if not non_empty:
            log.warning("no stored ENTSO-E prices for %s", zone)
            continue
        # Neighbouring months overlap by a day; the later download wins.
        points = pd.concat(non_empty, ignore_index=True).drop_duplicates(
            subset=["start_utc", "resolution_min"], keep="last"
        )
        frames.append(to_hourly(zone, points))
    if not frames:
        return pd.DataFrame(columns=list(PRICE_COLUMNS))
    return pd.concat(frames, ignore_index=True).sort_values(["zone", "hour_utc"], ignore_index=True)
