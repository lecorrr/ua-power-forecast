from __future__ import annotations

import json
from datetime import date

import pytest
import requests
import responses
from helpers import SleepLog, fixture_bytes

from ua_power_forecast.errors import SourceError
from ua_power_forecast.periods import Period
from ua_power_forecast.sources import nbu
from ua_power_forecast.sources.http import FetchOptions
from ua_power_forecast.store import DataStore

RATES = fixture_bytes("nbu/eur_2026.json")


def test_the_range_url_has_the_bare_json_flag() -> None:
    assert nbu.range_url(date(2026, 1, 1), date(2026, 3, 30)) == (
        "https://bank.gov.ua/NBU_Exchange/exchange_site?start=20260101&end=20260330"
        "&valcode=eur&sort=exchangedate&order=asc&json"
    )


def test_rates_are_per_euro_on_the_date_they_apply() -> None:
    rates = nbu.parse_rates(RATES)

    assert rates["date"].tolist() == [date(2026, 3, 27), date(2026, 3, 28), date(2026, 3, 30)]
    assert rates["eur_uah"].tolist() == [49.6812, 49.7234, 49.8015]


def test_rate_without_per_unit_field_is_divided_by_units() -> None:
    row = {"exchangedate": "02.01.2026", "cc": "EUR", "rate": 4972.34, "units": 100}

    assert nbu.parse_rates(json.dumps([row]).encode())["eur_uah"].tolist() == [49.7234]


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([{"exchangedate": "02.01.2026", "cc": "USD", "rate": 43.2}], "only EUR"),
        (
            [{"exchangedate": "2026-01-02", "cc": "EUR", "rate": 49.7}],
            "not a readable NBU rate list",
        ),
        ([{"exchangedate": "02.01.2026", "cc": "EUR"}], "not a readable NBU rate list"),
        ([{"exchangedate": "02.01.2026", "cc": "EUR", "rate": 0}], "not positive"),
    ],
)
def test_wrong_rate_lists_are_errors(rows: list[dict[str, object]], message: str) -> None:
    with pytest.raises(SourceError, match=message):
        nbu.parse_rates(json.dumps(rows).encode())


@responses.activate
def test_download_checks_the_answer() -> None:
    url = nbu.range_url(date(2026, 1, 1), date(2026, 3, 30))
    responses.get(url, body=RATES)
    responses.get(url, status=404)
    responses.get(url, body=b"<html/>")
    responses.get(url, body=b'{"error": "x"}')
    session = requests.Session()

    assert nbu.download_year(session, 2026, until=date(2026, 3, 30)) == RATES
    with pytest.raises(SourceError, match="HTTP 404"):
        nbu.download_year(session, 2026, until=date(2026, 3, 30))
    with pytest.raises(SourceError, match="not JSON"):
        nbu.download_year(session, 2026, until=date(2026, 3, 30))
    with pytest.raises(SourceError, match="expected a list"):
        nbu.download_year(session, 2026, until=date(2026, 3, 30))


@responses.activate
def test_fetch_keeps_settled_years(store: DataStore, sleep: SleepLog) -> None:
    store.write_raw(nbu.raw_key(2025), RATES, "nbu", {})
    responses.get(nbu.range_url(date(2026, 1, 1), date(2026, 3, 31)), body=RATES)

    period = Period(date(2025, 6, 1), date(2026, 3, 31), today=date(2026, 3, 30))
    report = nbu.fetch_rates(store, requests.Session(), period, FetchOptions(sleep=sleep))

    assert report.kept == ["nbu/eur/2025.json"]
    assert report.downloaded == ["nbu/eur/2026.json"]


def test_build_rates_merges_years_in_date_order(store: DataStore) -> None:
    store.write_raw("nbu/eur/2026.json", RATES, "nbu", {})
    store.write_raw(
        "nbu/eur/2025.json",
        json.dumps([{"exchangedate": "31.12.2025", "cc": "EUR", "rate": 49.5}]).encode(),
        "nbu",
        {},
    )

    rates = nbu.build_rates(store)

    assert rates["date"].iloc[0] == date(2025, 12, 31)
    assert len(rates) == 4


def test_build_rates_with_nothing_stored_is_empty(store: DataStore) -> None:
    assert nbu.build_rates(store).empty
