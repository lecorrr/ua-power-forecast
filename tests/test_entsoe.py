from __future__ import annotations

from datetime import date

import pandas as pd
import pytest
import requests
import responses
from entsoe.exceptions import NoMatchingDataError
from helpers import SleepLog, fixture_bytes

from ua_power_forecast.errors import ConfigError, SourceError
from ua_power_forecast.periods import Period
from ua_power_forecast.sources import entsoe
from ua_power_forecast.sources.http import FetchOptions
from ua_power_forecast.store import DataStore

UA_XML = fixture_bytes("entsoe/ua_ips_dst_uah.xml")
HU_XML = fixture_bytes("entsoe/hu_15min_a03.xml")
TOKEN = "11111111-2222-3333-4444-555555555555"


class FakeClient:
    """Answers query_day_ahead_prices from a table of (zone, month) -> document or exception."""

    def __init__(self, answers: dict[tuple[str, str], bytes | Exception]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, pd.Timestamp, pd.Timestamp]] = []

    def query_day_ahead_prices(
        self, country_code: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> str:
        self.calls.append((country_code, start, end))
        answer = self.answers.get((country_code, f"{start:%Y-%m}"), NoMatchingDataError())
        if isinstance(answer, Exception):
            raise answer
        return answer.decode("utf-8")


def http_error(status: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} Client Error", response=response)


def test_hourly_ukrainian_prices_cover_the_23_hour_spring_day() -> None:
    points = entsoe.parse_day_ahead(UA_XML)

    assert len(points) == 23
    assert points["start_utc"].iloc[0] == pd.Timestamp("2026-03-28T22:00Z")
    assert points["start_utc"].iloc[-1] == pd.Timestamp("2026-03-29T20:00Z")
    assert set(points["currency"]) == {"UAH"}
    assert points["price"].max() == 15000.0


def test_compressed_quarter_hours_are_expanded_before_hourly_means() -> None:
    hourly = entsoe.to_hourly("HU", entsoe.parse_day_ahead(HU_XML))

    # Positions 3 and 4 repeat 104, positions 6 and 7 repeat 90.
    assert hourly["price"].tolist() == [103.0, 95.0]
    assert hourly["points"].tolist() == [4, 4]
    assert hourly["expected_points"].tolist() == [4, 4]
    assert list(hourly.columns) == [
        "zone",
        "hour_utc",
        "price",
        "currency",
        "points",
        "expected_points",
    ]


def test_a_month_without_data_parses_to_no_points() -> None:
    points = entsoe.parse_day_ahead(entsoe.NO_DATA)

    assert points.empty
    assert list(points.columns) == ["start_utc", "price", "currency", "resolution_min"]
    assert entsoe.to_hourly("UA_IPS", points).empty


@pytest.mark.parametrize("document", [b"<html><body>maintenance</body></html>", b"not xml at all"])
def test_a_document_without_prices_is_an_error(document: bytes) -> None:
    with pytest.raises(SourceError, match="holds no price points"):
        entsoe.parse_day_ahead(document)


def test_two_different_prices_for_one_point_are_an_error() -> None:
    text = UA_XML.decode("utf-8")
    series = text[text.index("<TimeSeries>") : text.index("</TimeSeries>") + len("</TimeSeries>")]
    changed = series.replace(
        "<price.amount>3100.00</price.amount>", "<price.amount>3999.00</price.amount>"
    )
    document = text.replace(series, series + changed).encode("utf-8")

    with pytest.raises(SourceError, match="two different prices"):
        entsoe.parse_day_ahead(document)


def test_the_finer_resolution_wins_where_an_hour_has_both() -> None:
    hour = pd.Timestamp("2026-03-29T00:00Z")
    points = pd.DataFrame(
        {
            "start_utc": [
                hour,
                hour,
                hour + pd.Timedelta(minutes=15),
                hour + pd.Timedelta(minutes=30),
                hour + pd.Timedelta(minutes=45),
            ],
            "price": [500.0, 100.0, 110.0, 120.0, 130.0],
            "currency": ["EUR"] * 5,
            "resolution_min": [60, 15, 15, 15, 15],
        }
    )

    hourly = entsoe.to_hourly("PL", points)

    assert hourly["price"].tolist() == [115.0]
    assert hourly["points"].tolist() == [4]


def test_two_currencies_in_one_hour_are_an_error() -> None:
    hour = pd.Timestamp("2026-03-29T00:00Z")
    points = pd.DataFrame(
        {
            "start_utc": [hour, hour + pd.Timedelta(minutes=30)],
            "price": [1.0, 2.0],
            "currency": ["EUR", "UAH"],
            "resolution_min": [30, 30],
        }
    )

    with pytest.raises(SourceError, match="two currencies"):
        entsoe.to_hourly("UA_IPS", points)


def test_download_asks_for_whole_utc_months() -> None:
    client = FakeClient({("UA_IPS", "2026-03"): UA_XML})

    assert entsoe.download_month(client, "UA_IPS", date(2026, 3, 1)) == UA_XML
    assert client.calls == [
        ("UA_IPS", pd.Timestamp("2026-03-01T00:00Z"), pd.Timestamp("2026-04-01T00:00Z"))
    ]


def test_download_of_december_ends_in_january() -> None:
    client = FakeClient({})

    assert entsoe.download_month(client, "HU", date(2025, 12, 1)) == entsoe.NO_DATA
    assert client.calls[0][2] == pd.Timestamp("2026-01-01T00:00Z")


def test_rate_limits_and_outages_are_retried_with_growing_waits(sleep: SleepLog) -> None:
    class Flaky(FakeClient):
        def query_day_ahead_prices(
            self, country_code: str, start: pd.Timestamp, end: pd.Timestamp
        ) -> str:
            self.calls.append((country_code, start, end))
            if len(self.calls) < 3:
                raise http_error(429 if len(self.calls) == 1 else 503)
            return HU_XML.decode("utf-8")

    client = Flaky({})

    assert entsoe.download_month(client, "HU", date(2026, 3, 1), sleep=sleep) == HU_XML
    assert sleep.waits == [5.0, 10.0]


def test_answers_that_entsoe_py_gives_up_on_are_retried_as_well(sleep: SleepLog) -> None:
    class Gateway(FakeClient):
        def query_day_ahead_prices(
            self, country_code: str, start: pd.Timestamp, end: pd.Timestamp
        ) -> str:
            self.calls.append((country_code, start, end))
            if len(self.calls) < 3:
                raise http_error(599 if len(self.calls) == 1 else 527)
            return HU_XML.decode("utf-8")

    assert entsoe.download_month(Gateway({}), "PL", date(2025, 12, 1), sleep=sleep) == HU_XML
    assert sleep.waits == [5.0, 10.0]


def test_other_http_errors_fail_at_once_and_persistent_outages_fail_in_the_end(
    sleep: SleepLog,
) -> None:
    with pytest.raises(SourceError, match="401"):
        entsoe.download_month(
            FakeClient({("HU", "2026-03"): http_error(401)}), "HU", date(2026, 3, 1), sleep=sleep
        )
    assert sleep.waits == []

    with pytest.raises(SourceError, match="503"):
        entsoe.download_month(
            FakeClient({("HU", "2026-03"): http_error(503)}), "HU", date(2026, 3, 1), sleep=sleep
        )
    assert len(sleep.waits) == 3


@pytest.mark.parametrize(
    "failure",
    [
        requests.ReadTimeout("Read timed out. (read timeout=60)"),
        requests.ConnectionError("Connection aborted."),
    ],
    ids=["no answer in time", "dropped connection"],
)
def test_an_answer_that_never_comes_is_retried_like_an_outage(
    sleep: SleepLog, failure: Exception
) -> None:
    class Slow(FakeClient):
        def query_day_ahead_prices(
            self, country_code: str, start: pd.Timestamp, end: pd.Timestamp
        ) -> str:
            self.calls.append((country_code, start, end))
            if len(self.calls) < 3:
                raise failure
            return HU_XML.decode("utf-8")

    assert entsoe.download_month(Slow({}), "PL", date(2024, 5, 1), sleep=sleep) == HU_XML
    assert sleep.waits == [5.0, 10.0]


def test_a_source_that_never_answers_fails_in_the_end_naming_zone_and_month(
    sleep: SleepLog,
) -> None:
    timeout = requests.ReadTimeout("Read timed out. (read timeout=60)")
    client = FakeClient({("PL", "2024-05"): timeout})

    with pytest.raises(SourceError, match=r"ENTSO-E prices for PL 2024-05: .*Read timed out"):
        entsoe.download_month(client, "PL", date(2024, 5, 1), sleep=sleep)
    assert len(client.calls) == 4
    assert sleep.waits == [5.0, 10.0, 20.0]


def test_fetch_keeps_settled_months_and_downloads_the_rest(
    store: DataStore, sleep: SleepLog
) -> None:
    store.write_raw(entsoe.raw_key("UA_IPS", date(2026, 1, 1)), b"old", "entsoe", {})
    store.write_raw(entsoe.raw_key("UA_IPS", date(2026, 3, 1)), b"old", "entsoe", {})
    client = FakeClient({("UA_IPS", "2026-02"): UA_XML, ("UA_IPS", "2026-03"): UA_XML})

    period = Period(date(2026, 1, 15), date(2026, 3, 31), today=date(2026, 3, 30))
    report = entsoe.fetch_prices(store, client, ["UA_IPS"], period, FetchOptions(sleep=sleep))

    assert report.kept == ["entsoe/UA_IPS/2026-01.xml"]
    # February is not stored yet; March is stored but not settled, so it is fetched again.
    assert report.downloaded == ["entsoe/UA_IPS/2026-02.xml", "entsoe/UA_IPS/2026-03.xml"]
    assert store.read_raw("entsoe/UA_IPS/2026-03.xml") == UA_XML
    assert store.records()["raw/entsoe/UA_IPS/2026-02.xml"].params == {
        "zone": "UA_IPS",
        "month": "2026-02",
        "document": "A44",
    }


def test_refresh_downloads_settled_months_and_records_empty_ones(
    store: DataStore, sleep: SleepLog
) -> None:
    store.write_raw(entsoe.raw_key("HU", date(2026, 1, 1)), b"old", "entsoe", {})

    period = Period(date(2026, 1, 1), date(2026, 1, 31), today=date(2026, 3, 30))
    options = FetchOptions(refresh=True, sleep=sleep)
    report = entsoe.fetch_prices(store, FakeClient({}), ["HU"], period, options)

    assert report.empty == ["entsoe/HU/2026-01.xml"]
    assert store.read_raw("entsoe/HU/2026-01.xml") == entsoe.NO_DATA


def test_build_prices_joins_zones_and_lets_the_later_download_win(store: DataStore) -> None:
    store.write_raw("entsoe/UA_IPS/2026-03.xml", UA_XML, "entsoe", {})
    revised = UA_XML.replace(
        b"<price.amount>3100.00</price.amount>", b"<price.amount>3150.00</price.amount>"
    )
    store.write_raw("entsoe/UA_IPS/2026-04.xml", revised, "entsoe", {})
    store.write_raw("entsoe/HU/2026-03.xml", HU_XML, "entsoe", {})
    store.write_raw("entsoe/PL/2026-03.xml", entsoe.NO_DATA, "entsoe", {})

    prices = entsoe.build_prices(store, ["UA_IPS", "HU", "PL"])

    assert prices.groupby("zone").size().to_dict() == {"HU": 2, "UA_IPS": 23}
    first = prices[
        (prices["zone"] == "UA_IPS") & (prices["hour_utc"] == pd.Timestamp("2026-03-28T22:00Z"))
    ]
    assert first["price"].tolist() == [3150.0]


def test_build_prices_with_nothing_stored_is_empty(store: DataStore) -> None:
    assert entsoe.build_prices(store, ["UA_IPS"]).empty


def test_a_client_needs_a_token() -> None:
    with pytest.raises(ConfigError, match="token is empty"):
        entsoe.make_client("   ")
    assert entsoe.make_client(f" {TOKEN} ").api_key == TOKEN


@responses.activate
def test_the_real_client_reads_documents_and_the_no_data_answer() -> None:
    url = "https://web-api.tp.entsoe.eu/api"
    responses.get(url, body=UA_XML, content_type="text/xml")
    responses.get(url, body=fixture_bytes("entsoe/no_data.xml"), content_type="text/xml")
    client = entsoe.make_client(TOKEN, session=requests.Session())

    assert entsoe.download_month(client, "UA_IPS", date(2026, 3, 1)) == UA_XML
    assert entsoe.download_month(client, "UA_IPS", date(2021, 1, 1)) == entsoe.NO_DATA
    sent = responses.calls[0].request.url or ""
    assert "documentType=A44" in sent
    assert "in_Domain=10Y1001C--000182" in sent
    assert "periodStart=202603010000" in sent


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        ({"status": 401, "body": "Unauthorized"}, "does not accept the token (HTTP 401)"),
        ({"status": 400, "body": "Bad request"}, "400 Client Error"),
        # What requests says when it cannot connect, the address with the token in it included.
        (
            {"body": requests.ConnectionError(f"exceeded with url: /api?securityToken={TOKEN}")},
            "no answer after 4 tries",
        ),
    ],
    ids=["refused", "http error", "no connection"],
)
@responses.activate
def test_the_token_never_appears_in_an_error(
    sleep: SleepLog,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    answer: dict[str, object],
    message: str,
) -> None:
    monkeypatch.setattr("entsoe.decorators.sleep", sleep)
    responses.get("https://web-api.tp.entsoe.eu/api", **answer)
    client = entsoe.make_client(TOKEN, session=requests.Session())

    with pytest.raises(SourceError) as caught:
        entsoe.download_month(client, "UA_IPS", date(2026, 3, 1), sleep=sleep)

    assert message in str(caught.value)
    assert TOKEN not in str(caught.value) + caplog.text


def test_a_document_with_a_broken_period_is_an_error() -> None:
    broken = UA_XML.replace(b"<start>2026-03-28T22:00Z</start>", b"<start>yesterday</start>")

    with pytest.raises(SourceError, match="not a readable ENTSO-E price document"):
        entsoe.parse_day_ahead(broken)
