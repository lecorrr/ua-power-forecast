from __future__ import annotations

import itertools
from datetime import date, timedelta

import pytest
import requests
import responses
from helpers import SleepLog
from hypothesis import given
from hypothesis import strategies as st

from ua_power_forecast.errors import ConfigError, SourceError
from ua_power_forecast.periods import Period, months_between, next_month
from ua_power_forecast.sources.http import RetryPolicy, get_with_retry

URL = "https://example.test/data"


@responses.activate
def test_busy_answers_are_retried_until_one_succeeds(sleep: SleepLog) -> None:
    responses.get(URL, status=429)
    responses.get(URL, status=503)
    responses.get(URL, body="ok")

    assert get_with_retry(requests.Session(), URL, sleep=sleep).text == "ok"
    assert sleep.waits == [2.0, 4.0]


@responses.activate
def test_a_client_error_is_returned_for_the_caller_to_judge(sleep: SleepLog) -> None:
    responses.get(URL, status=404)

    assert get_with_retry(requests.Session(), URL, sleep=sleep).status_code == 404
    assert sleep.waits == []


@responses.activate
def test_giving_up_names_the_last_problem(sleep: SleepLog) -> None:
    responses.get(URL, body=requests.ConnectionError("refused"))

    with pytest.raises(SourceError, match="failed 3 times; last answer: ConnectionError: refused"):
        get_with_retry(requests.Session(), URL, policy=RetryPolicy(attempts=3), sleep=sleep)
    assert sleep.waits == [2.0, 4.0]


def test_next_month_rolls_over_the_year() -> None:
    assert next_month(date(2025, 12, 31)) == date(2026, 1, 1)
    assert next_month(date(2026, 2, 1)) == date(2026, 3, 1)


@given(st.dates(date(2020, 1, 1), date(2030, 12, 31)), st.integers(0, 900))
def test_months_cover_the_period_without_gaps(since: date, days: int) -> None:
    until = since + timedelta(days=days)

    months = months_between(since, until)

    assert months[0] <= since < next_month(months[0])
    assert months[-1] <= until < next_month(months[-1])
    assert all(next_month(a) == b for a, b in itertools.pairwise(months))


def test_a_period_that_ends_before_it_starts_is_refused() -> None:
    with pytest.raises(ConfigError, match="ends"):
        months_between(date(2026, 3, 1), date(2026, 2, 28))
    with pytest.raises(ConfigError, match="ends"):
        Period(date(2026, 3, 1), date(2026, 2, 28), today=date(2026, 3, 30))
