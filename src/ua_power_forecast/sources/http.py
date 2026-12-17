"""GET with a timeout and a bounded retry on the answers that mean "try again later"."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import requests

from ua_power_forecast.errors import SourceError

log = logging.getLogger(__name__)

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
TIMEOUT_S = 60.0


@dataclass(frozen=True)
class RetryPolicy:
    attempts: int = 4
    backoff_s: float = 2.0

    def wait_s(self, attempt: int) -> float:
        return float(self.backoff_s * 2 ** (attempt - 1))


@dataclass(frozen=True)
class FetchOptions:
    """How a fetch behaves: re-download settled periods, pause between requests, how to wait."""

    refresh: bool = False
    pause_s: float = 0.2
    sleep: Callable[[float], None] = field(default=time.sleep)


def get_with_retry(
    session: requests.Session,
    url: str,
    params: Mapping[str, str] | None = None,
    *,
    policy: RetryPolicy = RetryPolicy(),
    sleep: Callable[[float], None] = time.sleep,
) -> requests.Response:
    """The response to a GET, retried with growing waits on 429, 5xx and dropped connections."""
    attempts = policy.attempts
    last_problem = ""
    for attempt in range(1, attempts + 1):
        try:
            response = session.get(url, params=params, timeout=TIMEOUT_S)
        except (requests.ConnectionError, requests.Timeout) as error:
            last_problem = f"{type(error).__name__}: {error}"
        else:
            if response.status_code not in RETRY_STATUSES:
                return response
            last_problem = f"HTTP {response.status_code}"
        if attempt < attempts:
            wait_s = policy.wait_s(attempt)
            log.warning("%s from %s, retrying in %.0f s", last_problem, url, wait_s)
            sleep(wait_s)
    raise SourceError(f"{url} failed {attempts} times; last answer: {last_problem}")
