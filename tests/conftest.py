from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from helpers import FIXED_NOW, SleepLog, synthetic_hourly, with_cap_hits

from ua_power_forecast.store import DataStore


@pytest.fixture
def store(tmp_path: Path) -> DataStore:
    return DataStore(tmp_path / "data", clock=lambda: FIXED_NOW)


@pytest.fixture
def sleep() -> SleepLog:
    return SleepLog()


# Shared across tests and built once: copy before changing them.
@pytest.fixture(scope="session")
def spring() -> pd.DataFrame:
    """March to 10 April 2026; the clocks went forward at 03:00 on 29 March."""
    return synthetic_hourly(date(2026, 3, 1), date(2026, 4, 10))


@pytest.fixture(scope="session")
def autumn() -> pd.DataFrame:
    """October 2026; the clocks went back at 04:00 on 25 October, repeating 03:00."""
    return synthetic_hourly(date(2026, 10, 1), date(2026, 10, 31))


@pytest.fixture(scope="session")
def long_history() -> pd.DataFrame:
    """March 2024 to 10 April 2025: room for a 200-day fitting window, with the clocks going back
    on 27 October 2024 and forward on 30 March 2025."""
    return synthetic_hourly(date(2024, 3, 1), date(2025, 4, 10))


@pytest.fixture(scope="session")
def capped_history(long_history: pd.DataFrame) -> pd.DataFrame:
    """long_history with most weekday evenings and a few other hours at the maximum cap."""
    return with_cap_hits(long_history)
