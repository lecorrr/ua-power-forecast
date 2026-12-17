from __future__ import annotations

from pathlib import Path

import pytest
from helpers import FIXED_NOW, SleepLog

from ua_power_forecast.store import DataStore


@pytest.fixture
def store(tmp_path: Path) -> DataStore:
    return DataStore(tmp_path / "data", clock=lambda: FIXED_NOW)


@pytest.fixture
def sleep() -> SleepLog:
    return SleepLog()
