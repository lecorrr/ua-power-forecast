"""Shared test helpers: fixture files, a fixed clock and a recording stand-in for sleep."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"
FIXED_NOW = datetime(2026, 3, 30, 9, 0, tzinfo=UTC)


def fixture_bytes(relative: str) -> bytes:
    return (FIXTURES / relative).read_bytes()


class SleepLog:
    """Stands in for time.sleep and remembers the waits."""

    def __init__(self) -> None:
        self.waits: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)
