"""`uapf daily`: what a timer starts again and again through the morning."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import NoReturn

import pandas as pd
import pytest
from helpers import synthetic_tables

from ua_power_forecast import cli
from ua_power_forecast.caps import load_caps
from ua_power_forecast.dataset import build_dataset
from ua_power_forecast.errors import SourceError
from ua_power_forecast.store import DataStore

FIRST, TODAY = date(2024, 10, 1), date(2025, 2, 10)
TOMORROW = date(2025, 2, 11)  # its auction closes at 12:00 Kyiv time, 10:00 UTC, on 10 February
EIGHT = datetime(2025, 2, 10, 6, 0, tzinfo=UTC)  # in Kyiv
NOON = datetime(2025, 2, 10, 10, 0, tzinfo=UTC)
UPDATE = ["fetch prices", "fetch weather", "fetch rates", "build", "check"]


class Steps:
    """Stands in for the steps that need the network, on tables that are already there: remembers
    which ran, and ends the one it is told to like the real one would."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.done: list[str] = []
        self.ends: dict[str, int | Exception] = {}
        monkeypatch.setattr(cli, "_fetch", lambda args, *_: self._step(f"fetch {args.source}"))
        monkeypatch.setattr(cli, "_build", lambda *_: self._step("build"))
        monkeypatch.setattr(cli, "_check", lambda *_: self._step("check"))

    def _step(self, name: str) -> int:
        self.done.append(name)
        end = self.ends.get(name, 0)
        if isinstance(end, Exception):
            raise end
        return end


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch) -> Steps:
    return Steps(monkeypatch)


@pytest.fixture(scope="module")
def tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return synthetic_tables(FIRST, TODAY, weather_through=TOMORROW)


def store_with(folder: Path, tables: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> DataStore:
    store = DataStore(folder)
    for name, table in zip(("prices", "weather", "rates"), tables, strict=True):
        store.write_table(name, table)
    store.write_table("hourly", build_dataset(*tables, load_caps()))
    return store


@pytest.fixture
def store(tmp_path: Path, tables: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> DataStore:
    """What the steps leave behind on the morning of 10 February."""
    return store_with(tmp_path / "the data", tables)


def daily(store: DataStore, now: datetime, *options: str, shared: tuple[str, ...] = ()) -> int:
    def refuse(*_: object) -> NoReturn:
        raise AssertionError("the stand-ins need no network")

    services = cli.Services(
        today=now.date,
        session=refuse,
        entsoe_client=refuse,
        token=refuse,
        now=lambda: now,
        provenance=lambda: {"code": {"git_commit": "c041b8d", "git_dirty": False}},
    )
    command = ["--data-dir", str(store.root), *shared, "daily", *options]
    return cli.run(command, services=services)


def test_the_first_try_forecasts_tomorrow_and_the_next_ones_do_nothing(
    store: DataStore, steps: Steps, capsys: pytest.CaptureFixture[str]
) -> None:
    trees = ("--trees-only", "--calibration-days", "2", "--jobs", "1")

    assert daily(store, EIGHT, *trees) == 0

    out = capsys.readouterr().out
    assert steps.done == UPDATE
    assert "forecast for Tuesday 11 February 2025; its auction closes on 10 February" in out
    assert "no prices yet for 2025-02-11" in out  # the live record, with the new forecast in it
    (folder,) = (store.root / "forecasts").iterdir()
    assert not json.loads((folder / "forecast.json").read_text())["replay"]

    assert daily(store, EIGHT.replace(minute=30), *trees) == 0

    assert steps.done == UPDATE  # nothing more
    assert capsys.readouterr().out == f"the forecast for 2025-02-11 is there: {folder}\n"


def test_after_the_auction_closed_only_the_data_is_brought_up_to_date(
    store: DataStore, steps: Steps, capsys: pytest.CaptureFixture[str]
) -> None:
    assert daily(store, NOON, "--trees-only") == 0

    assert steps.done == UPDATE
    assert "no forecast now: tomorrow's auction has closed" in capsys.readouterr().out
    assert not (store.root / "forecasts").exists()


def test_a_source_that_fails_ends_the_try(
    store: DataStore, steps: Steps, capsys: pytest.CaptureFixture[str]
) -> None:
    steps.ends["fetch weather"] = SourceError("Open-Meteo is down")

    assert daily(store, EIGHT, "--trees-only") == 1

    assert steps.done == ["fetch prices", "fetch weather"]
    assert capsys.readouterr().err == "uapf: Open-Meteo is down\n"
    assert not (store.root / "forecasts").exists()


def test_data_that_cannot_be_trusted_gives_no_forecast(store: DataStore, steps: Steps) -> None:
    steps.ends["check"] = 1  # what the check found, it has printed

    assert daily(store, EIGHT, "--trees-only") == 1

    assert steps.done == UPDATE
    assert not (store.root / "forecasts").exists()


def test_without_todays_prices_it_fails_and_does_not_forecast_today_again(
    tmp_path: Path, steps: Steps, capsys: pytest.CaptureFixture[str]
) -> None:
    yesterday = date(2025, 2, 9)
    tables = synthetic_tables(FIRST, yesterday, weather_through=TOMORROW)

    assert daily(store_with(tmp_path / "data", tables), EIGHT, "--trees-only") == 1

    assert steps.done == UPDATE
    assert "needs the Ukrainian prices of 2025-02-10" in capsys.readouterr().err


def test_without_pytorch_it_stops_before_it_downloads_anything(
    store: DataStore,
    steps: Steps,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)

    assert daily(store, EIGHT) == 1

    assert steps.done == []
    assert "or forecast with `--trees-only`" in capsys.readouterr().err


def test_its_options_reach_the_forecast(
    store: DataStore, steps: Steps, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[argparse.Namespace] = []

    def forecast(args: argparse.Namespace, *_: object) -> int:
        asked.append(args)
        return 0

    monkeypatch.setattr(cli, "_forecast", forecast)
    caps = tmp_path / "my caps.csv"
    options = ("--trees-only", "--jobs", "3", "--calibration-days", "5")

    assert daily(store, EIGHT, *options, shared=("--caps", str(caps))) == 0

    (args,) = asked
    assert (args.data_dir, args.caps) == (store.root, caps)
    assert (args.day, args.trees_only, args.jobs, args.calibration_days) == (TOMORROW, True, 3, 5)
