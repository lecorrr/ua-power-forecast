from __future__ import annotations

import fcntl
import json
import re
import tarfile
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import requests
import responses
from entsoe.exceptions import NoMatchingDataError
from helpers import fixture_bytes

from ua_power_forecast import cli
from ua_power_forecast.credentials import save_token, saved_token, token_file
from ua_power_forecast.errors import ConfigError
from ua_power_forecast.sources import entsoe
from ua_power_forecast.store import DataStore

TODAY = date(2026, 3, 30)
ANSWERS = {
    ("UA_IPS", "2026-03"): fixture_bytes("entsoe/ua_ips_dst_uah.xml"),
    ("HU", "2026-03"): fixture_bytes("entsoe/hu_15min_a03.xml"),
}


class FakeEntsoe:
    def __init__(self, token: str) -> None:
        self.token = token

    def query_day_ahead_prices(
        self, country_code: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> str:
        answer = ANSWERS.get((country_code, f"{start:%Y-%m}"))
        if answer is None:
            raise NoMatchingDataError
        return answer.decode("utf-8")


def services(tokens: list[str] | None = None) -> cli.Services:
    def client(token: str) -> FakeEntsoe:
        (tokens if tokens is not None else []).append(token)
        return FakeEntsoe(token)

    return cli.Services(
        today=lambda: TODAY,
        session=requests.Session,
        entsoe_client=client,
        token=lambda: "secret-token",
    )


def run(data: Path, *args: str, fakes: cli.Services | None = None) -> int:
    return cli.run(["--data-dir", str(data), *args], services=fakes or services())


@responses.activate
def test_fetch_build_check_and_pack_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    responses.get(
        re.compile(r"https://previous-runs-api\.open-meteo\.com/.*"),
        body=fixture_bytes("open_meteo/forecast.json"),
    )
    responses.get(re.compile(r"https://bank\.gov\.ua/.*"), body=fixture_bytes("nbu/eur_2026.json"))
    data = tmp_path / "data"
    tokens: list[str] = []

    assert (
        run(
            data,
            "fetch",
            "prices",
            "--since",
            "2026-02-01",
            "--until",
            "2026-03-31",
            "--zones",
            "UA_IPS,hu",
            fakes=services(tokens),
        )
        == 0
    )
    assert run(data, "fetch", "weather", "--since", "2026-03-28", "--until", "2026-03-29") == 0
    assert run(data, "fetch", "rates", "--since", "2026-03-01") == 0
    assert run(data, "build") == 0
    assert run(data, "check") == 0
    assert run(data, "pack") == 0

    out = capsys.readouterr().out
    assert tokens == ["secret-token"]
    assert "prices: 2 months downloaded, 2 without data, 0 kept" in out
    assert "weather: 6 months downloaded, 0 kept" in out
    assert "rates: 1 years downloaded, 0 kept" in out
    assert "hourly:  23 rows, 2026-03-28 to 2026-03-29" in out
    assert "0 errors" in out
    store = DataStore(data)
    hourly = store.read_table("hourly")
    assert hourly["price_uah"].notna().all()
    assert {"price_eur_hu", "temperature_2m__forecast_d1", "is_day_off", "cap_max_uah"} <= set(
        hourly.columns
    )
    (pack,) = store.packs_dir.glob("*.tar.gz")
    with tarfile.open(pack) as archive:
        assert "processed/hourly.parquet" in archive.getnames()


def test_an_impossible_weather_value_is_emptied_and_reported_not_fatal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    document = json.loads(fixture_bytes("open_meteo/forecast.json"))
    document["hourly"]["shortwave_radiation_previous_day1"][1] = 5710.0
    store = DataStore(tmp_path / "data")
    key = "open-meteo/forecast/lviv/2026-03.json"
    store.write_raw(key, json.dumps(document).encode(), "open-meteo", {})

    assert run(store.root, "build") == 0
    assert run(store.root, "check") == 0

    out = capsys.readouterr().out
    assert "1 impossible values emptied" in out.splitlines()[1]
    assert (
        "WARNING weather lviv forecast_d1 shortwave_radiation: 1 impossible values emptied "
        "(allowed 0..1500): 5710 at 2026-03-28 23:00 UTC"
    ) in out
    weather = store.read_table("weather")
    radiation = weather[weather["variable"] == "shortwave_radiation"]
    assert radiation["value"].max() <= 1500
    assert store.read_table("weather_rejected")["value"].tolist() == [5710.0]


def test_check_fails_on_a_damaged_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = DataStore(tmp_path / "data")
    store.write_raw("nbu/eur/2026.json", b"[]", "nbu", {}).write_bytes(b"")

    assert run(store.root, "check") == 1
    assert "1 errors, 0 warnings" in capsys.readouterr().out


def test_errors_go_to_stderr_with_exit_code_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        run(tmp_path / "data", "fetch", "rates", "--since", "2026-04-01", "--until", "2026-03-01")
        == 1
    )
    assert capsys.readouterr().err.startswith(
        "uapf: the period ends (2026-03-01) before it starts (2026-04-01)"
    )


def test_the_token_comes_from_the_environment_the_saved_one_or_the_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("getpass.getpass", lambda prompt: "typed")
    assert cli.find_token() == "typed"

    save_token("saved", token_file())
    assert cli.find_token() == "saved"

    monkeypatch.setenv(cli.TOKEN_VARIABLE, " set ")
    assert cli.find_token() == "set"


def test_a_missing_token_without_a_terminal_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)

    with pytest.raises(ConfigError, match="save it once with `uapf token`, or set ENTSOE_API_TOKE"):
        cli.find_token()


def test_ending_the_token_prompt_without_a_token_is_explained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def end_of_input(prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("getpass.getpass", end_of_input)

    with pytest.raises(ConfigError, match="no token was entered"):
        cli.find_token()


def test_a_token_that_entsoe_accepts_is_saved_and_can_be_forgotten(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes = services()
    fakes.ask_token = lambda: " a-new-token\n"

    assert run(tmp_path / "data", "token", fakes=fakes) == 0
    assert saved_token(token_file()) == "a-new-token"
    out = capsys.readouterr().out
    assert (
        out == f"ENTSO-E accepts the token; it is saved in {token_file()}, readable only by you\n"
    )

    assert run(tmp_path / "data", "token", "--forget", fakes=fakes) == 0
    assert run(tmp_path / "data", "token", "--forget", fakes=fakes) == 0
    assert not token_file().exists()
    assert capsys.readouterr().out == (
        f"deleted {token_file()}\nthere is no saved token: {token_file()} does not exist\n"
    )
    assert not (tmp_path / "data").exists()


def test_a_token_that_entsoe_refuses_is_not_saved(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class Refusing(FakeEntsoe):
        def query_day_ahead_prices(
            self, country_code: str, start: pd.Timestamp, end: pd.Timestamp
        ) -> str:
            response = requests.Response()
            response.status_code = 401
            raise requests.HTTPError("401 Client Error", response=response)

    save_token("the-one-that-worked", token_file())
    fakes = services()
    fakes.entsoe_client = Refusing
    fakes.ask_token = lambda: "a-wrong-token"

    assert run(tmp_path / "data", "token", fakes=fakes) == 1

    assert saved_token(token_file()) == "the-one-that-worked"
    printed = "".join(capsys.readouterr())
    assert "ENTSO-E does not accept the token" in printed
    assert "a-wrong-token" not in printed


@pytest.mark.parametrize(
    ("command", "waits"),
    [
        (["fetch", "prices"], True),
        (["build"], True),
        (["daily"], True),
        (["check"], False),
        (["forecast"], False),
        (["backtest"], False),
    ],
)
def test_the_commands_that_write_the_data_take_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: list[str], waits: bool
) -> None:
    held: list[bool] = []

    def look(*_: object) -> int:
        with (tmp_path / "data" / ".lock").open("w") as another:
            try:
                fcntl.flock(another, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append(True)
            else:
                held.append(False)
        return 0

    (tmp_path / "data").mkdir()
    monkeypatch.setattr(cli, "_dispatch", look)

    assert run(tmp_path / "data", *command) == 0
    assert held == [waits]


def test_cancelling_prints_one_line_and_exits_130(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def cancel() -> str:
        raise KeyboardInterrupt

    fakes = services()
    fakes.token = cancel

    assert run(tmp_path / "data", "fetch", "prices", fakes=fakes) == 130
    assert capsys.readouterr().err.strip() == "uapf: cancelled"


@pytest.mark.parametrize(
    "args",
    [
        ["fetch", "prices", "--zones", "DE"],
        ["fetch", "rates", "--since", "31.12.2025"],
        ["build", "--nope"],
    ],
)
def test_bad_arguments_stop_before_anything_runs(tmp_path: Path, args: list[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        run(tmp_path / "data", *args)

    assert stopped.value.code == 2


def test_defaults_point_at_the_real_services() -> None:
    real = cli.default_services()

    assert real.entsoe_client is entsoe.make_client
    assert isinstance(real.today(), date)


def test_main_exits_with_the_run_result(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("sys.argv", ["uapf", "--data-dir", str(tmp_path), "check"])

    with pytest.raises(SystemExit) as stopped:
        cli.main()

    assert stopped.value.code == 0


@pytest.mark.parametrize(
    ("seconds", "text"),
    [(None, "-"), (float("nan"), "-"), (45.4, "45 s"), (1834.5, "31 min"), (9000.0, "2.5 h")],
)
def test_run_times_are_shown_in_a_readable_unit(seconds: float | None, text: str) -> None:
    assert cli._duration(seconds) == text
