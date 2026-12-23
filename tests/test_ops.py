"""The morning timer: the units in ops/ and the make targets that install them."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from ua_power_forecast import cli
from ua_power_forecast.contracts import KYIV
from ua_power_forecast.cutoff import PUBLICATION_DELAY, auction_close

ROOT = Path(__file__).resolve().parents[1]
SERVICE = ROOT / "ops" / "uapf-daily.service"
TIMER = ROOT / "ops" / "uapf-daily.timer"

SYSTEMD_ANALYZE = shutil.which("systemd-analyze")
MAKE = shutil.which("make")
needs_make = pytest.mark.skipif(MAKE is None, reason="needs make")


def setting(unit: Path, name: str) -> str:
    """The value of a setting that the unit has once."""
    (value,) = re.findall(rf"^{name}=(.*)$", unit.read_text(encoding="utf-8"), re.MULTILINE)
    return str(value)


def output_of(env: dict[str, str], *command: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 (this project's own files, no shell)
        [str(word) for word in command],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def stand_ins(folder: Path, **scripts: str) -> str:
    """A folder of shell scripts that come first on the PATH, each in place of a program."""
    folder.mkdir()
    for name, script in scripts.items():
        program = folder / name.replace("_", "-")
        program.write_text(f"#!/bin/sh\n{script}\n")
        program.chmod(0o755)
    return f"{folder}:/usr/bin:/bin"


def test_the_service_starts_a_command_that_exists() -> None:
    program, *words = shlex.split(setting(SERVICE, "ExecStart"))
    args = cli.build_parser().parse_args(words)

    assert program == "@CHECKOUT@/.venv/bin/uapf"
    assert (args.command, args.data_dir, args.jobs) == ("daily", Path("@CHECKOUT@/data"), 2)


def test_every_try_comes_after_the_weather_forecasts_and_before_the_auction_closes() -> None:
    when = re.fullmatch(
        r"\*-\*-\* (\d\d)\.\.(\d\d):(\d\d),(\d\d):00 Europe/Kyiv", setting(TIMER, "OnCalendar")
    )
    assert when is not None
    first, last, *minutes = (int(number) for number in when.groups())
    tomorrow = date(2026, 12, 25)
    tries = [
        datetime(2026, 12, 24, hour, minute, tzinfo=KYIV)
        for hour in range(first, last + 1)
        for minute in minutes
    ]
    last_hour = datetime(2026, 12, 25, 23, 0, tzinfo=KYIV)

    assert min(tries) > last_hour - timedelta(days=2) + PUBLICATION_DELAY
    assert max(tries) <= auction_close(tomorrow) - timedelta(minutes=15)
    assert setting(TIMER, "Persistent") == "true"  # makes up for a morning that began late


@pytest.mark.skipif(SYSTEMD_ANALYZE is None, reason="needs systemd")
def test_systemd_understands_both_units(tmp_path: Path) -> None:
    stand_ins(tmp_path / "bin", uapf="exit 0")
    units = [tmp_path / unit.name for unit in (SERVICE, TIMER)]
    for unit, source in zip(units, (SERVICE, TIMER), strict=True):
        text = source.read_text(encoding="utf-8")
        unit.write_text(text.replace("@CHECKOUT@/.venv", str(tmp_path)).replace("@", "at"))

    done = output_of(
        {**os.environ, "XDG_RUNTIME_DIR": str(tmp_path)},
        SYSTEMD_ANALYZE,
        "verify",
        "--user",
        *units,
    )

    assert done.returncode == 0, done.stderr
    # A setting it does not know is only a warning, which names the unit.
    assert not [line for line in done.stderr.splitlines() if "uapf-daily" in line]


@pytest.mark.parametrize(
    ("result", "hour", "notices"),
    [
        ("success", "11", 0),
        ("exit-code", "10", 0),  # another try is coming
        ("exit-code", "11", 1),
        ("oom-kill", "11", 1),
        ("exit-code", "19", 0),  # an evening's update; no auction is waiting for it
    ],
)
def test_the_desktop_hears_of_a_forecast_still_missing_after_eleven(
    tmp_path: Path, result: str, hour: str, notices: int
) -> None:
    shell, dash_c, script = shlex.split(setting(SERVICE, "ExecStopPost"))
    assert (shell, dash_c) == ("-sh", "-c")
    path = stand_ins(tmp_path / "bin", date=f"echo {hour}", notify_send='echo "$3: $4"')

    env = {"PATH": path, "SERVICE_RESULT": result}
    done = output_of(env, "/bin/sh", "-c", script.replace("$$", "$").replace("%%", "%"))

    assert (done.returncode, done.stderr) == (0, "")
    said = "No forecast for tomorrow yet: Its auction closes at 12:00. For the reason: "
    assert [line.startswith(said) for line in done.stdout.splitlines()] == [True] * notices


@needs_make
def test_make_data_takes_the_steps_of_the_morning_run() -> None:
    done = output_of({"PATH": "/usr/bin:/bin"}, MAKE, "--dry-run", "data")

    assert done.stdout.splitlines() == [f"uv run uapf {step}" for step in cli.UPDATE]


@needs_make
@pytest.mark.parametrize("works", [True, False])
def test_the_timer_is_installed_and_its_first_run_shown(tmp_path: Path, works: bool) -> None:
    log = tmp_path / "log"
    record = f'echo "$(basename "$0") $*" >> "{log}"'
    fails = "" if works else 'case "$*" in *start\\ uapf-daily.service) exit 1;; esac'
    path = stand_ins(
        tmp_path / "bin",
        uv=record,
        systemctl=f"{record}\n{fails}",
        journalctl=f"{record}\necho what the run printed",
    )
    env = {"PATH": path, "HOME": str(tmp_path / "home")}
    units = tmp_path / "home" / ".config" / "systemd" / "user"

    done = output_of(env, MAKE, "schedule")

    assert (done.returncode == 0) is works, done.stderr
    assert "what the run printed" in done.stdout
    service = (units / SERVICE.name).read_text(encoding="utf-8")
    assert f'ExecStart="{ROOT}/.venv/bin/uapf" --data-dir "{ROOT}/data" daily' in service
    assert "@CHECKOUT@" not in service
    assert (units / TIMER.name).read_text(encoding="utf-8") == TIMER.read_text(encoding="utf-8")
    calls = log.read_text().splitlines()
    assert calls[:5] == [
        "uv run uapf --version",
        "systemctl --user daemon-reload",
        "systemctl --user enable uapf-daily.timer",
        "systemctl --user restart uapf-daily.timer",
        "systemctl --user start uapf-daily.service",
    ]

    assert output_of(env, MAKE, "unschedule").returncode == 0
    assert list(units.iterdir()) == []
    assert log.read_text().splitlines()[-2:] == [
        "systemctl --user disable --now uapf-daily.timer",
        "systemctl --user daemon-reload",
    ]
