"""The `uapf` command: fetch the sources, build the tables, check and pack them, and backtest."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import logging
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

from ua_power_forecast import __version__, checks
from ua_power_forecast.backtest import (
    PERIODS,
    TEST,
    Forecaster,
    record_test_use,
    run_backtest,
    save_run,
)
from ua_power_forecast.backtest import window as backtest_window
from ua_power_forecast.baselines import BASELINES
from ua_power_forecast.cap_hits import (
    CAP_AWARE_SUFFIX,
    CapBaseRate,
    CapGbm,
    cap_aware,
    cap_events,
)
from ua_power_forecast.caps import load_caps
from ua_power_forecast.contracts import (
    KYIV,
    LOCATIONS,
    PRICE_HISTORY_START,
    PRICE_ZONES,
    RATE_HISTORY_START,
)
from ua_power_forecast.dataset import build_dataset
from ua_power_forecast.errors import ConfigError, UapfError
from ua_power_forecast.evaluation import (
    brier_diebold_mariano,
    diebold_mariano,
    probability_summary,
    reliability,
    summary,
)
from ua_power_forecast.gbm import Gbm
from ua_power_forecast.lear import Lear
from ua_power_forecast.periods import Period
from ua_power_forecast.sources import entsoe, nbu, open_meteo
from ua_power_forecast.sources.http import FetchOptions
from ua_power_forecast.store import DataStore

log = logging.getLogger("ua_power_forecast")
TOKEN_VARIABLE = "ENTSOE_API_TOKEN"  # noqa: S105 (the name of a variable)
TABLES = ("prices", "weather", "weather_rejected", "rates", "hourly")
FORECASTERS: dict[str, Forecaster] = {
    **BASELINES,
    "lear": Lear(),
    "gbm": Gbm(),
    "gbm_level": Gbm(name="gbm_level", target="level"),
}
# Probabilities that an hour clears at the maximum cap, scored apart from the price forecasts.
CAP_BASELINE = "cap_base_rate"
CAP_CLASSIFIER = "cap_gbm"  # whose probabilities make the fitted price models cap-aware
CAP_FORECASTERS: dict[str, Forecaster] = {CAP_BASELINE: CapBaseRate(), CAP_CLASSIFIER: CapGbm()}
MODEL_NAMES = (*FORECASTERS, *CAP_FORECASTERS)


@dataclass
class Services:
    """What the commands talk to; tests replace these with fakes."""

    today: Callable[[], date]
    session: Callable[[], requests.Session]
    entsoe_client: Callable[[str], entsoe.DayAheadClient]
    token: Callable[[], str]
    now: Callable[[], datetime] = lambda: datetime.now(UTC)


def kyiv_today() -> date:
    return datetime.now(KYIV).date()


def ask_token() -> str:
    token = os.environ.get(TOKEN_VARIABLE, "")
    if token.strip():
        return token
    if not sys.stdin.isatty():
        raise ConfigError(
            f"set {TOKEN_VARIABLE} or run the command in a terminal to be asked for the token"
        )
    try:
        return getpass.getpass("ENTSO-E security token (not shown): ")
    except EOFError:
        raise ConfigError("no token was entered") from None


def default_services() -> Services:
    return Services(
        today=kyiv_today,
        session=requests.Session,
        entsoe_client=entsoe.make_client,
        token=ask_token,
    )


def _date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a date like 2024-01-31") from None


def _models(text: str) -> list[str]:
    names = [name.strip() for name in text.split(",") if name.strip()]
    unknown = sorted(set(names) - set(MODEL_NAMES))
    if not names or unknown:
        raise argparse.ArgumentTypeError(
            f"models must come from {','.join(MODEL_NAMES)}; got {text!r}"
        )
    return names


def _jobs(text: str) -> int:
    try:
        jobs = int(text)
    except ValueError:
        jobs = 0
    if jobs < 1:
        raise argparse.ArgumentTypeError(f"jobs must be a whole number of 1 or more; got {text!r}")
    return jobs


def _zones(text: str) -> list[str]:
    zones = [zone.strip().upper() for zone in text.split(",") if zone.strip()]
    unknown = [zone for zone in zones if zone not in PRICE_ZONES]
    if not zones or unknown:
        raise argparse.ArgumentTypeError(
            f"zones must come from {','.join(PRICE_ZONES)}; got {text!r}"
        )
    return zones


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="uapf", description=__doc__)
    parser.add_argument("--version", action="version", version=f"uapf {__version__}")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("UAPF_DATA_DIR", "data")),
        help="data folder (default: $UAPF_DATA_DIR or ./data)",
    )
    parser.add_argument(
        "--caps", type=Path, default=None, help="price caps CSV (default: the shipped table)"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="download a source into the data folder")
    sources = fetch.add_subparsers(dest="source", required=True)
    for name, since, text in (
        ("prices", PRICE_HISTORY_START, "ENTSO-E day-ahead prices (needs a token)"),
        ("weather", PRICE_HISTORY_START, "Open-Meteo actual weather and archived forecasts"),
        ("rates", RATE_HISTORY_START, "NBU official euro rate"),
    ):
        source = sources.add_parser(name, help=text)
        source.add_argument(
            "--since", type=_date, default=since, help=f"first day (default {since})"
        )
        source.add_argument(
            "--until", type=_date, default=None, help="last day (default tomorrow, Kyiv time)"
        )
        source.add_argument("--refresh", action="store_true", help="download settled months again")
        if name == "prices":
            source.add_argument(
                "--zones",
                type=_zones,
                default=list(PRICE_ZONES),
                help=f"comma-separated zones (default {','.join(PRICE_ZONES)})",
            )

    commands.add_parser("build", help="turn the downloads into the processed tables")
    commands.add_parser("check", help="check files, tables and their contents")
    pack = commands.add_parser("pack", help="make a .tar.gz of the processed tables to share")
    pack.add_argument("--with-raw", action="store_true", help="include the raw downloads")
    backtest = commands.add_parser(
        "backtest", help="forecast each day of a period with only what was known at its close"
    )
    backtest.add_argument(
        "--period", choices=sorted(PERIODS), default="validation", help="(default validation)"
    )
    backtest.add_argument(
        "--since", type=_date, default=None, help="first day, if not the period's"
    )
    backtest.add_argument("--until", type=_date, default=None, help="last day, if not the period's")
    backtest.add_argument(
        "--models",
        type=_models,
        default=list(MODEL_NAMES),
        help=(
            f"comma-separated models (default {','.join(MODEL_NAMES)}); naive is always run, "
            f"{CAP_BASELINE} with any other cap model, and with {CAP_CLASSIFIER} each fitted "
            f"price model is also scored cap-aware, as <model>{CAP_AWARE_SUFFIX}"
        ),
    )
    backtest.add_argument(
        "--jobs",
        type=_jobs,
        default=os.process_cpu_count() or 1,
        help="processes to split the days across (default: one per CPU core)",
    )
    return parser


def _fetch(args: argparse.Namespace, store: DataStore, services: Services) -> int:
    today = services.today()
    period = Period(args.since, args.until or today + timedelta(days=1), today)
    options = FetchOptions(refresh=args.refresh)
    if args.source == "prices":
        client = services.entsoe_client(services.token())
        report = entsoe.fetch_prices(store, client, args.zones, period, options)
        print(
            f"prices: {len(report.downloaded)} months downloaded, "
            f"{len(report.empty)} without data, {len(report.kept)} kept"
        )
    elif args.source == "weather":
        weather = open_meteo.fetch_weather(store, services.session(), LOCATIONS, period, options)
        print(f"weather: {len(weather.downloaded)} months downloaded, {len(weather.kept)} kept")
    else:
        rates = nbu.fetch_rates(store, services.session(), period, options)
        print(f"rates: {len(rates.downloaded)} years downloaded, {len(rates.kept)} kept")
    return 0


def _span(frame: pd.DataFrame, column: str) -> str:
    if frame.empty:
        return "empty"
    return f"{len(frame):,} rows, {frame[column].min():%Y-%m-%d} to {frame[column].max():%Y-%m-%d}"


def _build(args: argparse.Namespace, store: DataStore) -> int:
    caps = load_caps(args.caps)
    zones = [zone for zone in PRICE_ZONES if store.raw_keys(f"{entsoe.SOURCE}/{zone}")]
    prices = entsoe.build_prices(store, zones)
    weather, rejected = open_meteo.build_weather(store)
    rates = nbu.build_rates(store)
    hourly = build_dataset(prices, weather, rates, caps)
    for name, table in zip(TABLES, (prices, weather, rejected, rates, hourly), strict=True):
        store.write_table(name, table)
    print(f"prices:  {_span(prices, 'hour_utc')}")
    emptied = f"; {len(rejected)} impossible values emptied" if len(rejected) else ""
    print(f"weather: {_span(weather, 'time_utc')}{emptied}")
    print(f"rates:   {_span(rates.assign(date=pd.to_datetime(rates['date'])), 'date')}")
    print(f"hourly:  {_span(hourly, 'hour_utc')}")
    return 0


def _check(store: DataStore) -> int:
    findings = checks.check_store(store)
    if not findings:
        tables = {name: store.read_table(name) for name in TABLES if store.has_table(name)}
        empty = pd.DataFrame()
        findings += checks.check_prices(tables.get("prices", empty))
        findings += checks.check_weather(tables.get("weather", empty))
        findings += checks.check_weather_rejected(tables.get("weather_rejected", empty))
        findings += checks.check_rates(tables.get("rates", empty))
        findings += checks.check_dataset(tables.get("hourly", empty))
    for finding in findings:
        print(finding)
    errors = sum(finding.level == "error" for finding in findings)
    print(f"{errors} errors, {len(findings) - errors} warnings")
    return 1 if errors else 0


def _pack(args: argparse.Namespace, store: DataStore) -> int:
    path = store.pack(with_raw=args.with_raw)
    print(f"packed {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return 0


def _scores_text(table: pd.DataFrame, p_values: dict[str, float]) -> list[str]:
    lines = [
        f"{'model':<14}{'hours':>8}{'MAE':>10}{'RMSE':>10}{'sMAPE':>8}{'rMAE':>8}  p (beats naive)"
    ]
    for model, row in table.iterrows():
        p_value = f"{p_values[str(model)]:.3f}" if str(model) in p_values else "-"
        lines.append(
            f"{model!s:<14}{int(row['hours']):>8,}{row['mae']:>10.1f}{row['rmse']:>10.1f}"
            f"{row['smape']:>7.1f}%{row['rmae']:>8.3f}  {p_value}"
        )
    return lines


def _cap_scores(results: pd.DataFrame, names: list[str]) -> tuple[dict[str, object], list[str]]:
    """The scores of the cap models for the run record, and the lines that print them."""
    events = cap_events(results, names)
    table = probability_summary(events, names, baseline=CAP_BASELINE)
    p_values = (
        {name: brier_diebold_mariano(events, CAP_BASELINE, name) for name in names[1:]}
        if events["local_date"].nunique() >= 2
        else {}
    )
    record: dict[str, object] = {
        "cap_scores": table.to_dict(orient="index"),
        "p_beats_cap_base_rate": p_values,
        "cap_reliability": {
            name: reliability(events, name).to_dict(orient="records") for name in names
        },
    }
    hits, hours = int(events["event"].sum()), len(events)
    lines = [
        f"hours at the cap: {hits:,} of {hours:,} ({hits / hours:.1%})",
        f"{'model':<16}{'Brier':>9}{'log loss':>10}{'BSS':>8}  p (beats {CAP_BASELINE})",
    ]
    for model, row in table.iterrows():
        p_value = f"{p_values[str(model)]:.3f}" if str(model) in p_values else "-"
        lines.append(
            f"{model!s:<16}{row['brier']:>9.4f}{row['log_loss']:>10.4f}{row['bss']:>8.3f}"
            f"  {p_value}"
        )
    return record, lines


def _with_cap_aware(
    results: pd.DataFrame, names: list[str], cap_names: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    """Results and price-model names with the cap-aware versions of the fitted price models
    added, when the cap classifier ran."""
    fitted = [name for name in names if name not in BASELINES]
    if CAP_CLASSIFIER not in cap_names or not fitted:
        return results, names
    aware = cap_aware(results, fitted, CAP_CLASSIFIER)
    return (
        pd.concat([results, aware], ignore_index=True),
        [*names, *(name + CAP_AWARE_SUFFIX for name in fitted)],
    )


def _backtest(args: argparse.Namespace, store: DataStore, services: Services) -> int:
    dataset = store.read_table("hourly") if store.has_table("hourly") else pd.DataFrame()
    if dataset.empty:
        raise ConfigError("there is no hourly table yet: fetch the prices, then run `uapf build`")
    window = backtest_window(PERIODS[args.period], args.since, args.until)
    days = window.days()
    names = list(dict.fromkeys(["naive", *(name for name in args.models if name in FORECASTERS)]))
    cap_names = [name for name in args.models if name in CAP_FORECASTERS]
    if cap_names:
        cap_names = list(dict.fromkeys([CAP_BASELINE, *cap_names]))
    models = [FORECASTERS[name] for name in names] + [CAP_FORECASTERS[name] for name in cap_names]
    results = run_backtest(dataset, models, days, jobs=args.jobs)
    results, names = _with_cap_aware(results, names, cap_names)
    table = summary(results, names, baseline="naive")
    p_values = (
        {name: diebold_mariano(results, "naive", name) for name in names if name != "naive"}
        if len(days) >= 2
        else {}
    )
    now = services.now()
    record = {
        "created_utc": now.isoformat(),
        "uapf_version": __version__,
        "period": window.name,
        "first_day": window.first,
        "last_day": window.last,
        "models": [*names, *cap_names],
        "settings": {model.name: repr(model) for model in models},
        "jobs": args.jobs,
        "data_manifest_sha256": hashlib.sha256(store.manifest_path.read_bytes()).hexdigest(),
        "scores": table.to_dict(orient="index"),
        "p_beats_naive": p_values,
    }
    cap_record, cap_lines = _cap_scores(results, cap_names) if cap_names else ({}, [])
    record.update(cap_record)
    print(f"{window.name}: {window.first} to {window.last}, {len(days)} days")
    if TEST.overlaps(days):
        ledger = store.root / "backtests" / "test-ledger.jsonl"
        earlier = record_test_use(
            ledger, {k: record[k] for k in ("created_utc", "first_day", "last_day", "models")}
        )
        times = "once" if earlier == 1 else f"{earlier} times"
        print(f"this run uses the test period; earlier runs used it {times}")
    print("\n".join(_scores_text(table, p_values)))
    if cap_lines:
        print("\n" + "\n".join(cap_lines))
    folder = save_run(
        store.root / "backtests" / f"{now:%Y%m%dT%H%M%SZ}-{window.name}", results, record
    )
    print(f"saved {folder}")
    return 0


def run(argv: Sequence[str] | None = None, services: Services | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    store = DataStore(args.data_dir.resolve())
    log.info("data folder: %s", store.root)
    services = services or default_services()
    commands: dict[str, Callable[[], int]] = {
        "fetch": lambda: _fetch(args, store, services),
        "build": lambda: _build(args, store),
        "check": lambda: _check(store),
        "pack": lambda: _pack(args, store),
        "backtest": lambda: _backtest(args, store, services),
    }
    try:
        return commands[args.command]()
    except UapfError as error:
        print(f"uapf: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        # Ctrl+C is the user's choice, not a failure: one line, and the shell's code for SIGINT.
        print("\nuapf: cancelled", file=sys.stderr)
        return 130


def main() -> None:
    sys.exit(run())
