"""The `uapf` command: fetch the sources, build the tables, check and pack them, backtest, forecast
the next day, by hand or every morning, and report."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import logging
import os
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

from ua_power_forecast import __version__, checks, records
from ua_power_forecast.analysis import find_run, read_run, run_summaries
from ua_power_forecast.backtest import (
    PERIODS,
    TEST,
    averaged,
    record_test_use,
    run_backtest,
    save_run,
)
from ua_power_forecast.backtest import window as backtest_window
from ua_power_forecast.baselines import BASELINES
from ua_power_forecast.cap_hits import CAP_AWARE_SUFFIX, cap_aware, cap_events
from ua_power_forecast.caps import load_caps
from ua_power_forecast.contracts import (
    KYIV,
    LOCATIONS,
    PRICE_HISTORY_START,
    PRICE_ZONES,
    RATE_HISTORY_START,
    TARGET_ZONE,
)
from ua_power_forecast.credentials import save_token, saved_token, token_file
from ua_power_forecast.cutoff import auction_close, open_day
from ua_power_forecast.dataset import build_dataset
from ua_power_forecast.errors import ConfigError, UapfError
from ua_power_forecast.evaluation import (
    brier_diebold_mariano,
    diebold_mariano,
    pinball_diebold_mariano,
    probability_summary,
    range_summary,
    reliability,
    summary,
)
from ua_power_forecast.forecast import (
    CHOSEN_RANGES,
    TREES_ONLY,
    forecast_day,
    forecast_lines,
    model_names,
    require_inputs,
    save_forecast,
)
from ua_power_forecast.models import (
    AVERAGED,
    AVERAGED_RANGES,
    CAP_BASELINE,
    CAP_CLASSIFIER,
    CAP_FORECASTERS,
    DEFAULT_MODELS,
    FORECASTERS,
    MODEL_NAMES,
    NEURAL,
    RANGE_BASELINE,
    RANGE_FAMILIES,
)
from ua_power_forecast.networks import training_module
from ua_power_forecast.periods import Period, first_of_month
from ua_power_forecast.ranges import (
    CALIBRATED_SUFFIX,
    CALIBRATION_DAYS,
    RANGES,
    averaged_quantiles,
    calibrated,
    cap_aware_quantiles,
    family_models,
    warm_up_days,
)
from ua_power_forecast.sources import entsoe, nbu, open_meteo
from ua_power_forecast.sources.http import FetchOptions
from ua_power_forecast.store import DataStore
from ua_power_forecast.track import finished, live_forecasts, overall

log = logging.getLogger("ua_power_forecast")
TOKEN_VARIABLE = "ENTSOE_API_TOKEN"  # noqa: S105 (the name of a variable)
TABLES = ("prices", "weather", "weather_rejected", "rates", "hourly")
# What `uapf daily` does before it forecasts, as one would type it: the steps of `make data`.
UPDATE = ("fetch prices", "fetch weather", "fetch rates", "build", "check")
WRITERS = ("fetch", "build", "daily")  # the commands that change the data and so take turns
# A forecast fits 29 days. More processes than this would save seconds and take 0.6 GB each.
FORECAST_JOBS = 4


def kyiv_today() -> date:
    return datetime.now(KYIV).date()


def ask_token() -> str:
    """The token as the user types it, unseen."""
    if not sys.stdin.isatty():
        raise ConfigError(
            f"there is no ENTSO-E token: save it once with `uapf token`, or set {TOKEN_VARIABLE}"
        )
    try:
        return getpass.getpass("ENTSO-E security token (not shown): ")
    except EOFError:
        raise ConfigError("no token was entered") from None


def find_token() -> str:
    """The token from the environment, else the one saved on this machine, else a typed one."""
    given = os.environ.get(TOKEN_VARIABLE, "").strip()
    return given or saved_token(token_file()) or ask_token()


@dataclass
class Services:
    """What the commands talk to; tests replace these with fakes."""

    today: Callable[[], date]
    session: Callable[[], requests.Session]
    entsoe_client: Callable[[str], entsoe.DayAheadClient]
    token: Callable[[], str]
    ask_token: Callable[[], str] = ask_token
    now: Callable[[], datetime] = lambda: datetime.now(UTC)
    provenance: Callable[[], dict[str, object]] = records.provenance


def default_services() -> Services:
    return Services(
        today=kyiv_today,
        session=requests.Session,
        entsoe_client=entsoe.make_client,
        token=find_token,
    )


def _date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a date like 2024-01-31") from None


def _models(text: str) -> list[str]:
    if text.strip() == "all":
        return list(MODEL_NAMES)
    names = [name.strip() for name in text.split(",") if name.strip()]
    unknown = sorted(set(names) - set(MODEL_NAMES))
    if not names or unknown:
        raise argparse.ArgumentTypeError(
            f"models must be 'all' or come from {','.join(MODEL_NAMES)}; got {text!r}"
        )
    return names


def _at_least_one(what: str) -> Callable[[str], int]:
    def parse(text: str) -> int:
        try:
            number = int(text)
        except ValueError:
            number = 0
        if number < 1:
            raise argparse.ArgumentTypeError(
                f"{what} must be a whole number of 1 or more; got {text!r}"
            )
        return number

    return parse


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

    token = commands.add_parser(
        "token",
        help="save the ENTSO-E token on this machine, for runs with nobody there to type it",
    )
    token.add_argument("--forget", action="store_true", help="delete the saved token instead")

    commands.add_parser("build", help="turn the downloads into the processed tables")
    commands.add_parser("check", help="check files, tables and their contents")
    commands.add_parser("runs", help="list the saved backtest runs, newest first")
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
        default=list(DEFAULT_MODELS),
        help=(
            f"comma-separated models (default {','.join(DEFAULT_MODELS)}), or `all` to add the "
            f"neural networks {','.join(NEURAL)}, which need PyTorch (`uv sync --extra "
            f"neural`). naive is always run, {CAP_BASELINE} with any other cap model and "
            f"{RANGE_BASELINE} with any other range family. The mean of "
            f"{' and '.join(AVERAGED)} is also scored when both run, as {'+'.join(AVERAGED)}. "
            f"With {CAP_CLASSIFIER} each fitted price model and range family is also scored "
            f"cap-aware, as <name>{CAP_AWARE_SUFFIX}; each fitted range family, cap-aware or not, "
            f"is also scored calibrated, as <name>{CALIBRATED_SUFFIX}"
        ),
    )
    cores = os.process_cpu_count() or 1
    _add_run_options(backtest, "the fitted range families also forecast", cores, "one per CPU core")
    forecast = commands.add_parser(
        "forecast", help="forecast the next delivery day with the chosen models, or replay one"
    )
    forecast.add_argument(
        "--day",
        type=_date,
        default=None,
        help="delivery day (default: the day after the last Ukrainian price in the data)",
    )
    daily = commands.add_parser(
        "daily",
        help=(
            "bring the data up to date and forecast tomorrow, unless that is done already: for "
            "a timer that starts it again and again through the morning"
        ),
    )
    for command in (forecast, daily):
        command.add_argument(
            "--trees-only",
            action="store_true",
            help="forecast with the trees alone, without the network, which needs PyTorch",
        )
        _add_run_options(
            command,
            "the models also forecast",
            min(FORECAST_JOBS, cores),
            f"{FORECAST_JOBS}, or one per CPU core if there are fewer",
        )
    commands.add_parser(
        "forecasts",
        help="list the forecasts made before their auctions closed, and how they did",
    )
    report = commands.add_parser(
        "report", help="write the client report from the newest saved run of the chosen models"
    )
    report.add_argument(
        "--period",
        choices=("validation", "test"),
        default="validation",
        help="whose newest run to report on (default: validation)",
    )
    report.add_argument(
        "--week",
        type=_date,
        default=None,
        help="first day of the sample week (default: the run's last week, Monday to Sunday)",
    )
    report.add_argument(
        "--out",
        type=Path,
        default=None,
        help="new folder to write into (default: data/reports/<time>-<period>)",
    )
    return parser


def _add_run_options(
    command: argparse.ArgumentParser, warm_up: str, jobs: int, jobs_text: str
) -> None:
    command.add_argument(
        "--calibration-days",
        type=_at_least_one("calibration days"),
        default=CALIBRATION_DAYS,
        help=(
            f"earlier days whose misses calibrate each day's ranges; {warm_up} that many "
            f"days before the first (default {CALIBRATION_DAYS})"
        ),
    )
    command.add_argument(
        "--jobs",
        type=_at_least_one("jobs"),
        default=jobs,
        help=(
            "processes to split the days across, each with about 0.6 GB of memory when a network "
            f"is trained (default: {jobs_text})"
        ),
    )


def _token(args: argparse.Namespace, services: Services) -> int:
    path = token_file()
    if args.forget:
        existed = path.exists()
        path.unlink(missing_ok=True)
        print(f"deleted {path}" if existed else f"there is no saved token: {path} does not exist")
        return 0
    token = services.ask_token().strip()
    client = services.entsoe_client(token)
    log.info("trying it on this month's prices")
    entsoe.download_month(client, TARGET_ZONE, first_of_month(services.today()))
    save_token(token, path)
    print(f"ENTSO-E accepts the token; it is saved in {path}, readable only by you")
    return 0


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


def _with_average(results: pd.DataFrame, names: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Results and price-model names with the mean of the AVERAGED models added, when all of
    them ran."""
    if not set(AVERAGED) <= set(names):
        return results, names
    name = "+".join(AVERAGED)
    mean = averaged(results, AVERAGED, name)
    return pd.concat([results, mean], ignore_index=True), [*names, name]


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


def _warm_up(
    dataset: pd.DataFrame,
    first_day: date,
    range_names: list[str],
    cap_names: list[str],
    args: argparse.Namespace,
) -> pd.DataFrame:
    """Forecasts of the fitted range families, and of the cap classifier if it runs, for the
    days before the first that calibrate its ranges; empty when there is nothing to calibrate."""
    fitted = [name for name in range_names if name != RANGE_BASELINE]
    days = warm_up_days(first_day, set(dataset["local_date"]), args.calibration_days)
    if not fitted or not days:
        return pd.DataFrame()
    models = [model for name in fitted for model in RANGE_FAMILIES[name][1]]
    if CAP_CLASSIFIER in cap_names:
        models.append(CAP_FORECASTERS[CAP_CLASSIFIER])
    return run_backtest(dataset, models, days, jobs=args.jobs)


def _progress(days: int, elapsed: Callable[[], float]) -> Callable[[int], None]:
    """Logs how many of `days` are done at every tenth of them, once a run has taken a minute."""
    tenths = {days * tenth // 10 for tenth in range(1, 10)}

    def report(done: int) -> None:
        if done in tenths and elapsed() >= 60:
            log.info("%d of %d days, %s", done, days, _duration(elapsed()))

    return report


def _range_families(
    results: pd.DataFrame, range_names: list[str], cap_names: list[str], calibration_days: int
) -> tuple[pd.DataFrame, dict[str, dict[float, str]]]:
    """Results with the mean of the AVERAGED_RANGES added as a family when both ran, then the
    cap-aware versions of the fitted families when the cap classifier ran, then the calibrated
    versions of all of those; and each family's models."""
    baseline = RANGE_FAMILIES[RANGE_BASELINE][0]
    families = {
        RANGE_FAMILIES[name][0]: family_models(RANGE_FAMILIES[name][0]) for name in range_names
    }
    if set(AVERAGED_RANGES) <= set(range_names):
        members = [RANGE_FAMILIES[name][0] for name in AVERAGED_RANGES]
        mean = "+".join(members)
        results = pd.concat(
            [results, averaged_quantiles(results, members, mean)], ignore_index=True
        )
        families[mean] = family_models(mean)
    fitted = [family for family in families if family != baseline]
    if CAP_CLASSIFIER in cap_names:
        for family in list(fitted):
            aware = cap_aware_quantiles(results, family, CAP_CLASSIFIER)
            results = pd.concat([results, aware], ignore_index=True)
            families[family + CAP_AWARE_SUFFIX] = {
                q: model + CAP_AWARE_SUFFIX for q, model in family_models(family).items()
            }
            fitted.append(family + CAP_AWARE_SUFFIX)
    for family in fitted:
        results = pd.concat(
            [results, calibrated(results, families[family], calibration_days)], ignore_index=True
        )
        families[family + CALIBRATED_SUFFIX] = {
            q: model + CALIBRATED_SUFFIX for q, model in families[family].items()
        }
    return results, families


def _range_scores(
    results: pd.DataFrame,
    earlier: pd.DataFrame,
    range_names: list[str],
    cap_names: list[str],
    calibration_days: int,
) -> tuple[pd.DataFrame, dict[str, object], list[str]]:
    """Results with the cap-aware and calibrated range families added, the range scores for the
    run record, and the lines that print them. `earlier` holds the warm-up forecasts, which only
    calibrate: neither they nor ranges for their days are kept or scored."""
    first_day = min(results["local_date"])
    every = pd.concat([part for part in (earlier, results) if not part.empty], ignore_index=True)
    every, families = _range_families(every, range_names, cap_names, calibration_days)
    results = every.loc[every["local_date"] >= first_day].reset_index(drop=True)
    baseline = RANGE_FAMILIES[RANGE_BASELINE][0]
    table = range_summary(results, families, RANGES)
    p_values = (
        {
            name: pinball_diebold_mariano(results, families[baseline], family)
            for name, family in families.items()
            if name != baseline
        }
        if results["local_date"].nunique() >= 2
        else {}
    )
    record: dict[str, object] = {
        "range_scores": table.to_dict(orient="index"),
        "p_beats_naive_range": p_values,
        "calibration_days": calibration_days,
    }
    hours = int(table["hours"].iloc[0])
    lines = [
        f"price ranges over {hours:,} hours, from five quantiles of each hour's price:",
        f"{'family':<16}{'cover 50%':>10}{'width 50%':>11}{'cover 90%':>10}{'width 90%':>11}"
        f"{'Winkler 90%':>13}{'pinball':>9}  p (beats {baseline})",
    ]
    for scored, row in table.iterrows():
        p_value = f"{p_values[str(scored)]:.3f}" if str(scored) in p_values else "-"
        lines.append(
            f"{scored!s:<16}{row['cover_50']:>10.1%}{row['width_50']:>11,.0f}"
            f"{row['cover_90']:>10.1%}{row['width_90']:>11,.0f}{row['winkler_90']:>13,.0f}"
            f"{row['pinball']:>9.1f}  {p_value}"
        )
    return results, record, lines


def _selected(models: list[str]) -> tuple[list[str], list[str], list[str]]:
    """The price models, cap models and range families to run, each kind with its baseline."""
    names = list(dict.fromkeys(["naive", *(name for name in models if name in FORECASTERS)]))
    cap_names = [name for name in models if name in CAP_FORECASTERS]
    if cap_names:
        cap_names = list(dict.fromkeys([CAP_BASELINE, *cap_names]))
    range_names = [name for name in models if name in RANGE_FAMILIES]
    if range_names:
        range_names = list(dict.fromkeys([RANGE_BASELINE, *range_names]))
    return names, cap_names, range_names


def _backtest(args: argparse.Namespace, store: DataStore, services: Services) -> int:
    started = time.monotonic()
    dataset = store.read_table("hourly") if store.has_table("hourly") else pd.DataFrame()
    if dataset.empty:
        raise ConfigError("there is no hourly table yet: fetch the prices, then run `uapf build`")
    window = backtest_window(PERIODS[args.period], args.since, args.until)
    days = window.days()
    names, cap_names, range_names = _selected(args.models)
    if {*names, *range_names} & set(NEURAL):
        training_module()  # so that a missing PyTorch stops the run before it starts
    models = [FORECASTERS[name] for name in names] + [CAP_FORECASTERS[name] for name in cap_names]
    models += [model for name in range_names for model in RANGE_FAMILIES[name][1]]
    progress = _progress(len(days), lambda: time.monotonic() - started)
    results = run_backtest(dataset, models, days, jobs=args.jobs, progress=progress)
    results, names = _with_average(results, names)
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
        "models": [*names, *cap_names, *range_names],
        "settings": {model.name: repr(model) for model in models},
        "jobs": args.jobs,
        "data_manifest_sha256": hashlib.sha256(store.manifest_path.read_bytes()).hexdigest(),
        **services.provenance(),
        "scores": table.to_dict(orient="index"),
        "p_beats_naive": p_values,
    }
    cap_record, cap_lines = _cap_scores(results, cap_names) if cap_names else ({}, [])
    record.update(cap_record)
    range_lines: list[str] = []
    if range_names:
        warm_up = _warm_up(dataset, days[0], range_names, cap_names, args)
        results, range_record, range_lines = _range_scores(
            results, warm_up, range_names, cap_names, args.calibration_days
        )
        record.update(range_record)
    print(f"{window.name}: {window.first} to {window.last}, {len(days)} days")
    if TEST.overlaps(days):
        ledger = store.root / "backtests" / "test-ledger.jsonl"
        earlier = record_test_use(
            ledger, {k: record[k] for k in ("created_utc", "first_day", "last_day", "models")}
        )
        times = "once" if earlier == 1 else f"{earlier} times"
        print(f"this run uses the test period; earlier runs used it {times}")
    print("\n".join(_scores_text(table, p_values)))
    for lines in (cap_lines, range_lines):
        if lines:
            print("\n" + "\n".join(lines))
    record["duration_s"] = round(time.monotonic() - started, 1)
    folder = save_run(
        store.root / "backtests" / f"{now:%Y%m%dT%H%M%SZ}-{window.name}", results, record
    )
    print(f"saved {folder}")
    return 0


def _last_price_day(prices: pd.DataFrame) -> date:
    known = prices.loc[(prices["zone"] == TARGET_ZONE) & prices["price"].notna(), "hour_utc"]
    if known.empty:
        raise ConfigError("there are no Ukrainian prices yet: run `uapf fetch prices`, then build")
    last: date = pd.Timestamp(known.max()).tz_convert(KYIV).date()
    return last


def _require_pytorch() -> None:
    """So that a missing PyTorch stops a command before it starts."""
    try:
        training_module()
    except ConfigError as error:
        raise ConfigError(f"{error}, or forecast with `--trees-only`") from None


def _forecast(args: argparse.Namespace, store: DataStore, services: Services) -> int:
    started = time.monotonic()
    absent = [name for name in ("prices", "weather", "rates") if not store.has_table(name)]
    if absent:
        raise ConfigError(
            f"there is no {' or '.join(absent)} table yet: fetch the sources, then `uapf build`"
        )
    prices = store.read_table("prices")
    last_price_day = _last_price_day(prices)
    day = args.day or last_price_day + timedelta(days=1)
    weather, rates = store.read_table("weather"), store.read_table("rates")
    dataset = build_dataset(prices, weather, rates, load_caps(args.caps), through=day)
    require_inputs(dataset, day, services.today())
    if not args.trees_only:
        _require_pytorch()
    forecast = forecast_day(
        dataset,
        day,
        ranges=TREES_ONLY if args.trees_only else CHOSEN_RANGES,
        jobs=args.jobs,
        calibration_days=args.calibration_days,
    )
    now = services.now()
    print("\n".join(forecast_lines(forecast, now)))
    record = {
        "created_utc": now.isoformat(),
        "uapf_version": __version__,
        "day": day,
        "auction_close_utc": auction_close(day).isoformat(),
        "replay": now >= auction_close(day),
        "last_price_day": last_price_day,
        "calibration_days": args.calibration_days,
        "calibrated_on": forecast.calibrated_on,
        "hours_without_weather": forecast.without_weather,
        "models": forecast.models,
        "jobs": args.jobs,
        "data_manifest_sha256": hashlib.sha256(store.manifest_path.read_bytes()).hexdigest(),
        **services.provenance(),
        "duration_s": round(time.monotonic() - started, 1),
    }
    folder = save_forecast(
        store.root / "forecasts" / f"{now:%Y%m%dT%H%M%SZ}-{day}", forecast, record
    )
    print(f"saved {folder}")
    return 0


def _daily(args: argparse.Namespace, store: DataStore, services: Services) -> int:
    """The data brought up to date, tomorrow's forecast while its auction is open, and the live
    record. Once that forecast is there, a run does nothing."""
    day = open_day(services.now())
    steps = list(UPDATE)
    if day is not None:
        ranges = TREES_ONLY if args.trees_only else CHOSEN_RANGES
        made = finished(store.root / "forecasts", day, model_names(ranges))
        if made is not None:
            print(f"the forecast for {day} is there: {made}")
            return 0
        steps.append(
            f"forecast --day {day} --jobs {args.jobs} --calibration-days {args.calibration_days}"
            + (" --trees-only" if args.trees_only else "")
        )
    if not args.trees_only:
        _require_pytorch()
    shared = ["--data-dir", str(store.root), *(["--caps", str(args.caps)] if args.caps else [])]
    for step in steps:
        failed = _dispatch(build_parser().parse_args([*shared, *step.split()]), store, services)
        if failed:
            return failed
    if day is None:
        print("no forecast now: tomorrow's auction has closed, the next can be made from midnight")
    return _forecasts(store)


def _report(args: argparse.Namespace, store: DataStore, services: Services) -> int:
    # Imported here so that only this command loads matplotlib.
    from ua_power_forecast.report import REQUIRED, report_facts, write_report

    folder = find_run(store.root / "backtests", args.period, REQUIRED)
    forecasts, record = read_run(folder)
    facts = report_facts(forecasts, record, run=folder.name, week=args.week)
    now = services.now()
    out = args.out or store.root / "reports" / f"{now:%Y%m%dT%H%M%SZ}-{args.period}"
    written = write_report(out, facts, written=now.astimezone(KYIV).date())
    print(f"wrote {written / 'report.md'} and report.html from run {folder.name}")
    return 0


def _duration(seconds: object) -> str:
    if not isinstance(seconds, int | float) or pd.isna(seconds):
        return "-"
    if seconds < 120:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min" if seconds < 7200 else f"{seconds / 3600:.1f} h"


def _code_names(records: pd.DataFrame) -> list[str]:
    """The start of each record's commit, with + when tracked files had changed since."""
    return [
        "-" if pd.isna(commit) else f"{commit:.7}{'+' if dirty else ''}"
        for commit, dirty in zip(records["commit"], records["dirty"], strict=True)
    ]


def _runs(store: DataStore) -> int:
    backtests = store.root / "backtests"
    runs = run_summaries(backtests)
    if runs.empty:
        print(f"no saved runs in {backtests}; run `uapf backtest`")
        return 0

    def text(value: object, pattern: str = "{}") -> str:
        return "-" if value is None or pd.isna(value) else pattern.format(value)

    table = pd.DataFrame(
        {
            "run": runs["run"],
            "days": runs["first_day"] + " to " + runs["last_day"],
            "code": _code_names(runs),
            "data": [text(sha, "{:.8}") for sha in runs["data"]],
            "time": [_duration(seconds) for seconds in runs["duration_s"]],
            "best model": [text(name) for name in runs["best_model"]],
            "MAE": [text(mae, "{:,.1f}") for mae in runs["best_mae"]],
            "rMAE": [text(rmae, "{:.3f}") for rmae in runs["best_rmae"]],
            "best range": [text(name) for name in runs["best_range"]],
            "90% held": [text(cover, "{:.1%}") for cover in runs["range_cover_90"]],
        }
    )
    print(table.to_string(index=False))
    print("code: + marks changes not yet committed; data: the start of the data manifest's hash")
    return 0


def _forecasts(store: DataStore) -> int:
    folder = store.root / "forecasts"
    if not store.has_table("hourly"):
        raise ConfigError("there is no hourly table yet: fetch the prices, then run `uapf build`")
    live = live_forecasts(folder, store.read_table("hourly"))
    if live.empty:
        print(f"no live forecasts in {folder}; run `uapf forecast` before an auction closes")
        return 0

    def text(value: float, pattern: str) -> str:
        return "-" if pd.isna(value) else pattern.format(value)

    made = live["created_utc"].dt.tz_convert(KYIV)
    table = pd.DataFrame(
        {
            "day": live["day"],
            "made, Kyiv time": made.dt.strftime("%Y-%m-%d %H:%M"),
            "from": live["source"],
            "code": _code_names(live),
            "hours": live["hours"],
            "MAE": [text(mae, "{:,.0f}") for mae in live["mae"]],
            "naive": [text(mae, "{:,.0f}") for mae in live["naive_mae"]],
            "50% held": [text(share, "{:.0%}") for share in live["held_50"]],
            "90% held": [text(share, "{:.0%}") for share in live["held_90"]],
        }
    )
    print(table.to_string(index=False))
    scores = overall(live)
    if scores:
        print(
            f"over {scores['days']} day{'s' if scores['days'] > 1 else ''}, by the last forecast "
            f"before each close: MAE {scores['mae']:,.0f} against {scores['naive_mae']:,.0f} for "
            f"the naive forecast; the 90% range held {scores['held_90']:.0%} of {scores['hours']} "
            "prices"
        )
    waiting = sorted({str(day) for day in live.loc[live["hours"] == 0, "day"]})
    if waiting:
        days = ", ".join(waiting)
        print(f"no prices yet for {days}: fetch them after the auction, then `uapf build`")
    return 0


def _dispatch(args: argparse.Namespace, store: DataStore, services: Services) -> int:
    commands: dict[str, Callable[[], int]] = {
        "token": lambda: _token(args, services),
        "fetch": lambda: _fetch(args, store, services),
        "build": lambda: _build(args, store),
        "check": lambda: _check(store),
        "runs": lambda: _runs(store),
        "forecasts": lambda: _forecasts(store),
        "pack": lambda: _pack(args, store),
        "backtest": lambda: _backtest(args, store, services),
        "forecast": lambda: _forecast(args, store, services),
        "daily": lambda: _daily(args, store, services),
        "report": lambda: _report(args, store, services),
    }
    return commands[args.command]()


def run(argv: Sequence[str] | None = None, services: Services | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    store = DataStore(args.data_dir.resolve())
    if args.command != "token":
        log.info("data folder: %s", store.root)
    services = services or default_services()
    try:
        with store.lock() if args.command in WRITERS else nullcontext():
            return _dispatch(args, store, services)
    except UapfError as error:
        notes = getattr(error, "__notes__", [])  # such as the model and the day that failed
        print("uapf:", "; ".join([str(error), *notes]), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        # Ctrl+C is the user's choice, not a failure: one line, and the shell's code for SIGINT.
        print("\nuapf: cancelled", file=sys.stderr)
        return 130


def main() -> None:
    sys.exit(run())
