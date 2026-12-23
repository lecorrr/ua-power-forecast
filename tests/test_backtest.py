from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import NoReturn

import numpy as np
import pandas as pd
import pytest
from helpers import synthetic_hourly, with_cap_hits

from ua_power_forecast import cli, models
from ua_power_forecast.backtest import (
    PERIODS,
    RESULT_COLUMNS,
    TEST,
    VALIDATION,
    Forecaster,
    Period,
    averaged,
    record_test_use,
    run_backtest,
    save_run,
    window,
)
from ua_power_forecast.baselines import BASELINES, Naive
from ua_power_forecast.cutoff import Information
from ua_power_forecast.errors import BacktestError, DatasetError, StoreError
from ua_power_forecast.lear import Lear
from ua_power_forecast.ranges import QUANTILES, NaiveQuantile, quantile_name
from ua_power_forecast.store import DataStore

NOW = datetime(2026, 12, 18, 9, 0, tzinfo=UTC)
PROVENANCE: dict[str, object] = {
    "code": {"git_commit": "c9fe6cc", "git_dirty": False},
    "environment": {"python": "3.13.7", "cpus": 24},
}


def test_every_hour_of_every_day_gets_a_forecast_from_every_model(spring: pd.DataFrame) -> None:
    days = Period("custom", date(2026, 3, 25), date(2026, 3, 31)).days()  # 29 March has 23 hours
    hours = spring.loc[spring["local_date"].isin(days)].set_index("hour_utc")

    results = run_backtest(spring, list(BASELINES.values()), days)

    assert list(results.columns) == list(RESULT_COLUMNS)
    assert len(results) == len(hours) * len(BASELINES)
    naive = results[results["model"] == "naive"].set_index("hour_utc")
    pd.testing.assert_series_equal(naive["actual"], hours["price_uah"], check_names=False)
    pd.testing.assert_series_equal(naive["cap_max_uah"], hours["cap_max_uah"])
    pd.testing.assert_series_equal(naive["cap_min_uah"], hours["cap_min_uah"])


def test_splitting_the_days_across_processes_gives_the_same_forecasts(
    spring: pd.DataFrame,
) -> None:
    days = Period("custom", date(2026, 3, 25), date(2026, 3, 31)).days()
    models = list(BASELINES.values())

    alone = run_backtest(spring, models, days)
    split = run_backtest(spring, models, days, jobs=3)

    pd.testing.assert_frame_equal(alone, split)


@pytest.mark.parametrize("jobs", [1, 2])
def test_progress_is_told_day_by_day(spring: pd.DataFrame, jobs: int) -> None:
    days = Period("custom", date(2026, 3, 25), date(2026, 3, 31)).days()
    told: list[int] = []

    run_backtest(spring, [BASELINES["naive"]], days, jobs=jobs, progress=told.append)

    assert told == [1, 2, 3, 4, 5, 6, 7]


@pytest.mark.parametrize("jobs", [1, 2])
def test_a_model_that_fails_stops_the_run_and_is_named_with_the_day(
    spring: pd.DataFrame, jobs: int
) -> None:
    days = Period("custom", date(2026, 3, 1), date(2026, 3, 31)).days()
    told: list[int] = []

    with pytest.raises(DatasetError, match="LEAR needs the column 'price_eur_xx'") as failure:
        run_backtest(spring, [Lear(neighbours=("xx",))], days, jobs=jobs, progress=told.append)

    assert failure.value.__notes__ == ["lear failed on 2026-03-01"]
    assert told == []


def test_days_missing_from_the_table_are_refused_before_any_forecast(spring: pd.DataFrame) -> None:
    days = [date(2026, 4, 10), date(2026, 4, 11), date(2026, 4, 12)]

    with pytest.raises(BacktestError, match="no hours on 2 of the 3 days, the first is 2026-04-11"):
        run_backtest(spring, [BASELINES["naive"]], days)


@pytest.mark.parametrize(("models", "days"), [([], [date(2026, 3, 20)]), (["naive"], [])])
def test_a_backtest_needs_a_model_and_a_day(
    spring: pd.DataFrame, models: list[str], days: list[date]
) -> None:
    with pytest.raises(BacktestError, match="at least one model and one day"):
        run_backtest(spring, [BASELINES[name] for name in models], days)


@dataclass(frozen=True)
class Fixed:
    """A model that returns the same values whatever it is told."""

    name: str
    values: tuple[float, ...]

    def forecast(self, information: Information) -> np.ndarray:
        return np.array(self.values)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ((1.0, 2.0, 3.0), "fixed gave 3 values for the 24 hours of 2026-03-20"),
        ((np.inf,) * 24, "fixed gave an infinite forecast for 2026-03-20"),
    ],
)
def test_output_that_is_not_a_forecast_is_refused(
    spring: pd.DataFrame, values: tuple[float, ...], message: str
) -> None:
    with pytest.raises(BacktestError, match=message):
        run_backtest(spring, [Fixed("fixed", values)], [date(2026, 3, 20)])


def test_the_test_year_follows_the_validation_year() -> None:
    assert VALIDATION.last + timedelta(days=1) == TEST.first
    assert len(VALIDATION.days()) == len(TEST.days()) == 365
    assert set(PERIODS) == {"validation", "test"}


def test_a_window_is_the_period_itself_or_custom_days() -> None:
    assert window(VALIDATION) is VALIDATION
    assert window(VALIDATION, VALIDATION.first, VALIDATION.last) is VALIDATION
    assert window(VALIDATION, until=date(2024, 12, 31)) == Period(
        "custom", date(2024, 12, 1), date(2024, 12, 31)
    )
    with pytest.raises(BacktestError, match="end on 2024-12-01, before it starts on 2025-01-01"):
        window(VALIDATION, date(2025, 1, 1), date(2024, 12, 1))


def test_the_average_of_models_is_their_mean_hour_by_hour(spring: pd.DataFrame) -> None:
    results = run_backtest(spring, list(BASELINES.values()), [date(2026, 3, 29)])  # 23 hours
    results.loc[(results["model"] == "naive_d7") & (results["hour_index"] == 5), "forecast"] = (
        np.nan
    )

    mean = averaged(results, ("naive_d1", "naive_d7"), "both")

    by_model = {name: rows.reset_index(drop=True) for name, rows in results.groupby("model")}
    assert list(mean.columns) == list(RESULT_COLUMNS)
    assert set(mean["model"]) == {"both"}
    expected = (by_model["naive_d1"]["forecast"] + by_model["naive_d7"]["forecast"]) / 2
    np.testing.assert_allclose(mean["forecast"], expected)
    assert list(np.flatnonzero(mean["forecast"].isna())) == [5]
    np.testing.assert_array_equal(mean["actual"], by_model["naive"]["actual"])


def test_an_average_of_a_model_that_did_not_run_is_refused(spring: pd.DataFrame) -> None:
    results = run_backtest(spring, [BASELINES["naive"]], [date(2026, 3, 28)])

    with pytest.raises(BacktestError, match="no forecasts from mlp in these results"):
        averaged(results, ("naive", "mlp"), "both")


def test_a_run_is_saved_whole_or_not_at_all(tmp_path: Path, spring: pd.DataFrame) -> None:
    results = run_backtest(spring, [BASELINES["naive"]], [date(2026, 3, 20)])

    folder = save_run(tmp_path / "backtests" / "run", results, {"models": ["naive"]})

    assert sorted(path.name for path in folder.iterdir()) == ["forecasts.parquet", "run.json"]
    assert not (tmp_path / "backtests" / "run.partial").exists()
    with pytest.raises(StoreError, match="already exists"):
        save_run(folder, results, {})


def test_the_ledger_counts_the_earlier_uses_of_the_test_period(tmp_path: Path) -> None:
    ledger = tmp_path / "test-ledger.jsonl"

    assert record_test_use(ledger, {"run": 1}) == 0
    assert record_test_use(ledger, {"run": 2}) == 1
    assert [json.loads(line)["run"] for line in ledger.read_text().splitlines()] == [1, 2]


# -- the command ------------------------------------------------------------------------------


def offline(now: datetime = NOW) -> cli.Services:
    """Services for a command that must not touch the network."""

    def refuse(*_: object) -> NoReturn:
        raise AssertionError("a backtest must not use the network")

    return cli.Services(
        today=now.date,
        session=refuse,
        entsoe_client=refuse,
        token=refuse,
        now=lambda: now,
        provenance=lambda: PROVENANCE,
    )


def store_with_hourly(tmp_path: Path, first: date, last: date) -> DataStore:
    store = DataStore(tmp_path / "data")
    store.write_table("hourly", synthetic_hourly(first, last))
    return store


def backtest(store: DataStore, *args: str, now: datetime = NOW) -> int:
    return cli.run(["--data-dir", str(store.root), "backtest", *args], services=offline(now))


def test_the_command_names_the_model_and_the_day_that_failed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = store_with_hourly(tmp_path, date(2024, 11, 1), date(2024, 12, 20))
    store.write_table("hourly", store.read_table("hourly").drop(columns=["price_eur_hu"]))

    days = ("--since", "2024-12-02", "--until", "2024-12-15")
    assert backtest(store, *days, "--models", "lear", "--jobs", "1") == 1

    message = capsys.readouterr().err.strip()
    assert message.startswith("uapf: LEAR needs the column 'price_eur_hu'")
    assert message.endswith("; lear failed on 2024-12-02")
    assert not (store.root / "backtests").exists()


def test_a_run_of_more_than_a_minute_logs_its_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    store = store_with_hourly(tmp_path, date(2024, 11, 1), date(2024, 12, 31))
    clock = iter(range(0, 10_000, 20))  # every look at the clock finds it 20 s later
    monkeypatch.setattr(cli, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    caplog.set_level("INFO")

    days = ("--since", "2024-12-02", "--until", "2024-12-21")
    assert backtest(store, *days, "--models", "naive", "--jobs", "1") == 0

    lines = [line for line in caplog.messages if "of 20 days" in line]
    # Days 2 and 4 come within the minute; after it, every tenth is two looks at the clock.
    assert lines[:2] == ["6 of 20 days, 80 s", "8 of 20 days, 2 min"]
    assert [line.split()[0] for line in lines] == ["6", "8", "10", "12", "14", "16", "18"]


def test_backtest_prints_the_scores_and_saves_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = store_with_hourly(tmp_path, date(2024, 11, 1), date(2024, 12, 20))

    days = ("--since", "2024-12-02", "--until", "2024-12-15")
    assert backtest(store, *days, "--models", "naive_d1,naive_d7", "--jobs", "1") == 0

    lines = capsys.readouterr().out.splitlines()
    assert "custom: 2024-12-02 to 2024-12-15, 14 days" in lines
    assert [line.split()[0] for line in lines[2:5]] == ["naive", "naive_d1", "naive_d7"]
    folder = store.root / "backtests" / "20261218T090000Z-custom"
    record = json.loads((folder / "run.json").read_text())
    assert record["models"] == ["naive", "naive_d1", "naive_d7"]
    assert (
        record["data_manifest_sha256"]
        == hashlib.sha256(store.manifest_path.read_bytes()).hexdigest()
    )
    assert set(record["p_beats_naive"]) == {"naive_d1", "naive_d7"}
    assert {key: record[key] for key in PROVENANCE} == PROVENANCE
    assert record["duration_s"] >= 0
    assert pd.read_parquet(folder / "forecasts.parquet")["model"].nunique() == 3
    assert not (store.root / "backtests" / "test-ledger.jsonl").exists()


def test_each_run_that_touches_the_test_period_is_counted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = store_with_hourly(tmp_path, date(2025, 11, 15), date(2025, 12, 10))
    days = ("--since", "2025-11-28", "--until", "2025-12-05", "--models", "naive")

    assert backtest(store, *days) == 0
    assert backtest(store, *days, now=NOW + timedelta(minutes=5)) == 0

    out = capsys.readouterr().out
    assert "this run uses the test period; earlier runs used it 0 times" in out
    assert "this run uses the test period; earlier runs used it once" in out


def test_without_an_hourly_table_the_command_says_what_to_do(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert backtest(DataStore(tmp_path / "data")) == 1
    assert "fetch the prices, then run `uapf build`" in capsys.readouterr().err


def test_an_unknown_model_is_refused_with_the_known_ones(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        backtest(DataStore(tmp_path / "data"), "--models", "naive,arima")
    assert (
        "models must be 'all' or come from naive,naive_d1,naive_d7,lear,gbm,gbm_level,dnn,mlp,"
        "gru,cap_base_rate,cap_gbm,naive_range,gbm_range,mlp_range" in capsys.readouterr().err
    )


def test_the_fitted_models_run_from_the_command_with_their_own_inputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = store_with_hourly(tmp_path, date(2024, 2, 1), date(2025, 2, 10))
    days = ("--since", "2025-02-03", "--until", "2025-02-04")

    assert backtest(store, *days, "--models", "lear,gbm,gbm_level", "--jobs", "1") == 0

    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines[2:6]] == ["naive", "lear", "gbm", "gbm_level"]
    record = json.loads(
        (store.root / "backtests" / "20261218T090000Z-custom" / "run.json").read_text()
    )
    settings = record["settings"]
    assert settings["lear"].startswith("Lear(name='lear', windows=(364, 728)")
    assert settings["gbm"].startswith("Gbm(name='gbm', target='change', loss='l1', window=364")
    assert settings["gbm_level"].startswith("Gbm(name='gbm_level', target='level'")
    assert all(record["scores"][name]["rmae"] < 1 for name in ("lear", "gbm", "gbm_level"))
    assert record["jobs"] == 1


def test_cap_models_are_scored_apart_against_their_own_baseline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = DataStore(tmp_path / "data")
    hourly = with_cap_hits(synthetic_hourly(date(2024, 2, 1), date(2025, 2, 10)))
    store.write_table("hourly", hourly)
    days = ("--since", "2025-02-03", "--until", "2025-02-07")

    assert backtest(store, *days, "--models", "cap_gbm", "--jobs", "1") == 0

    lines = capsys.readouterr().out.splitlines()
    start = next(n for n, line in enumerate(lines) if line.startswith("hours at the cap: "))
    assert [line.split()[0] for line in lines[start + 2 :]][:2] == ["cap_base_rate", "cap_gbm"]
    record = json.loads(
        (store.root / "backtests" / "20261218T090000Z-custom" / "run.json").read_text()
    )
    assert record["models"] == ["naive", "cap_base_rate", "cap_gbm"]
    assert set(record["cap_scores"]) == {"cap_base_rate", "cap_gbm"}
    assert set(record["p_beats_cap_base_rate"]) == {"cap_gbm"}
    reliability = record["cap_reliability"]["cap_gbm"]
    assert sum(row["hours"] for row in reliability) == record["cap_scores"]["cap_gbm"]["hours"]
    assert record["cap_scores"]["cap_gbm"]["hours"] == 5 * 24


def test_with_the_classifier_the_fitted_models_are_scored_cap_aware_as_well(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = DataStore(tmp_path / "data")
    store.write_table(
        "hourly", with_cap_hits(synthetic_hourly(date(2024, 2, 1), date(2025, 2, 10)))
    )
    days = ("--since", "2025-02-03", "--until", "2025-02-05")

    assert backtest(store, *days, "--models", "gbm,cap_gbm", "--jobs", "1") == 0

    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines[2:5]] == ["naive", "gbm", "gbm+cap"]
    folder = store.root / "backtests" / "20261218T090000Z-custom"
    record = json.loads((folder / "run.json").read_text())
    assert record["models"] == ["naive", "gbm", "gbm+cap", "cap_base_rate", "cap_gbm"]
    assert set(record["p_beats_naive"]) == {"gbm", "gbm+cap"}
    forecasts = pd.read_parquet(folder / "forecasts.parquet")
    aware = forecasts.loc[forecasts["model"] == "gbm+cap"]
    assert len(aware) == 3 * 24
    assert (aware["forecast"] <= aware["cap_max_uah"]).all()


def test_a_model_can_give_several_sets_of_values_at_once(spring: pd.DataFrame) -> None:
    @dataclass(frozen=True)
    class Pair:
        name: str = "pair"

        def forecast(self, information: Information) -> dict[str, np.ndarray]:
            hours = information.target["local_hour"].to_numpy(dtype=float)
            return {"pair_low": hours, "pair_high": hours + 100}

    results = run_backtest(spring, [Pair()], [date(2026, 3, 28)])

    wide = results.pivot(index="hour_index", columns="model", values="forecast")
    assert list(wide.columns) == ["pair_high", "pair_low"]
    np.testing.assert_array_equal(wide["pair_high"] - wide["pair_low"], np.full(24, 100.0))


def test_the_trees_and_the_network_are_also_scored_as_their_mean(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Naive forecasts under the two models' names: this is about the command, not the models.
    for name, stand_in in (("gbm", "naive_d1"), ("mlp", "naive_d7")):
        monkeypatch.setitem(models.FORECASTERS, name, Naive(name, BASELINES[stand_in].weekly_on))
    monkeypatch.setattr(cli, "training_module", lambda: None)
    store = DataStore(tmp_path / "data")
    store.write_table(
        "hourly", with_cap_hits(synthetic_hourly(date(2024, 2, 1), date(2025, 2, 10)))
    )
    days = ("--since", "2025-02-03", "--until", "2025-02-04", "--jobs", "1")

    assert backtest(store, *days, "--models", "gbm,mlp,cap_gbm") == 0

    names = ["naive", "gbm", "mlp", "gbm+mlp", "gbm+cap", "mlp+cap", "gbm+mlp+cap"]
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines[2:9]] == names
    record = json.loads(
        (store.root / "backtests" / "20261218T090000Z-custom" / "run.json").read_text()
    )
    assert record["models"] == [*names, "cap_base_rate", "cap_gbm"]
    assert set(record["settings"]) == {"naive", "gbm", "mlp", "cap_base_rate", "cap_gbm"}


def test_without_pytorch_a_run_with_a_network_stops_before_it_starts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    store = store_with_hourly(tmp_path, date(2024, 11, 1), date(2024, 12, 20))

    assert backtest(store, "--since", "2024-12-02", "--models", "lear,mlp") == 1

    assert "need PyTorch, which is optional: run `uv sync --extra neural`" in (
        capsys.readouterr().err
    )
    assert not (store.root / "backtests").exists()


def test_the_networks_run_only_when_asked_for() -> None:
    parser = cli.build_parser()

    assert not set(models.NEURAL) & set(parser.parse_args(["backtest"]).models)
    assert parser.parse_args(["backtest", "--models", "all"]).models == list(models.MODEL_NAMES)


def test_the_networks_run_from_the_command_as_they_are_shipped(
    training: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = store_with_hourly(tmp_path, date(2024, 2, 1), date(2025, 2, 10))
    day = ("--since", "2025-02-03", "--until", "2025-02-03", "--jobs", "1")

    assert backtest(store, *day, "--models", "dnn,mlp,gru") == 0

    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines[2:6]] == ["naive", "dnn", "mlp", "gru"]
    record = json.loads(
        (store.root / "backtests" / "20261218T090000Z-custom" / "run.json").read_text()
    )
    assert record["settings"]["gru"].startswith("HourNetwork(name='gru', recurrent=48, ")
    assert all(record["scores"][name]["hours"] == 24 for name in ("dnn", "mlp", "gru"))


def test_range_families_are_scored_apart_against_the_naive_range(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = DataStore(tmp_path / "data")
    store.write_table(
        "hourly", with_cap_hits(synthetic_hourly(date(2024, 2, 1), date(2025, 2, 10)))
    )
    days = ("--since", "2025-02-03", "--until", "2025-02-04")
    models = ("--models", "gbm_range,cap_gbm", "--calibration-days", "2")

    assert backtest(store, *days, *models, "--jobs", "1") == 0

    lines = capsys.readouterr().out.splitlines()
    start = next(n for n, line in enumerate(lines) if line.startswith("price ranges"))
    assert lines[start] == "price ranges over 48 hours, from five quantiles of each hour's price:"
    families = ["naive", "gbm", "gbm+cap", "gbm+cqr", "gbm+cap+cqr"]
    assert [line.split()[0] for line in lines[start + 2 : start + 7]] == families
    folder = store.root / "backtests" / "20261218T090000Z-custom"
    record = json.loads((folder / "run.json").read_text())
    assert record["models"] == ["naive", "cap_base_rate", "cap_gbm", "naive_range", "gbm_range"]
    assert list(record["range_scores"]) == families
    assert set(record["p_beats_naive_range"]) == set(families[1:])
    assert record["calibration_days"] == 2
    forecasts = pd.read_parquet(folder / "forecasts.parquet")
    assert forecasts["local_date"].min() == date(2025, 2, 3)  # the warm-up days are not kept
    for top in ("gbm_q95+cap", "gbm_q95+cap+cqr"):
        hours = forecasts.loc[forecasts["model"] == top]
        assert len(hours) == 2 * 24
        assert (hours["forecast"] <= hours["cap_max_uah"]).all()


def test_the_ranges_of_the_trees_and_the_network_are_also_scored_as_their_mean(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Naive ranges over two histories stand in for both models: this is about the command.
    for family, days_back in (("gbm", 56), ("mlp", 112)):
        stand_ins: list[Forecaster] = [
            NaiveQuantile(quantile_name(family, q), q, window=days_back) for q in QUANTILES
        ]
        monkeypatch.setitem(models.RANGE_FAMILIES, f"{family}_range", (family, stand_ins))
    monkeypatch.setattr(cli, "training_module", lambda: None)
    store = DataStore(tmp_path / "data")
    store.write_table(
        "hourly", with_cap_hits(synthetic_hourly(date(2024, 6, 1), date(2025, 2, 10)))
    )
    days = ("--since", "2025-02-03", "--until", "2025-02-04", "--calibration-days", "2")

    assert backtest(store, *days, "--models", "gbm_range,mlp_range,cap_gbm", "--jobs", "1") == 0

    lines = capsys.readouterr().out.splitlines()
    start = next(n for n, line in enumerate(lines) if line.startswith("price ranges"))
    fitted = ["gbm", "mlp", "gbm+mlp"]
    families = [
        "naive",
        *fitted,
        *(f"{name}+cap" for name in fitted),
        *(f"{name}+cqr" for name in fitted),
        *(f"{name}+cap+cqr" for name in fitted),
    ]
    assert [line.split()[0] for line in lines[start + 2 : start + 2 + len(families)]] == families
    folder = store.root / "backtests" / "20261218T090000Z-custom"
    forecasts = pd.read_parquet(folder / "forecasts.parquet")
    wide = forecasts.pivot(index="hour_utc", columns="model", values="forecast")
    for q in QUANTILES:
        gbm, mlp, mean = (wide[quantile_name(name, q)] for name in fitted)
        np.testing.assert_allclose(mean, (gbm + mlp) / 2)


def test_the_naive_range_alone_needs_no_warm_up(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = store_with_hourly(tmp_path, date(2024, 10, 1), date(2024, 12, 20))
    days = ("--since", "2024-12-02", "--until", "2024-12-03")

    assert backtest(store, *days, "--models", "naive_range", "--jobs", "1") == 0

    out = capsys.readouterr().out
    assert "price ranges over 48 hours, from five quantiles of each hour's price:" in out
    record = json.loads(
        (store.root / "backtests" / "20261218T090000Z-custom" / "run.json").read_text()
    )
    assert list(record["range_scores"]) == ["naive"]
    assert record["p_beats_naive_range"] == {}


@pytest.mark.parametrize(
    ("option", "what"), [("--jobs", "jobs"), ("--calibration-days", "calibration days")]
)
@pytest.mark.parametrize("value", ["0", "-2", "many"])
def test_counts_must_be_positive_whole_numbers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], option: str, what: str, value: str
) -> None:
    with pytest.raises(SystemExit):
        backtest(DataStore(tmp_path / "data"), option, value)
    assert f"{what} must be a whole number of 1 or more; got {value!r}" in capsys.readouterr().err


def test_the_runs_command_lists_saved_runs_with_their_code_and_best_scores(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = store_with_hourly(tmp_path, date(2024, 11, 1), date(2024, 12, 20))
    days = ("--since", "2024-12-02", "--until", "2024-12-03")
    assert backtest(store, *days, "--models", "naive_d1", "--jobs", "1") == 0
    capsys.readouterr()

    assert cli.run(["--data-dir", str(store.root), "runs"], services=offline()) == 0

    header, row, note = capsys.readouterr().out.splitlines()
    assert header.split() == [
        "run", "days", "code", "data", "time", "best", "model", "MAE", "rMAE", "best", "range",
        "90%", "held",
    ]  # fmt: skip
    manifest = hashlib.sha256(store.manifest_path.read_bytes()).hexdigest()
    words = row.split()
    assert words[:6] == [
        "20261218T090000Z-custom", "2024-12-02", "to", "2024-12-03", "c9fe6cc", manifest[:8],
    ]  # fmt: skip
    assert words[6].isdigit()  # seconds, however fast the machine
    assert words[7] == "s"
    assert words[-2:] == ["-", "-"]  # no range family ran
    assert note.startswith("code: + marks changes not yet committed")


def test_the_runs_command_says_when_there_are_none(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = DataStore(tmp_path / "data")

    assert cli.run(["--data-dir", str(store.root), "runs"], services=offline()) == 0

    assert "no saved runs in" in capsys.readouterr().out
