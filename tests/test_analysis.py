from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ua_power_forecast.analysis import (
    error_breakdown,
    find_run,
    mean_abs_shap,
    read_run,
    run_summaries,
)
from ua_power_forecast.errors import BacktestError
from ua_power_forecast.gbm import Gbm

# Five evening and night hours over two months. Absolute errors:
#   naive 200, 1000, 3000, 1000, 500    lear 2000, 500, 500, 600, (no forecast)
HOURS = [
    (date(2025, 1, 31), 18, 9000.0, 8800.0, 7000.0),  # at its 9,000 cap
    (date(2025, 1, 31), 3, 3000.0, 4000.0, 3500.0),
    (date(2025, 2, 1), 18, 6000.0, 9000.0, 6500.0),
    (date(2025, 2, 1), 3, 2000.0, 3000.0, 2600.0),
    (date(2025, 2, 2), 3, 2500.0, 3000.0, np.nan),  # left out: LEAR has no forecast
]


def results() -> pd.DataFrame:
    rows = []
    for n, (day, hour, actual, naive, lear) in enumerate(HOURS):
        hour_utc = pd.Timestamp(day.isoformat(), tz="UTC") + pd.Timedelta(hours=hour)
        cap = 9000.0 if hour >= 17 else 5600.0
        for model, forecast in (("naive", naive), ("lear", lear)):
            rows.append(
                {
                    "model": model,
                    "local_date": day,
                    "hour_index": n,
                    "local_hour": hour,
                    "hour_utc": hour_utc,
                    "actual": actual,
                    "cap_max_uah": cap,
                    "cap_min_uah": 10.0,
                    "forecast": forecast,
                }
            )
    return pd.DataFrame(rows)


def test_errors_break_down_by_month_by_hour_and_by_the_cap() -> None:
    by_month = error_breakdown(results(), ["lear"], "month")
    by_hour = error_breakdown(results(), ["lear"], "hour")
    by_cap = error_breakdown(results(), ["naive", "lear"], "at_cap")

    assert by_month["lear"].tolist() == pytest.approx([1250 / 600, 550 / 2000])
    assert [str(month) for month in by_month.index] == ["2025-01", "2025-02"]
    assert by_hour["lear"].tolist() == pytest.approx([550 / 1000, 1250 / 1600])  # 03:00, 18:00
    assert (by_cap.loc[True, "naive"], by_cap.loc[True, "lear"]) == (1.0, 10.0)  # 2000/200
    assert by_cap.loc[False, "lear"] == pytest.approx(1600 / 5000)


def test_absolute_errors_without_a_baseline() -> None:
    by_cap = error_breakdown(results(), ["lear"], "at_cap", baseline=None)

    assert by_cap["lear"].tolist() == [pytest.approx(1600 / 3), 2000.0]


def test_the_newest_run_that_scored_the_models_is_found_and_read(tmp_path: Path) -> None:
    for name, models, families in (
        ("20261218T120000Z-validation", ["naive", "gbm"], []),
        ("20261218T150000Z-validation", ["naive"], ["naive", "gbm+cap+cqr"]),
        ("20261218T160000Z-test", ["naive", "gbm"], []),
    ):
        (tmp_path / name).mkdir()
        saved: dict[str, dict[str, object]] = {
            "scores": {model: {} for model in models},
            "cap_scores": {"cap_gbm": {}},
            "range_scores": {family: {} for family in families},
        }
        (tmp_path / name / "run.json").write_text(json.dumps(saved))
        results().to_parquet(tmp_path / name / "forecasts.parquet")
    (tmp_path / "20261218T170000Z-validation.partial").mkdir()  # an unfinished save

    folder = find_run(tmp_path, "validation", ["gbm", "cap_gbm"])
    forecasts, record = read_run(folder)

    assert folder.name == "20261218T120000Z-validation"
    assert len(forecasts) == 2 * len(HOURS)
    assert record["cap_scores"] == {"cap_gbm": {}}
    assert find_run(tmp_path, "validation", ["cap_gbm", "gbm+cap+cqr"]).name == (
        "20261218T150000Z-validation"
    )
    # Not `uapf backtest` alone, which leaves the networks out.
    advice = "run `uapf backtest --period validation --models all`"
    with pytest.raises(
        BacktestError, match=rf"no saved validation run in .* scored lear; {advice}"
    ):
        find_run(tmp_path, "validation", ["lear"])


def test_mean_abs_shap_averages_the_explanations(long_history: pd.DataFrame) -> None:
    model = Gbm(rounds=100, learning_rate=0.15, weather=("temperature_2m",))
    days = [date(2025, 1, 8), date(2025, 1, 11)]

    importance = mean_abs_shap(model, long_history, days)

    assert importance.is_monotonic_decreasing
    assert (importance >= 0).all()
    assert {"price_d1", "hour", "weekday", "temperature_2m"} <= set(importance.index)
    assert "forecast" not in importance.index


def save_record(backtests: Path, name: str, record: dict[str, object]) -> None:
    (backtests / name).mkdir(parents=True)
    (backtests / name / "run.json").write_text(json.dumps(record))


def test_runs_are_summed_up_newest_first_with_their_best_scores(tmp_path: Path) -> None:
    save_record(
        tmp_path,
        "20261218T120000Z-validation",
        {
            "period": "validation",
            "first_day": "2024-12-01",
            "last_day": "2025-11-30",
            "data_manifest_sha256": "874a56cd" * 8,
            "code": {"git_commit": "c9fe6cc1" * 5, "git_dirty": True},
            "duration_s": 1834.5,
            "scores": {
                "naive": {"mae": 939.1, "rmae": 1.0},
                "gbm": {"mae": 820.8, "rmae": 0.874},
                "gbm+cap": {"mae": 809.9, "rmae": 0.862},
            },
            "range_scores": {
                "naive": {"pinball": 338.7, "cover_90": 0.851},
                "gbm+cap+cqr": {"pinball": 258.1, "cover_90": 0.899},
            },
        },
    )
    # Saved by an older version, without the code, the duration or ranges.
    save_record(
        tmp_path,
        "20261217T090000Z-custom",
        {"period": "custom", "first_day": "2025-01-01", "scores": {"naive": {"mae": 500.0}}},
    )
    (tmp_path / "20261218T130000Z-validation.partial").mkdir()  # an unfinished save
    (tmp_path / "test-ledger.jsonl").write_text("{}\n")

    runs = run_summaries(tmp_path).to_dict(orient="records")

    assert [run["run"] for run in runs] == [
        "20261218T120000Z-validation",
        "20261217T090000Z-custom",
    ]
    newest, older = runs
    assert {key: newest[key] for key in ("commit", "dirty", "duration_s")} == {
        "commit": "c9fe6cc1" * 5,
        "dirty": True,
        "duration_s": 1834.5,
    }
    assert (newest["best_model"], newest["best_mae"], newest["best_rmae"]) == (
        "gbm+cap",
        809.9,
        0.862,
    )
    assert (newest["best_range"], newest["range_cover_90"]) == ("gbm+cap+cqr", 0.899)
    assert older["best_model"] == "naive"
    assert all(pd.isna(older[key]) for key in ("commit", "duration_s", "best_range", "last_day"))


def test_a_folder_without_runs_sums_up_to_nothing(tmp_path: Path) -> None:
    assert run_summaries(tmp_path / "backtests").empty
