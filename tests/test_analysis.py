from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ua_power_forecast.analysis import error_breakdown, find_run, mean_abs_shap, read_run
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
    with pytest.raises(BacktestError, match=r"no saved validation run in .* scored lear"):
        find_run(tmp_path, "validation", ["lear"])


def test_mean_abs_shap_averages_the_explanations(long_history: pd.DataFrame) -> None:
    model = Gbm(rounds=100, learning_rate=0.15, weather=("temperature_2m",))
    days = [date(2025, 1, 8), date(2025, 1, 11)]

    importance = mean_abs_shap(model, long_history, days)

    assert importance.is_monotonic_decreasing
    assert (importance >= 0).all()
    assert {"price_d1", "hour", "weekday", "temperature_2m"} <= set(importance.index)
    assert "forecast" not in importance.index
