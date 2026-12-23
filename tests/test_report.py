from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import NoReturn

import pandas as pd
import pytest

from ua_power_forecast import cli
from ua_power_forecast.backtest import RESULT_COLUMNS, save_run
from ua_power_forecast.contracts import KYIV
from ua_power_forecast.errors import BacktestError
from ua_power_forecast.forecast import CHOSEN_FAMILY, chosen_quantiles
from ua_power_forecast.report import (
    Block,
    Bullets,
    Chart,
    Facts,
    Heading,
    Paragraph,
    Table,
    last_full_week,
    report_blocks,
    report_facts,
    to_html,
    to_markdown,
    write_report,
)
from ua_power_forecast.store import DataStore

FIRST, LAST = date(2025, 3, 3), date(2025, 3, 16)  # Monday to Sunday, two weeks
CAP = 5000.0
NOW = datetime(2026, 12, 22, 9, 0, tzinfo=UTC)
RUN = "20261222T080000Z-validation"


Miss = Callable[[int, int], float]  # day number from the first, clock hour -> miss


def hand_made_run(
    first: date = FIRST,
    days: int = 14,
    forecast_miss: Miss = lambda n, _: 100 if n % 2 == 0 else 600,
    benchmark_miss: Miss = lambda *_: 400,
    cap_hour: int | None = 19,
) -> pd.DataFrame:
    """Backtest results with misses that can be added up by hand. The price of clock hour h is
    1,000 + 100h, except `cap_hour` on weekdays, when it clears at the 5,000 cap. The forecast
    hits the capped hours exactly; elsewhere it misses by `forecast_miss`, coming out above the
    price, with ranges reaching 150 and 500 either side of it, up to the cap. The benchmark
    misses by `benchmark_miss`. By default: two weeks, the forecast missing by 100 on even days
    and by 600 on odd ones, the benchmark always by 400."""
    rows = []
    for n in range(days):
        day = first + timedelta(days=n)
        for hour in range(24):
            capped = hour == cap_hour and day.weekday() < 5
            price = CAP if capped else 1000.0 + 100 * hour
            forecast = price if capped else price + forecast_miss(n, hour)
            local = pd.Timestamp(day).tz_localize(KYIV) + pd.Timedelta(hours=hour)
            hour_row = {
                "local_date": day,
                "hour_index": hour,
                "local_hour": hour,
                "hour_utc": local.tz_convert("UTC"),
                "actual": price,
                "cap_max_uah": CAP,
                "cap_min_uah": 10.0,
            }
            values = {
                "naive": price - benchmark_miss(n, hour)
                if capped
                else price + benchmark_miss(n, hour),
                "cap_gbm": 0.9 if capped else 0.05,
                **{
                    model: min(forecast + offset, CAP)
                    for model, offset in zip(
                        chosen_quantiles().values(), (-500, -150, 0, 150, 500), strict=True
                    )
                },
            }
            rows += [
                hour_row | {"model": model, "forecast": value} for model, value in values.items()
            ]
    return pd.DataFrame(rows)[list(RESULT_COLUMNS)]


RECORD: dict[str, object] = {
    "period": "validation",
    "data_manifest_sha256": "874a56cd" * 8,
    "code": {"git_commit": "fe88f681" * 5, "git_dirty": False},
    "calibration_days": 28,
    "scores": {"naive": {"mae": 400.0}},
    "cap_scores": {"cap_gbm": {}},
    "range_scores": {CHOSEN_FAMILY: {}},
    "cap_reliability": {
        "cap_gbm": [
            {"low": 0.0, "high": 0.1, "hours": 326, "forecast": 0.05, "observed": 0.03},
            {"low": 0.9, "high": 1.0, "hours": 10, "forecast": 0.9, "observed": 0.86},
        ]
    },
}


@pytest.fixture(scope="module")
def facts() -> Facts:
    return report_facts(hand_made_run(), RECORD, run=RUN)


def test_the_facts_add_up_as_by_hand(facts: Facts) -> None:
    misses = facts.misses

    # Below the cap: 163 hours on even days missed by 100, 163 on odd days by 600; the 10
    # weekday 19:00 hours at the cap were hit exactly.
    assert misses["forecast"].mean() == pytest.approx((163 * 100 + 163 * 600) / 336)
    assert misses["forecast"].median() == 100
    assert misses["benchmark"].mean() == 400
    assert facts.at_cap.sum() == 10
    # Inside both ranges: the even days and the capped hours.
    assert facts.held("low_90_uah", "high_90_uah").mean() == pytest.approx(173 / 336)
    assert facts.held("low_50_uah", "high_50_uah").mean() == pytest.approx(173 / 336)
    assert facts.week_start == date(2025, 3, 10)
    assert facts.cap_chance == (0.86, 0.03)
    assert (facts.commit, facts.calibration_days) == ("fe88f681" * 5, 28)
    assert list(facts.months.index.astype(str)) == ["2025-03"]


def text_of(blocks: Sequence[object]) -> str:
    parts = []
    for block in blocks:
        if isinstance(block, Heading | Paragraph):
            parts.append(block.text)
        elif isinstance(block, Bullets):
            parts.extend(block.items)
    return "\n".join(parts)


def test_the_report_says_what_the_run_shows(facts: Facts) -> None:
    text = text_of(report_blocks(facts, date(2026, 12, 22)))

    assert "Validation year, 3 March 2025 to 16 March 2025: 14 days, 336 hours." in text
    assert (
        "missed the price by 340 UAH/MWh on average, 15% less than the benchmark of repeating "
        "an earlier day's price (400), and was closer on 50% of the days." in text
    )
    assert "in 0.0% of the hours, against 0.0% for the benchmark" in text
    assert "Its ranges held: the 90% range in 51.5% of the hours, the 50% range in 51.5%." in text
    assert "The forecast had the smaller mean miss over the month." in text
    assert "The misses fall mostly under, since no price clears above the maximum cap." in text
    assert "cleared at it; of those given under 10%, 3%." in text
    assert "A few hours of the forecast for Thursday 13 March 2025" in text
    assert "on data 874a56cd and code fe88f68." in text
    assert "the year the models were chosen on" in text


def test_a_test_year_report_drops_the_caveat_of_the_validation_year(facts: Facts) -> None:
    held_back = Facts(**{**facts.__dict__, "period": "test"})

    text = text_of(report_blocks(held_back, date(2026, 12, 22)))

    assert "Test year, 3 March 2025" in text
    assert "held back while the models were chosen" in text
    assert "the year the models were chosen on" not in text


@pytest.mark.parametrize(("miss", "said"), [(380, True), (420, False)])
def test_yesterdays_price_is_named_when_it_beat_the_benchmark(miss: float, said: bool) -> None:
    run = hand_made_run()
    first = run.drop_duplicates("hour_utc")
    yesterday = first.assign(model="naive_d1", forecast=first["actual"] + miss)

    facts = report_facts(pd.concat([run, yesterday]), RECORD, run=RUN)
    text = text_of(report_blocks(facts, date(2026, 12, 22)))

    assert facts.yesterday_mae == pytest.approx(miss)
    sentence = (
        "Repeating yesterday's price on every day did better than the benchmark here (380). The "
        "forecast's average miss was 11% less than that."
    )
    assert (sentence in text) == said
    assert ("yesterday's price" in text) == said


def test_ranges_that_keep_their_claim_are_said_to(facts: Facts) -> None:
    hours = facts.hours.copy()
    price = hours["price_uah"]
    # Ranges that hold exactly half of the hours in the 50% range and nine in ten in the 90%.
    inside_90 = pd.Series(range(len(hours)), index=hours.index) % 10 != 0
    inside_50 = pd.Series(range(len(hours)), index=hours.index) % 2 == 0
    hours["low_90_uah"] = price.where(inside_90, price + 1)
    hours["high_90_uah"] = price.where(inside_90, price + 2)
    hours["low_50_uah"] = price.where(inside_50, price + 1)
    hours["high_50_uah"] = price.where(inside_50, price + 2)
    kept = Facts(**{**facts.__dict__, "hours": hours})

    text = text_of(report_blocks(kept, date(2026, 12, 22)))

    assert "Its ranges held the price as often as they claim: the 90% range in 89.9%" in text


@pytest.mark.parametrize(
    ("first", "last", "monday"),
    [
        (date(2025, 3, 3), date(2025, 3, 16), date(2025, 3, 10)),
        (date(2025, 3, 3), date(2025, 3, 15), date(2025, 3, 3)),
        (date(2025, 3, 4), date(2025, 3, 9), None),
    ],
)
def test_the_sample_week_is_the_last_full_one(first: date, last: date, monday: date | None) -> None:
    assert last_full_week(first, last) == monday


def test_a_week_outside_the_run_is_refused() -> None:
    with pytest.raises(BacktestError, match=r"the week from 2025-03-12 is not inside run"):
        report_facts(hand_made_run(), RECORD, run=RUN, week=date(2025, 3, 12))


BLOCKS: list[Block] = [
    Heading("Title", 1),
    Paragraph("Made by `uapf report`, for prices <1,000 & more."),
    Bullets(("one", "two")),
    Table(("time", "price"), (("03:00", "1,936"),), (False, True)),
    Chart("week", "A week"),
]


def test_markdown_has_github_tables_and_chart_links() -> None:
    assert to_markdown(BLOCKS) == (
        "# Title\n\nMade by `uapf report`, for prices <1,000 & more.\n\n- one\n- two\n\n"
        "| time | price |\n|---|---:|\n| 03:00 | 1,936 |\n\n![A week](charts/week.png)\n"
    )


def test_html_escapes_text_and_carries_its_charts() -> None:
    page = to_html(BLOCKS, {"week": b"\x89PNG"}, "Title")

    assert "<p>Made by <code>uapf report</code>, for prices &lt;1,000 &amp; more.</p>" in page
    assert '<td class="number">1,936</td>' in page
    assert '<img src="data:image/png;base64,iVBORw==" alt="A week">' in page
    assert "charts/" not in page


def offline(now: datetime) -> cli.Services:
    def refuse(*_: object) -> NoReturn:
        raise AssertionError("a report must not use the network")

    return cli.Services(
        today=now.date, session=refuse, entsoe_client=refuse, token=refuse, now=lambda: now
    )


def store_with_run(tmp_path: Path) -> DataStore:
    store = DataStore(tmp_path / "data")
    save_run(store.root / "backtests" / RUN, hand_made_run(), RECORD)
    return store


def report(store: DataStore, *args: str) -> int:
    return cli.run(["--data-dir", str(store.root), "report", *args], services=offline(NOW))


def test_the_command_writes_markdown_html_and_charts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = store_with_run(tmp_path)

    assert report(store) == 0

    folder = store.root / "reports" / "20261222T090000Z-validation"
    assert capsys.readouterr().out.splitlines()[-1] == (
        f"wrote {folder / 'report.md'} and report.html from run {RUN}"
    )
    charts = sorted(path.name for path in (folder / "charts").iterdir())
    assert charts == ["monthly_held.png", "monthly_misses.png", "week.png"]
    assert all((folder / "charts" / name).read_bytes()[:4] == b"\x89PNG" for name in charts)
    markdown = (folder / "report.md").read_text()
    assert markdown.startswith("# Day-ahead electricity prices in Ukraine")
    assert "Written 22 December 2026." in markdown
    assert markdown.count("](charts/") == 3
    page = (folder / "report.html").read_text()
    assert page.count('src="data:image/png;base64,') == 3


def test_the_command_takes_a_week_and_a_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = store_with_run(tmp_path)
    out = tmp_path / "client-report"

    assert report(store, "--week", "2025-03-03", "--out", str(out)) == 0
    assert "From Monday 3 March 2025 to Sunday 9 March 2025" in (out / "report.md").read_text()

    assert report(store, "--out", str(out)) == 1
    assert "already exists" in capsys.readouterr().err


def test_the_command_needs_a_run_of_the_chosen_models(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = DataStore(tmp_path / "data")
    save_run(
        store.root / "backtests" / RUN,
        hand_made_run(),
        {**RECORD, "range_scores": {}},  # the ranges were not scored
    )

    assert report(store) == 1

    assert "no saved validation run" in capsys.readouterr().err


def test_the_record_can_lack_what_older_versions_did_not_keep() -> None:
    older = {key: value for key, value in RECORD.items() if key not in {"code", "cap_reliability"}}

    facts = report_facts(hand_made_run(), older, run=RUN)
    text = text_of(report_blocks(facts, date(2026, 12, 22)))

    assert (facts.commit, facts.cap_chance) == (None, None)
    assert "code not recorded." in text
    assert "Of the hours given a chance of the cap" not in text
    assert json.dumps(older)  # still a plain record


def test_a_gain_mostly_in_large_misses_is_said_to_be() -> None:
    # The forecast misses by 200 where the benchmark misses by 300, and by 500 at 10:00, where
    # the benchmark misses by 3,000: better in a typical hour, far better in the bad ones.
    run = hand_made_run(
        forecast_miss=lambda _, hour: 500 if hour == 10 else 200,
        benchmark_miss=lambda _, hour: 3000 if hour == 10 else 300,
    )

    text = text_of(report_blocks(report_facts(run, RECORD, run=RUN), date(2026, 12, 22)))

    assert "Most of the gain comes from fewer large misses." in text


def test_an_even_match_and_a_custom_period_are_reported_plainly() -> None:
    # 326 hours missed by 400 x 336 / 326 and 10 hit exactly: 400 on average, as the benchmark.
    run = hand_made_run(forecast_miss=lambda *_: 400 * 336 / 326)

    facts = report_facts(run, {**RECORD, "period": "custom"}, run=RUN)
    text = text_of(report_blocks(facts, date(2026, 12, 22)))

    assert "on average, about the same as the benchmark" in text
    assert "Period, 3 March 2025 to 16 March 2025" in text
    assert "models were chosen on" not in text
    assert "held back" not in text


def test_large_misses_and_the_months_the_benchmark_won_are_named() -> None:
    # Five weeks from Monday 17 February: in every hour but 10:00 both miss by 300; at 10:00
    # the benchmark misses by 3,000 and the forecast by 500; from March the forecast also
    # misses its first six hours by 900, enough to lose the month.
    run = hand_made_run(
        first=date(2025, 2, 17),
        days=35,
        forecast_miss=lambda n, hour: 900 if n >= 12 and hour < 6 else 500 if hour == 10 else 300,
        benchmark_miss=lambda _, hour: 3000 if hour == 10 else 300,
    )

    text = text_of(report_blocks(report_facts(run, RECORD, run=RUN), date(2026, 12, 22)))

    assert (
        "In a typical hour the forecast and the benchmark do about as well; the gain comes "
        "from fewer large misses." in text
    )
    assert (
        "The forecast had the smaller mean miss in 1 of the 2 months; in March 2025 the "
        "benchmark did better." in text
    )
    assert "Month by month it held between" in text


def test_a_forecast_worse_than_the_benchmark_is_said_to_be() -> None:
    run = hand_made_run(forecast_miss=lambda *_: 500, benchmark_miss=lambda *_: 400)

    text = text_of(report_blocks(report_facts(run, RECORD, run=RUN), date(2026, 12, 22)))

    # 326 hours missed by 500 and the 10 at the cap hit exactly: 485 on average, against 400.
    assert "missed the price by 485 UAH/MWh on average, 21% more than the benchmark" in text
    assert "fewer large misses" not in text


@pytest.mark.parametrize(
    ("p_value", "phrase"),
    [
        (1e-6, "far too large to be chance (Diebold-Mariano test, p < 0.001)"),
        (0.0123, "unlikely to be chance (Diebold-Mariano test, p = 0.012)"),
        (0.31, "small enough to be chance (Diebold-Mariano test, p = 0.31)"),
    ],
)
def test_the_test_of_the_difference_is_put_in_words(
    facts: Facts, p_value: float, phrase: str
) -> None:
    tested = Facts(**{**facts.__dict__, "p_value": p_value})

    assert f"The difference in mean miss is {phrase}." in text_of(
        report_blocks(tested, date(2026, 12, 22))
    )


def test_a_short_run_without_capped_hours_leaves_out_what_it_cannot_show(tmp_path: Path) -> None:
    # Tuesday to Sunday: no full week, and no hour at the cap.
    run = hand_made_run(first=date(2025, 3, 4), days=6, cap_hour=None)
    facts = report_facts(run, RECORD, run=RUN)

    text = text_of(report_blocks(facts, date(2026, 12, 22)))
    folder = write_report(tmp_path / "report", facts, written=date(2026, 12, 22))

    assert facts.week_start is None
    assert "No hour of this period cleared at the maximum price." in text
    assert "A few hours of the forecast" not in text
    assert "One week, forecast against the price" not in text
    assert sorted(path.name for path in (folder / "charts").iterdir()) == [
        "monthly_held.png",
        "monthly_misses.png",
    ]
    assert (folder / "report.md").read_text().count("](charts/") == 2


def test_a_run_without_the_chosen_forecast_is_refused() -> None:
    run = hand_made_run()

    with pytest.raises(BacktestError, match=r"has no hour with the chosen forecast and a price"):
        report_facts(run.loc[~run["model"].str.endswith("+cqr")], RECORD, run=RUN)


def test_a_reliability_table_without_its_end_bins_gives_no_cap_chance() -> None:
    reliability = {"cap_gbm": [{"low": 0.0, "high": 0.1, "hours": 336, "observed": 0.03}]}

    facts = report_facts(hand_made_run(), {**RECORD, "cap_reliability": reliability}, run=RUN)

    assert facts.cap_chance is None
