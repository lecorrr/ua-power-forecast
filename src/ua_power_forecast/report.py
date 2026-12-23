"""A report for a client: how close the forecast gets and how to read it, in plain English.

`uapf report` writes it from a saved backtest run of the chosen models: as Markdown with PNG
charts, which reads well in the repository, and as one HTML file with the charts inside, to
send or print. Every number is computed from the run when the report is written, and every
sentence that reads something into a number is written only when the run bears it out, so the
same text can describe the test year.
"""

from __future__ import annotations

import base64
import html
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from ua_power_forecast import charts
from ua_power_forecast.cap_hits import at_cap
from ua_power_forecast.contracts import LOCATIONS, NEIGHBOUR_ZONES
from ua_power_forecast.errors import BacktestError
from ua_power_forecast.evaluation import diebold_mariano
from ua_power_forecast.forecast import (
    CHOSEN_FAMILY,
    QUANTILE_COLUMNS,
    chance_text,
    chosen_quantiles,
)
from ua_power_forecast.models import CAP_CLASSIFIER
from ua_power_forecast.store import save_folder

BENCHMARK = "naive"
YESTERDAY = "naive_d1"  # the other simple rule: repeat yesterday's price, whatever the day
REQUIRED = (BENCHMARK, CAP_CLASSIFIER, CHOSEN_FAMILY)  # what a run must have scored
BIG_MISSES = (2000, 3000)  # UAH/MWh
# How far a range's share of hours may stray from its claim and still be said to keep it.
KEPT_CLAIM = 0.02
EXCERPT_HOURS = (3, 8, 13, 18, 21)  # Kyiv clock hours shown from the sample day
COUNTRIES = {"HU": "Hungary", "PL": "Poland", "RO": "Romania", "SK": "Slovakia"}
CHART_FILES = {"months": "monthly_misses.png", "held": "monthly_held.png", "week": "week.png"}
PERIOD_NAMES = {"validation": "Validation year", "test": "Test year"}
CAVEATS = {
    "validation": (
        "These figures come from the year the models were chosen on, so they may flatter the "
        "forecast a little. A later year, held back until the models are final, will give "
        "figures that cannot."
    ),
    "test": (
        "These figures come from a year held back while the models were chosen, so they show "
        "how the forecast does on prices it was not tuned to."
    ),
}


@dataclass(frozen=True)
class Heading:
    text: str
    level: int = 2


@dataclass(frozen=True)
class Paragraph:
    text: str


@dataclass(frozen=True)
class Bullets:
    items: tuple[str, ...]


@dataclass(frozen=True)
class Table:
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    numeric: tuple[bool, ...]  # columns aligned right


@dataclass(frozen=True)
class Chart:
    file: str  # a name in CHART_FILES
    caption: str


Block = Heading | Paragraph | Bullets | Table | Chart


@dataclass(frozen=True)
class Facts:
    """Everything the report says, computed from one run."""

    run: str
    period: str
    first_day: date
    last_day: date
    hours: pd.DataFrame  # one row per hour: price, caps, the forecast columns, benchmark, chance
    p_value: float
    yesterday_mae: float | None  # of YESTERDAY in the same hours, if the run scored it
    months: pd.DataFrame  # forecast_mae, benchmark_mae, held_50, held_90 by month
    cap_chance: tuple[float, float] | None  # cleared at the cap: chance of 90% or more, under 10%
    calibration_days: int | None
    week_start: date | None
    data_sha: str | None
    commit: str | None

    @property
    def misses(self) -> pd.DataFrame:
        """How far the forecast and the benchmark were from the price, hour by hour."""
        price = self.hours["price_uah"]
        return pd.DataFrame(
            {
                "forecast": (self.hours["forecast_uah"] - price).abs(),
                "benchmark": (self.hours["benchmark_uah"] - price).abs(),
            }
        )

    @property
    def at_cap(self) -> pd.Series:
        return pd.Series(
            at_cap(self.hours["price_uah"].to_numpy(), self.hours["max_cap_uah"].to_numpy()) == 1,
            index=self.hours.index,
        )

    def held(self, low: str, high: str) -> pd.Series:
        """Whether each hour's price was inside the range from column `low` to `high`."""
        price = self.hours["price_uah"]
        return (self.hours[low] <= price) & (price <= self.hours[high])


def _hours(forecasts: pd.DataFrame) -> pd.DataFrame:
    """One row per hour with a price, the chosen forecast columns, the benchmark and the cap
    chance."""
    quantiles = chosen_quantiles()
    names = {quantiles[q]: column for column, q in QUANTILE_COLUMNS.items()}
    names |= {BENCHMARK: "benchmark_uah", CAP_CLASSIFIER: "p_max_cap"}
    wide = forecasts.loc[forecasts["model"].isin(names)].pivot(
        index="hour_utc", columns="model", values="forecast"
    )
    # A model the run lacks becomes an empty column, so its hours drop out below.
    wide = wide.rename(columns=names).reindex(columns=list(names.values()))
    first = forecasts.drop_duplicates("hour_utc").set_index("hour_utc")
    table = first[["local_date", "local_hour", "actual", "cap_max_uah"]].join(wide)
    table = table.rename(columns={"actual": "price_uah", "cap_max_uah": "max_cap_uah"})
    return table.dropna(subset=["price_uah", "benchmark_uah", *QUANTILE_COLUMNS])


def _yesterday_mae(forecasts: pd.DataFrame, hours: pd.DataFrame) -> float | None:
    repeated = forecasts.loc[forecasts["model"] == YESTERDAY].set_index("hour_utc")["forecast"]
    misses = (repeated.reindex(hours.index) - hours["price_uah"]).abs()
    return None if misses.isna().any() else float(misses.mean())


def last_full_week(first: date, last: date) -> date | None:
    """The Monday of the last Monday-to-Sunday week from `first` to `last`, if there is one."""
    monday = last - timedelta(days=(last.weekday() + 1) % 7 + 6)
    return monday if monday >= first else None


def _cap_chance(record: Mapping[str, object]) -> tuple[float, float] | None:
    reliability = record.get("cap_reliability")
    if not isinstance(reliability, Mapping) or CAP_CLASSIFIER not in reliability:
        return None
    bins = {row["low"]: row["observed"] for row in reliability[CAP_CLASSIFIER]}
    if 0.9 not in bins or 0.0 not in bins:
        return None
    return float(bins[0.9]), float(bins[0.0])


def report_facts(
    forecasts: pd.DataFrame, record: Mapping[str, object], run: str, week: date | None = None
) -> Facts:
    """The facts of a saved run, with the sample week starting on `week`, by default the last
    full week of the run."""
    hours = _hours(forecasts)
    if hours.empty:
        raise BacktestError(f"run {run} has no hour with the chosen forecast and a price")
    days = sorted(set(hours["local_date"]))
    first_day, last_day = days[0], days[-1]
    if week is None:
        week = last_full_week(first_day, last_day)
    elif not first_day <= week <= last_day - timedelta(days=6):
        raise BacktestError(
            f"the week from {week} is not inside run {run}, {first_day} to {last_day}"
        )
    code = record.get("code")
    commit = code.get("git_commit") if isinstance(code, Mapping) else None
    calibration = record.get("calibration_days")
    facts = Facts(
        run=run,
        period=str(record.get("period", "custom")),
        first_day=first_day,
        last_day=last_day,
        hours=hours,
        p_value=diebold_mariano(forecasts, BENCHMARK, chosen_quantiles()[0.5]),
        yesterday_mae=_yesterday_mae(forecasts, hours),
        months=pd.DataFrame(),
        cap_chance=_cap_chance(record),
        calibration_days=calibration if isinstance(calibration, int) else None,
        week_start=week,
        data_sha=str(record["data_manifest_sha256"]) if "data_manifest_sha256" in record else None,
        commit=str(commit) if commit else None,
    )
    month = pd.to_datetime(hours["local_date"]).dt.to_period("M")
    misses = facts.misses
    months = pd.DataFrame(
        {
            "forecast_mae": misses["forecast"].groupby(month).mean(),
            "benchmark_mae": misses["benchmark"].groupby(month).mean(),
            "held_50": facts.held("low_50_uah", "high_50_uah").groupby(month).mean(),
            "held_90": facts.held("low_90_uah", "high_90_uah").groupby(month).mean(),
        }
    )
    return Facts(**{**facts.__dict__, "months": months})


def _uah(value: float) -> str:
    return f"{value:,.0f}"


def _day(day: date) -> str:
    return f"{day.day} {day:%B %Y}"


def _month(period: Hashable) -> str:
    return pd.Period(str(period), freq="M").strftime("%B %Y")


def _compared(value: float, benchmark: float) -> str:
    """How `value` compares with `benchmark`, as "14% less than" or "3% more than"."""
    change = value / benchmark - 1
    if abs(change) < 0.005:
        return "about the same as"
    return f"{abs(change):.0%} {'less' if change < 0 else 'more'} than"


def _p_value(p: float) -> str:
    if p < 0.001:
        return "far too large to be chance (Diebold-Mariano test, p < 0.001)"
    if p < 0.05:
        return f"unlikely to be chance (Diebold-Mariano test, p = {p:.3f})"
    return f"small enough to be chance (Diebold-Mariano test, p = {p:.2f})"


def _held_sentence(facts: Facts) -> str:
    held_90 = facts.held("low_90_uah", "high_90_uah").mean()
    held_50 = facts.held("low_50_uah", "high_50_uah").mean()
    kept = abs(held_90 - 0.9) <= KEPT_CLAIM and abs(held_50 - 0.5) <= KEPT_CLAIM
    lead = "Its ranges held the price as often as they claim:" if kept else "Its ranges held:"
    return f"{lead} the 90% range in {held_90:.1%} of the hours, the 50% range in {held_50:.1%}."


def _against_yesterday(facts: Facts, mae: float, benchmark: float) -> list[str]:
    """A line on the other simple rule, when it did better than the benchmark: a reader who
    thinks of it should not have to ask."""
    if facts.yesterday_mae is None or facts.yesterday_mae >= benchmark:
        return []
    return [
        "Repeating yesterday's price on every day did better than the benchmark here "
        f"({_uah(facts.yesterday_mae)}). The forecast's average miss was "
        f"{_compared(mae, facts.yesterday_mae)} that."
    ]


def _summary(facts: Facts) -> list[Block]:
    misses = facts.misses
    mae, benchmark = misses["forecast"].mean(), misses["benchmark"].mean()
    days = misses.groupby(facts.hours["local_date"]).mean()
    big = [(misses["forecast"] > b).mean() for b in BIG_MISSES]
    big_benchmark = [(misses["benchmark"] > b).mean() for b in BIG_MISSES]
    items = [
        "For every hour of the next day you get a forecast of the price, a 50% and a 90% range "
        "around it, and the chance that the hour clears at the maximum price. It is ready "
        "before the day-ahead auction closes, at 12:00 Kyiv time the day before.",
        f"Over these {len(days)} days the forecast missed the price by {_uah(mae)} UAH/MWh on "
        f"average, {_compared(mae, benchmark)} the benchmark of repeating an earlier day's "
        f"price ({_uah(benchmark)}), and was closer on "
        f"{(days['forecast'] < days['benchmark']).mean():.0%} of the days.",
        *_against_yesterday(facts, mae, benchmark),
        f"It missed by more than {_uah(BIG_MISSES[0])} UAH/MWh in {big[0]:.1%} of the hours, "
        f"against {big_benchmark[0]:.1%} for the benchmark.",
        _held_sentence(facts),
    ]
    if facts.period in CAVEATS:
        items.append(CAVEATS[facts.period])
    return [Heading("In short"), Bullets(tuple(items))]


def _excerpt(facts: Facts) -> list[Block]:
    if facts.week_start is None:
        return []
    day = facts.week_start + timedelta(days=3)
    rows = facts.hours.loc[
        (facts.hours["local_date"] == day) & facts.hours["local_hour"].isin(EXCERPT_HOURS)
    ]
    table = Table(
        ("time", "forecast", "50% range", "90% range", "chance of the cap", "price"),
        tuple(
            (
                f"{row['local_hour']:02d}:00",
                _uah(row["forecast_uah"]),
                f"{_uah(row['low_50_uah'])} to {_uah(row['high_50_uah'])}",
                f"{_uah(row['low_90_uah'])} to {_uah(row['high_90_uah'])}",
                chance_text(row["p_max_cap"]),
                _uah(row["price_uah"]),
            )
            for row in rows.to_dict(orient="records")
        ),
        (False, True, True, True, True, True),
    )
    return [
        Paragraph(
            f"A few hours of the forecast for {day:%A} {_day(day)}, with the price the auction "
            "set, which became known after it:"
        ),
        table,
    ]


def _what_you_get(facts: Facts) -> list[Block]:
    return [
        Heading("What you get each day"),
        Bullets(
            (
                "The forecast: the middle of the likely prices for the hour, in UAH/MWh. Half of "
                "the time the price comes out above it, half of the time below.",
                "The 50% range: the price should fall inside it in one hour out of two.",
                "The 90% range: the price should fall inside it in nine hours out of ten. Where "
                "it reaches the maximum price, the cap is a real possibility.",
                "The chance of the cap: how likely the hour is to clear exactly at the maximum "
                "price the regulator allows.",
            )
        ),
        *_excerpt(facts),
    ]


def _closeness(facts: Facts) -> list[Block]:
    misses = facts.misses
    mae, benchmark = misses["forecast"].mean(), misses["benchmark"].mean()
    median, median_benchmark = misses["forecast"].median(), misses["benchmark"].median()
    rows = [
        ("Mean miss, UAH/MWh", _uah(mae), _uah(benchmark)),
        ("Half of the hours missed by less than", _uah(median), _uah(median_benchmark)),
        *(
            (
                f"Hours missed by more than {_uah(limit)}",
                f"{(misses['forecast'] > limit).mean():.1%}",
                f"{(misses['benchmark'] > limit).mean():.1%}",
            )
            for limit in BIG_MISSES
        ),
    ]
    text = [
        f"The benchmark repeats the price of the same hour a day earlier, or a week earlier for "
        f"Mondays, Saturdays and Sundays. The difference in mean miss is {_p_value(facts.p_value)}."
    ]
    big = (misses["forecast"] > BIG_MISSES[0]).mean()
    big_benchmark = (misses["benchmark"] > BIG_MISSES[0]).mean()
    typical_gain = 1 - median / median_benchmark
    big_gain = 1 - big / big_benchmark if big_benchmark > 0 else 0.0
    if mae < benchmark and big_gain > typical_gain + 0.1:
        if abs(typical_gain) < 0.05:
            text.append(
                "In a typical hour the forecast and the benchmark do about as well; the gain "
                "comes from fewer large misses."
            )
        else:
            text.append("Most of the gain comes from fewer large misses.")
    worse = facts.months.loc[facts.months["forecast_mae"] > facts.months["benchmark_mae"]]
    months = len(facts.months)
    if worse.empty:
        text.append(
            "The forecast had the smaller mean miss over the month."
            if months == 1
            else f"The forecast had the smaller mean miss in every one of the {months} months."
        )
    else:
        named = ", ".join(_month(period) for period in worse.index)
        text.append(
            f"The forecast had the smaller mean miss in {months - len(worse)} of the {months} "
            f"months; in {named} the benchmark did better."
        )
    return [
        Heading("How close it gets"),
        Table(("", "forecast", "benchmark"), tuple(rows), (False, True, True)),
        Paragraph(" ".join(text)),
        Chart("months", "Mean miss of the forecast and of the benchmark, month by month"),
    ]


def _caps(facts: Facts) -> list[Block]:
    misses, capped = facts.misses, facts.at_cap
    text = (
        "The regulator, NEURC, sets the highest and the lowest price allowed in each hour. In "
        f"{capped.mean():.1%} of these hours the price cleared exactly at the maximum. The "
        "forecast moves to the cap in hours where it judges the cap more likely than not. At "
        f"the cap its mean miss was {_uah(misses['forecast'][capped].mean())} UAH/MWh "
        f"({_uah(misses['benchmark'][capped].mean())} for the benchmark); below the cap, "
        f"{_uah(misses['forecast'][~capped].mean())} "
        f"({_uah(misses['benchmark'][~capped].mean())})."
    )
    if not capped.any():
        text = "No hour of this period cleared at the maximum price."
    blocks: list[Block] = [Heading("Hours at the price cap"), Paragraph(text)]
    if facts.cap_chance is not None:
        top, bottom = facts.cap_chance
        blocks.append(
            Paragraph(
                f"Of the hours given a chance of the cap of 90% or more, {top:.0%} cleared at "
                f"it; of those given under 10%, {bottom:.0%}."
            )
        )
    return blocks


def _ranges(facts: Facts) -> list[Block]:
    held_90 = facts.held("low_90_uah", "high_90_uah")
    price, hours = facts.hours["price_uah"], facts.hours
    under, over = (price < hours["low_90_uah"]).mean(), (price > hours["high_90_uah"]).mean()
    width_50 = (hours["high_50_uah"] - hours["low_50_uah"]).mean()
    width_90 = (hours["high_90_uah"] - hours["low_90_uah"]).mean()
    text = [
        f"On average the 50% range was {_uah(width_50)} UAH/MWh wide and the 90% range "
        f"{_uah(width_90)}. The price fell under the 90% range in {under:.1%} of the hours and "
        f"over it in {over:.1%}."
    ]
    if under > 1.5 * over:
        text.append("The misses fall mostly under, since no price clears above the maximum cap.")
    capped = facts.at_cap
    if capped.any() and (~capped).any():
        at, below = held_90[capped].mean(), held_90[~capped].mean()
        text.append(
            f"The 90% range held {at:.1%} of the prices that cleared at the cap and {below:.1%} "
            "of the others"
            + (
                ", so how often it holds depends on the kind of hour."
                if abs(at - below) > 2 * KEPT_CLAIM
                else "."
            )
        )
    by_month = facts.months["held_90"]
    if len(by_month) > 1:
        text.append(
            f"Month by month it held between {by_month.min():.1%} "
            f"({_month(by_month.idxmin())}) and {by_month.max():.1%} "
            f"({_month(by_month.idxmax())})."
        )
    return [
        Heading("How far to trust the ranges"),
        Paragraph(" ".join(text)),
        Chart("held", "Share of hours inside the 90% and the 50% range, month by month"),
    ]


def _week(facts: Facts) -> list[Block]:
    if facts.week_start is None:
        return []
    end = facts.week_start + timedelta(days=6)
    return [
        Heading("One week, forecast against the price"),
        Chart("week", f"The forecast and its ranges against the price, {_week_name(facts)}"),
        Paragraph(
            f"From {facts.week_start:%A} {_day(facts.week_start)} to {end:%A} {_day(end)}, "
            "Kyiv time. The dashed line is the maximum price the regulator allowed."
        ),
    ]


def _week_name(facts: Facts) -> str:
    start = facts.week_start or facts.first_day
    end = start + timedelta(days=6)
    return (
        f"{start.day} to {end.day} {end:%B %Y}"
        if start.month == end.month
        else (f"{start.day} {start:%B} to {end.day} {end:%B %Y}")
    )


def _method(facts: Facts) -> list[Block]:
    calibration = (
        f"the {facts.calibration_days} days before"
        if facts.calibration_days
        else "the weeks before"
    )
    return [
        Heading("How it works"),
        Paragraph(
            "Prices come from the ENTSO-E Transparency Platform for Ukraine and its neighbours ("
            f"{', '.join(sorted(COUNTRIES[zone] for zone in NEIGHBOUR_ZONES))}), weather "
            f"forecasts from Open-Meteo for "
            f"{len(LOCATIONS)} places in Ukraine, the euro rate from the National Bank of "
            "Ukraine, and the price caps from the regulator's decisions. Each day the models "
            "learn again from the days before it, using only what was known when the auction "
            "closed, at 12:00 the day before delivery: the latest prices, weather forecasts made "
            "two days ahead, the calendar and the caps."
        ),
        Paragraph(
            "Two models forecast five points of each hour's price, gradient-boosted trees "
            "(LightGBM) and a small neural network (PyTorch), and their average is used: the "
            "middle point is the forecast and the others are the ends of the ranges. A separate "
            "model gives the chance of the cap. Each day the ranges are widened or narrowed by "
            f"how far they missed in {calibration}."
        ),
    ]


def _limits(facts: Facts) -> list[Block]:
    items = [
        "When the market rules change, such as a new price cap, the forecast is weaker until "
        "it has seen some weeks under the new rules.",
        "Outages, grid emergencies and imports can move prices in ways that none of the inputs "
        "show in advance.",
        "The ranges hold over a period, not in every hour: read them as a measure of how "
        "uncertain an hour is, not as a guarantee.",
    ]
    if facts.period in CAVEATS:
        items.insert(0, CAVEATS[facts.period])
    return [Heading("Limits"), Bullets(tuple(items))]


def report_blocks(facts: Facts, written: date) -> list[Block]:
    """The report, block by block."""
    period = PERIOD_NAMES.get(facts.period, "Period")
    days = facts.hours["local_date"].nunique()
    footer = (
        f"Made by `uapf report` from the backtest run {facts.run}, on data "
        f"{facts.data_sha[:8] if facts.data_sha else 'not recorded'} and code "
        f"{facts.commit[:7] if facts.commit else 'not recorded'}."
    )
    return [
        Heading("Day-ahead electricity prices in Ukraine: how close the forecast gets", 1),
        Paragraph(
            f"{period}, {_day(facts.first_day)} to {_day(facts.last_day)}: {days} days, "
            f"{len(facts.hours):,} hours. Written {_day(written)}."
        ),
        *_summary(facts),
        *_what_you_get(facts),
        *_closeness(facts),
        *_caps(facts),
        *_ranges(facts),
        *_week(facts),
        *_method(facts),
        *_limits(facts),
        Paragraph(footer),
    ]


def to_markdown(blocks: Sequence[Block]) -> str:
    """The blocks as GitHub Markdown, with the charts as images in charts/."""
    parts = []
    for block in blocks:
        match block:
            case Heading(text, level):
                parts.append(f"{'#' * level} {text}")
            case Paragraph(text):
                parts.append(text)
            case Bullets(items):
                parts.append("\n".join(f"- {item}" for item in items))
            case Table(header, rows, numeric):
                lines = [
                    "| " + " | ".join(header) + " |",
                    "|" + "|".join("---:" if right else "---" for right in numeric) + "|",
                    *("| " + " | ".join(row) + " |" for row in rows),
                ]
                parts.append("\n".join(lines))
            case Chart(file, caption):
                parts.append(f"![{caption}](charts/{CHART_FILES[file]})")
    return "\n\n".join(parts) + "\n"


STYLE = """
body { font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color: #191919;
       max-width: 46rem; margin: 2rem auto; padding: 0 1rem; line-height: 1.5; }
h1 { font-size: 1.6rem; line-height: 1.25; }
h2 { font-size: 1.2rem; margin-top: 2rem; }
table { border-collapse: collapse; margin: 1rem 0; }
th, td { padding: 0.3rem 0.7rem; border-bottom: 1px solid #e7e7e7; text-align: left; }
.number { text-align: right; font-variant-numeric: tabular-nums; }
figure { margin: 1.5rem 0; }
img { max-width: 100%; }
figcaption, .muted { color: #666666; font-size: 0.9rem; }
code { font-size: 0.9em; }
@media print { body { margin: 0; max-width: none; } }
"""


def _inline(text: str) -> str:
    """Escaped text, with `code` spans."""
    parts = html.escape(text).split("`")
    return "".join(f"<code>{part}</code>" if n % 2 else part for n, part in enumerate(parts))


def to_html(blocks: Sequence[Block], images: Mapping[str, bytes], title: str) -> str:
    """The blocks as one HTML page, with each chart's PNG inside it."""
    body = []
    for block in blocks:
        match block:
            case Heading(text, level):
                body.append(f"<h{level}>{_inline(text)}</h{level}>")
            case Paragraph(text):
                body.append(f"<p>{_inline(text)}</p>")
            case Bullets(items):
                body.append(
                    "<ul>" + "".join(f"<li>{_inline(item)}</li>" for item in items) + "</ul>"
                )
            case Table(header, rows, numeric):

                def cells(values: Sequence[str], tag: str) -> str:
                    return "".join(
                        f"<{tag}{' class="number"' if right else ''}>{_inline(value)}</{tag}>"
                        for value, right in zip(values, numeric, strict=True)
                    )

                head = f"<tr>{cells(header, 'th')}</tr>"
                body.append(
                    f"<table><thead>{head}</thead><tbody>"
                    + "".join(f"<tr>{cells(row, 'td')}</tr>" for row in rows)
                    + "</tbody></table>"
                )
            case Chart(file, caption):
                data = base64.b64encode(images[file]).decode("ascii")
                body.append(
                    f'<figure><img src="data:image/png;base64,{data}" alt="{html.escape(caption)}">'
                    f"<figcaption>{_inline(caption)}</figcaption></figure>"
                )
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{html.escape(title)}</title>\n<style>{STYLE}</style>\n</head>\n<body>\n"
        + "\n".join(body)
        + "\n</body>\n</html>\n"
    )


def _week_rows(facts: Facts, start: date) -> pd.DataFrame:
    days = facts.hours["local_date"]
    return facts.hours.loc[(days >= start) & (days <= start + timedelta(days=6))].reset_index()


def write_report(folder: Path, facts: Facts, written: date) -> Path:
    """Write report.md, report.html and the charts into `folder`, all of them or none."""
    blocks = report_blocks(facts, written)
    title = str(blocks[0].text) if isinstance(blocks[0], Heading) else "Report"

    def write(partial: Path) -> None:
        (partial / "charts").mkdir()
        paths = {name: partial / "charts" / file for name, file in CHART_FILES.items()}
        charts.monthly_misses(facts.months, paths["months"])
        charts.monthly_held(facts.months, paths["held"])
        if facts.week_start is not None:
            title_week = f"Forecast and price, {_week_name(facts)}, Kyiv time"
            charts.sample_week(_week_rows(facts, facts.week_start), title_week, paths["week"])
        images = {name: path.read_bytes() for name, path in paths.items() if path.exists()}
        (partial / "report.md").write_text(to_markdown(blocks), encoding="utf-8")
        (partial / "report.html").write_text(to_html(blocks, images, title), encoding="utf-8")

    return save_folder(folder, write)
