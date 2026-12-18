# Architecture

## Modules

| Module | Owns | May use |
|---|---|---|
| `contracts` | Time zones, zones, weather points, variables, column layouts, the auction close | nothing |
| `errors` | `UapfError` and its subclasses | nothing |
| `periods` | Month arithmetic and the `Period` being fetched | `errors` |
| `store` | The data folder: atomic writes, the manifest, integrity checks, packing | `errors` |
| `sources.http` | GET with timeout and bounded retry; `RetryPolicy`, `FetchOptions` | `errors` |
| `sources.entsoe` | ENTSO-E A44 documents to hourly prices | `contracts`, `periods`, `store`, `sources.http` |
| `sources.open_meteo` | Actual and archived forecast weather to long rows | same |
| `sources.nbu` | Official euro rate | same |
| `days` | Kyiv delivery days: weekends, holidays, martial law, 23- and 25-hour days | `contracts` |
| `caps` | The price cap table and its lookup | `errors` |
| `checks` | Findings about files and tables | `contracts`, `store` |
| `dataset` | The hourly table that notebooks and models start from | `caps`, `days`, `contracts` |
| `cutoff` | What a forecast for a delivery day may know when its auction closes | `contracts`, `dataset`, `errors` |
| `baselines` | Naive forecasts: an earlier day's prices, clock hour by clock hour | `cutoff` |
| `evaluation` | MAE, RMSE, sMAPE and rMAE on common hours; the Diebold-Mariano test | `errors` |
| `backtest` | The validation and test years, the day-by-day loop, saved runs, the test ledger | `cutoff`, `errors` |
| `cli` | The `uapf` command; wires sources, store, checks and backtests | everything |

The sources never import each other. Only `cli` creates network clients, so every module below
it runs on recorded data in the tests. Models see the hourly table only through `cutoff`.

## Data flow

```
ENTSO-E A44 XML ─┐
Open-Meteo JSON ─┼─ fetch ─▶ data/raw/… + manifest ─ build ─▶ processed/{prices,weather,weather_rejected,rates}
NBU JSON ────────┘                                              │
                                     days + caps ───────────────┴─▶ processed/hourly
```

## Decisions

- **UTC everywhere.** Timestamps are stored in UTC. Kyiv dates and hours are derived for the
  calendar and the caps; `hour_index` tells apart the two 03:00 hours of the autumn clock change.
- **Hours from finer products.** Since 1 October 2025 the EU day-ahead markets trade 15-minute
  products. A price hour is the mean of its points, the point count is kept, and where both an
  hourly and a 15-minute series exist for the same hour the finer one is used.
- **Raw files are the record.** Downloads are stored unparsed. A month is downloaded again until
  it has settled (two days after it ends for prices, ten for actual weather, whose reanalysis lags),
  then kept. Months without data are stored as a marker so they are not asked for again.
- **Fail loudly.** Two different prices for one point, two currencies in one hour, a neighbour price
  outside euros or an Open-Meteo answer not in GMT stop the build. Gaps and incomplete hours are
  reported by `uapf check` as warnings, since real data has them.
- **Impossible weather is emptied, not hidden.** A value outside the physical limits in
  `contracts.WEATHER_LIMITS` (an hourly radiation of 5,710 W/m2 has come from the forecast
  archive) becomes empty in the weather table, and the original goes to `weather_rejected`, which
  `uapf check` lists with its hour. Empty values are reported with the hours they cover; locations
  that miss exactly the same hours, as they do when the archive itself has a gap, share one line.
- **A series starts at its first value.** Open-Meteo's forecast archive begins on 19 January 2024
  at 12:00 UTC for forecasts made a day ahead (a day later for two days ahead), and on
  16 February 2024 for wind at 100 m. The hours before are not gaps, so the build leaves them out
  instead of keeping them as empty values; a series with no value at all is kept and reported.
- **Caps by delivery day.** NEURC's cap decisions take effect on an auction day and so apply from
  the next delivery day ("in force 30 November, for trading day 1 December"). `price_caps.csv`
  records delivery days from January 2023, each row citing its decision.
- **Unknown stays unknown.** Where no cited decision gives a cap, it is NaN: before 2023, the
  minimum in the first half of 2023, which no source confirms, and the minimum from November 2026,
  when NEURC set none. A Ukrainian price published in euros is converted with the NBU rate of its
  Kyiv date and the published currency is kept next to it.

## What a forecast may know

The day-ahead auction for delivery day D closes at 12:00 Kyiv time on D-1. `cutoff.information_at`
gives a model the hourly table as it could be seen at that moment:

| Columns | Known at the close |
|---|---|
| Ukrainian and neighbour prices, the NBU euro rate | for delivery days up to D-1 (D's rate is set in the afternoon of D-1) |
| Calendar and price caps | for D as well: they are known in advance |
| A weather forecast made N days ahead | if it started N x 24 hours before its hour and was out 6 hours later, by the close: two days ahead always, one day ahead for hours up to 06:00 of D |
| Actual weather | for hours at least a week before the close: the archive lags real time |
| Any other column | refused until a rule is added, so a new column cannot leak by default |

Open-Meteo defines `previous_day1` as the value predicted 24 hours before its hour; six hours is
a conservative bound on how long a model run takes to be published. What the day itself will bring
(its prices, its actual weather) stays in the hourly table for scoring and analysis, never as
input. A test replaces everything published after the close with nonsense and checks that what a
model sees does not change.

## Backtesting

`uapf backtest` forecasts every day of a period with every model, each day seeing only what
`information_at` allows, and scores the forecasts against the prices:

- **Two years, two jobs.** Models are compared and tuned on the validation year, December 2024
  to November 2025. The test year after it, December 2025 to November 2026, gives the final word.
  The forecast weather archive starts in February 2024, so models that use it have ten months of
  history before the validation year begins.
- **The test year is opened rarely, and on record.** Every run that touches it is appended to
  `data/backtests/test-ledger.jsonl`, and the command says how many runs used it before.
- **Scores.** MAE and RMSE in UAH/MWh, sMAPE, and rMAE, the MAE relative to `naive`, as defined by
  Lago et al. (2021). Every model is scored on the hours all of them cover.
- **Significance.** The one-sided multivariate Diebold-Mariano test of Lago et al.: a p-value
  below 0.05 says a model beats `naive` by more than chance.
- **Baselines.** `naive` repeats a week earlier for Mondays and weekends and the day before
  otherwise; `naive_d1` and `naive_d7` always repeat one day or one week earlier. Prices are
  matched by clock hour: a repeated autumn 03:00 is averaged, a skipped spring 03:00 takes the mean
  of its neighbours.
- **Every run is kept.** `data/backtests/<time>-<period>/` holds the forecasts and `run.json`
  with the version, the SHA-256 of the data manifest, the scores and the p-values.

## Open questions

- Whether ENTSO-E's Ukrainian prices are complete. Its website shows UA_IPS prices hourly in
  UAH/MWh from 1 January 2023; the first full download checks every hour.
- Whether the cap table matches the prices. A price above its cap is an error in `uapf check`,
  so the first full price download tests the table hour by hour.
- In October 2026 NEURC announced a draft change to the caps. A new decision means a new row.
