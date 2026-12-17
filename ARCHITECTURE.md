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
| `cli` | The `uapf` command; wires sources, store and checks | everything |

The sources never import each other. Only `cli` creates network clients, so every module below
it runs on recorded data in the tests.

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

## Timing rules for features (used from part 3)

The day-ahead auction for delivery day D closes at 12:00 Kyiv time on D-1. A forecast for D may use:

- Ukrainian and neighbour prices up to and including day D-1, which were published on D-2.
- The NBU rate in force on D-1.
- The calendar and the caps for D, which are known in advance.
- Weather forecasts that existed before the close. Open-Meteo's `previous_day1` value for an hour
  is the forecast made 24 hours before that hour, which for the later hours of D is after the
  close; `previous_day2`, made 48 hours before, always predates it. The feature code picks, hour
  by hour, the newest lead that was surely published before the close.

Actual weather and same-day neighbour prices stay in the hourly table for analysis (what a perfect
weather forecast would be worth) and are never features.

## Open questions

- In which currency ENTSO-E publishes the Ukrainian prices, and from which date; `uapf check`
  reports it once the first download is in.
- Whether the cap table matches the prices. A price above its cap is an error in `uapf check`,
  so the first full price download tests the table hour by hour.
- In October 2026 NEURC announced a draft change to the caps. A new decision means a new row.
