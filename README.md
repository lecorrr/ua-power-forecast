# ua-power-forecast

Forecasting tomorrow's 24 hourly prices on Ukraine's day-ahead electricity market (РДН), using
only what is known when the auction closes at 12:00 Kyiv time the day before.

The project is built in seven parts:

| Part | What | Status |
|---|---|---|
| 1 | Data: prices, weather, euro rate, calendar, price caps; checks; packing | done in 0.1.0 |
| 2 | Exploration notebooks | next |
| 3 | Backtesting with a noon cutoff, naive baselines, significance tests | built, waiting for real prices |
| 4 | LEAR and gradient boosting, SHAP, a classifier for hours at the cap | built, waiting for real prices |
| 5 | PyTorch: a benchmark-style network and a sequence model | planned |
| 6 | Price ranges with measured coverage, an ensemble | planned |
| 7 | Forecast command, experiment records, client report | planned |

## Data

| Source | What | From | Access |
|---|---|---|---|
| [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) | Day-ahead prices for Ukraine (UA_IPS) and its neighbours HU, PL, SK, RO | 2023 | Free security token |
| [Open-Meteo](https://open-meteo.com/) | Actual weather (reanalysis) and archived forecasts made one and two days ahead, at six points | 2023; forecasts 19 Jan 2024 (wind at 100 m 16 Feb 2024) | Free for non-commercial use |
| [National Bank of Ukraine](https://bank.gov.ua/en/open-data/api-dev) | Official euro rate | 2023 | Open |
| [`holidays`](https://github.com/vacanza/holidays) | Public holidays, including those that are working days under martial law | | Package |
| NEURC decisions | Price caps on the day-ahead market by hour of the day, one cited source per row | 2023 | `src/ua_power_forecast/data/price_caps.csv` |

Raw data is downloaded to your own `data/` folder and never committed: ENTSO-E's re-use terms
apply to it, and Open-Meteo's data is licensed under CC BY 4.0 (weather data by Open-Meteo.com).

## Quick start

Python 3.13 and [uv](https://docs.astral.sh/uv/). LightGBM needs the system's OpenMP library:
libgomp on Linux, which comes with GCC, or `brew install libomp` on macOS.

```bash
uv sync --locked
uv run uapf fetch weather
uv run uapf fetch rates
uv run uapf fetch prices      # asks for the ENTSO-E token without showing it
uv run uapf build
uv run uapf check
uv run uapf pack              # data/packs/uapf-data-<time>.tar.gz to share the processed tables
uv run uapf backtest          # every model over the validation year, scored and saved
```

To get an ENTSO-E token: register on the Transparency Platform, email transparency@entsoe.eu with
"RESTful API access" in the subject and your registered address in the body, then generate the
token under My Account once access is granted. `ENTSOE_API_TOKEN` in the environment is used
instead of the prompt when set.

Fetching is incremental: a month (a year for rates) is downloaded once it has settled and kept
afterwards; the current month is downloaded again on every run. `--refresh` downloads everything
again, `--since`/`--until` narrow the period.

## Backtesting

Each day of a period is forecast with only what was known when its auction closed, at 12:00 Kyiv
time the day before. Models are compared on the validation year; the test year after it is for
the final word, and every run that touches it is recorded:

```bash
uv run uapf backtest                                  # validation year, every model
uv run uapf backtest --since 2025-03-01 --until 2025-03-31 --models naive,naive_d7
uv run uapf backtest --period test                    # recorded in the test ledger
```

The models are the naive forecasts; LEAR, the LASSO benchmark of the field; and gradient-boosted
trees (LightGBM), which forecast the change from the price the day before (`gbm`) or the price
itself (`gbm_level`). LEAR and the trees are fitted again every day, and `Gbm.explain` splits a
forecast into the contribution of each input (SHAP). The days are split across processes, one
per CPU core unless `--jobs` says otherwise.

Hours that clear at the maximum price cap are forecast apart, as probabilities: `cap_base_rate`
is the share of the last 28 days on which the hour did, and `cap_gbm` a LightGBM classifier. They
get their own table, with the Brier score, log loss, the Brier skill score against the base rate
and a Diebold-Mariano test on the Brier score; the run record also keeps a reliability table.

The command prints MAE, RMSE, sMAPE, rMAE and a Diebold-Mariano p-value against `naive` for each
price model. See [ARCHITECTURE.md](ARCHITECTURE.md) for what a forecast may know and why.

## The data folder

```
data/
  raw/          downloads exactly as the sources sent them
  processed/    prices, weather, rates and hourly tables (Parquet), and weather_rejected:
                values no weather can have, emptied at build and listed by `uapf check`
  manifest.json SHA-256, size, time and request of every file
  packs/        archives made by `uapf pack`
  backtests/    one folder per `uapf backtest` run, and the ledger of runs on the test year
```

Every file is written to a temporary name and renamed into place, and `uapf check` compares each
file with its manifest entry, so a file cut short by a power failure is reported rather than read.

## Development

```bash
make check    # ruff format and lint, mypy --strict, pytest with branch coverage
```

pytest loads only the plugins named in `pyproject.toml`, so a ROS 2 workspace sourced in the same
shell, which puts its own pytest plugins on `PYTHONPATH`, does not change the run.

The tests run against recorded answers in the sources' own formats (ENTSO-E XML, Open-Meteo and
NBU JSON); nothing in the test suite touches the network. See [ARCHITECTURE.md](ARCHITECTURE.md)
for the modules, the data flow and the timing rules.

## Licence

MIT for the code. The data belongs to its sources and is not redistributed here.
