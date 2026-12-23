# ua-power-forecast

Forecasting tomorrow's 24 hourly prices on Ukraine's day-ahead electricity market (РДН), using
only what is known when the auction closes at 12:00 Kyiv time the day before.

On a full year it had never been scored on, December 2025 to November 2026, the forecast missed the
price by 1,443 UAH/MWh on average: 22% less than the naive benchmark of the field and 10% less
than repeating yesterday's price. Its 90% price ranges held 89.7% of the prices. The rules for that
test were [written down before it](ARCHITECTURE.md#the-rules-for-the-test-year), and it was scored
once. [The client report](docs/client-report/report.md) says it in plain English,
[the test-year notebook](notebooks/02-test-year.ipynb) has the analysis, and
[the validation-year notebook](notebooks/01-validation-year.ipynb) shows how the models were chosen.

What is inside:

| Part | Where |
|---|---|
| Data: prices, weather, the euro rate, holidays, price caps; checks; packing | `sources/`, `caps`, `dataset`, `checks` |
| Backtesting with a noon cutoff, naive baselines, significance tests | `cutoff`, `backtest`, `baselines`, `evaluation` |
| LEAR, gradient boosting with SHAP, a classifier for hours at the price cap | `lear`, `gbm`, `cap_hits` |
| Three neural networks in PyTorch | `networks`, `training` |
| Price ranges with measured coverage, and averaging | `ranges` |
| The daily forecast, its live record and the client report | `forecast`, `track`, `report` |
| The timer that makes the forecast every morning | [`ops/`](ops) |
| The analysis of both years | [`notebooks/`](notebooks) |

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
uv sync --locked --extra neural   # with PyTorch for the neural networks, about 3 GB
uv run uapf fetch prices      # asks for the ENTSO-E token without showing it
uv run uapf fetch weather
uv run uapf fetch rates
uv run uapf build
uv run uapf check
uv run uapf pack              # data/packs/uapf-data-<time>.tar.gz to share the processed tables
uv run uapf backtest --models all   # every model over the validation year, scored and saved
uv run uapf runs              # the saved runs, newest first
uv run uapf forecast          # the next delivery day: forecast, ranges and chance of the cap
uv run uapf forecasts         # the forecasts made before their auctions, and how they did
uv run uapf report            # the client report from the newest validation run
```

`make data` runs the fetches, the build and the check. To have the forecast made every morning
without you, see [below](#every-morning-by-itself).

PyTorch is optional. Without `--extra neural`, run `uapf backtest` without `--models all`, which
leaves the networks out, and `uapf forecast --trees-only`; only the client report needs a run with
the networks.

To get an ENTSO-E token: register on the Transparency Platform, email transparency@entsoe.eu with
"RESTful API access" in the subject and your registered address in the body, then generate the
token under My Account once access is granted. `uv run uapf token` asks for it once, tries it and
saves it in `~/.config/uapf`, readable only by you, so that no command asks again;
`uv run uapf token --forget` deletes it. `ENTSOE_API_TOKEN` in the environment goes before both.

Fetching is incremental: a month (a year for rates) is downloaded once it has settled and kept
afterwards; the current month is downloaded again on every run. `--refresh` downloads everything
again, `--since`/`--until` narrow the period.

## Backtesting

Each day of a period is forecast with only what was known when its auction closed, at 12:00 Kyiv
time the day before. Models are compared on the validation year; the test year after it is for
the final word, and every run that touches it is recorded:

```bash
uv run uapf backtest                                  # validation year, all but the networks
uv run uapf backtest --models all                     # with the networks: over 4 core-hours
uv run uapf backtest --since 2025-03-01 --until 2025-03-31 --models naive,naive_d7
uv run uapf backtest --period test --models all       # the test year; recorded in a ledger
```

The models are the naive forecasts; LEAR, the LASSO benchmark of the field; and gradient-boosted
trees (LightGBM), which forecast the change from the price the day before (`gbm`) or the price
itself (`gbm_level`). LEAR and the trees are fitted again every day, and `Gbm.explain` splits a
forecast into the contribution of each input (SHAP). The days are split across processes, one
per CPU core unless `--jobs` says otherwise.

Three neural networks, trained again every day with PyTorch, join them on request. `dnn` has the
shape of the field's benchmark network, the whole day in and its 24 prices out; `mlp` forecasts
one hour at a time, one network for all the hours; and `gru` adds a recurrent layer that reads
the hours of the day in order. They need `uv sync --extra neural` and no GPU, and each process
takes about 0.6 GB of memory. When `gbm` and `mlp` both run, the mean of their forecasts is scored
as well, as `gbm+mlp`.

Hours that clear at the maximum price cap are forecast apart, as probabilities: `cap_base_rate`
is the share of the last 28 days on which the hour did, and `cap_gbm` a LightGBM classifier. They
get their own table, with the Brier score, log loss, the Brier skill score against the base rate
and a Diebold-Mariano test on the Brier score; the run record also keeps a reliability table.
When `cap_gbm` runs, LEAR, the trees, the networks and their average are also scored cap-aware
(`lear+cap` and so on): kept within the hour's caps, and set to the maximum cap where the
classifier gives it at least even odds, since the cap is then the median of what can happen.

Price ranges come from five quantiles of each hour's price, 5%, 25%, 50%, 75% and 95%, which
make a 50% and a 90% range. `naive_range` adds to the naive forecast the quantiles of its own
errors in the same clock hour over the last 56 days; `gbm_range` fits the trees once per
quantile, with the pinball loss; `mlp_range` trains the network on all five at once; and when
both run, the mean of the two is a family as well, `gbm+mlp`. With `cap_gbm` the fitted quantiles
are also made cap-aware (`gbm+cap`), and every fitted family is also calibrated (`+cqr`): each
day, each range is widened or narrowed by how far the same ranges missed the price on the 28
days before (conformalized quantile regression; `--calibration-days` changes the 28). The fitted families also forecast the
28 days before the run's first day, so that day is calibrated too. The ranges get a table of their
own: how often each range held the price, its width, the Winkler score, and the pinball loss
over the five quantiles with a Diebold-Mariano test on it against the naive range.

The command prints MAE, RMSE, sMAPE, rMAE and a Diebold-Mariano p-value against `naive` for each
price model. See [ARCHITECTURE.md](ARCHITECTURE.md) for what a forecast may know and why.

Each run is saved in `data/backtests/` with its forecasts and a record of what made them: the
days, the models and their settings, the SHA-256 of the data manifest, the git commit (marked
when tracked files had changed since), the Python, libraries, processor and core count, the time
it took, and every score. `uv run uapf runs` lists the saved runs, newest first, with the best
point model and range family of each.

## Forecasting the next day

`uapf forecast` forecasts one delivery day with the chosen models. Before the auction closes, at
12:00 Kyiv time the day before, bring the data up to date and run it:

```bash
make data
uv run uapf forecast                     # the day after the last Ukrainian price
uv run uapf forecast --day 2025-11-20    # a past day again, as it was known at its close
uv run uapf forecast --trees-only        # without the network, which needs PyTorch
```

For each hour it gives the forecast, a 50% and a 90% range and the chance that the hour clears
at the maximum cap. The ranges are the mean of the trees' and the network's, cap-aware and
calibrated, and the forecast is their median, which scored as well as `gbm+mlp+cap` on the
validation year (an MAE of 791.5 against 791.1) and always lies inside its own ranges. Part of the
replay of 20 November 2025:

```
forecast for Thursday 20 November 2025; its auction closed on 19 November at 12:00, Kyiv time
that is past, so this replays the forecast from what was known then
from the trees and the network, with ranges calibrated on the misses of 28 earlier days; prices in UAH/MWh

time       forecast           50% range           90% range  at the cap  max cap
03:00         1,072        652 to 2,037         10 to 5,038         <1%    5,600
08:00         6,900      6,796 to 6,900      6,602 to 6,900         95%    6,900
17:00        15,000    14,896 to 15,000    12,621 to 15,000         89%   15,000
21:00        14,482    14,112 to 15,000     9,501 to 15,000         27%   15,000
```

The command saves the hours as CSV, with a record of the data, code and models that made them,
in `data/forecasts/`. When the prices of the day before, the weather forecasts for the day or
its maximum cap are missing, it names them and the command that fetches them; when only some
hours lack a weather forecast, it says which and forecasts them all the same. On the same machine,
a replayed day gives exactly the numbers the backtest scored for it.

`uapf forecasts` keeps the live record. It lists the forecasts that were made before their
auctions closed and, once the prices are fetched and built, how far each one missed, how far the
naive forecast did, and how many prices its ranges held. Replays of past days are left out.

### Every morning, by itself

`make daily` does a morning's work: it brings the data up to date and forecasts tomorrow, or does
nothing when that forecast is there already. On Linux, systemd can do the same every morning:

```bash
uv run uapf token      # save the ENTSO-E token, once
make schedule          # install the timer and run it once, to show that it works
make unschedule        # take it away again
```

Run `make schedule` again when the checkout has moved or an update has changed `ops/`.

- It tries every half hour from 06:10 to 11:40, Kyiv time, until the forecast is there. A computer
  that was off or asleep tries as soon as it is back.
- It runs while you are logged in. `loginctl enable-linger` lets it run without that.
- When there is still no forecast after 11:00, the desktop says so. `journalctl --user -u
  uapf-daily` has what every run printed.
- A run takes a few minutes at low priority and about 2 GB of memory, and is stopped at 4 GB.

## The client report

`uapf report` writes a report for a client from the newest saved run of the chosen models: how
close the forecast gets against a simple benchmark, how often the ranges hold, how it does in
hours at the price cap, a sample week and the method's limits, in plain English. It comes as
Markdown with PNG charts and as one HTML file with the charts inside, to send or print. Every
number is computed from the run, and every sentence that reads something into a number is
written only when the run bears it out. [The report on the test year](docs/client-report/report.md),
made with `--period test`, is the example.

## Results

The test year, 1 December 2025 to 30 November 2026, 8,760 hours, was kept closed until the models
were final. MAE and RMSE are in UAH/MWh, rMAE is MAE relative to `naive`, and p is the
Diebold-Mariano p-value for beating it. The last column is from the year before, which the models
were chosen on.

| model | MAE | RMSE | sMAPE | rMAE | p | rMAE, validation year |
|---|---|---|---|---|---|---|
| naive | 1,849.6 | 2,862.6 | 40.6% | 1.000 | | 1.000 |
| naive_d1 | 1,596.7 | 2,522.7 | 37.6% | 0.863 | < 0.001 | 0.983 |
| naive_d7 | 2,362.8 | 3,385.6 | 50.6% | 1.277 | 1.000 | 1.237 |
| lear | 1,644.6 | 2,279.9 | 40.8% | 0.889 | < 0.001 | 1.013 |
| lear+cap | 1,597.0 | 2,279.6 | 39.9% | 0.863 | < 0.001 | 0.968 |
| gbm | 1,477.0 | 2,221.5 | 39.3% | 0.799 | < 0.001 | 0.874 |
| gbm+cap | 1,466.8 | 2,232.2 | 37.3% | 0.793 | < 0.001 | 0.862 |
| gbm_level | 1,491.9 | 2,208.9 | 39.2% | 0.807 | < 0.001 | 0.888 |
| gbm_level+cap | 1,478.8 | 2,223.2 | 37.4% | 0.800 | < 0.001 | 0.873 |
| dnn | 1,524.7 | 2,340.7 | 40.5% | 0.824 | < 0.001 | 0.923 |
| dnn+cap | 1,500.9 | 2,336.9 | 36.6% | 0.811 | < 0.001 | 0.887 |
| mlp | 1,454.4 | 2,239.2 | 38.6% | 0.786 | < 0.001 | 0.864 |
| mlp+cap | 1,453.8 | 2,247.8 | 35.8% | 0.786 | < 0.001 | 0.855 |
| gru | 1,456.5 | 2,230.2 | 39.0% | 0.787 | < 0.001 | 0.868 |
| gru+cap | 1,453.5 | 2,239.8 | **35.6%** | 0.786 | < 0.001 | 0.855 |
| gbm+mlp | 1,443.0 | **2,198.0** | 38.3% | 0.780 | < 0.001 | 0.850 |
| **gbm+mlp+cap** | **1,439.2** | 2,209.4 | 36.2% | **0.778** | < 0.001 | 0.842 |

The daily forecast is the median of the calibrated ranges, `gbm+mlp+cap+cqr`, with an MAE of
1,443.2: 22% less than `naive`, where the validation year had 16%. Prices were 24% higher than the
year before and moved far more from day to day, so everything missed by more, the week-old prices
in `naive` most of all. Yesterday's price, `naive_d1`, was the stronger simple rule; the forecast
beat it by 10% (p < 0.001).

What the validation year had claimed, and what the test year says to it:

| claim | holds | on the test year |
|---|---|---|
| Averaging the trees with the network beats either alone | yes | 1.9% below the trees (p = 0.001), 1.0% below the network (p = 0.042) |
| Knowing the price caps improves every fitted model | in part | LEAR, both tree models and `dnn` (p < 0.01); for `mlp`, `gru` and the average the gain is within chance |
| LEAR, the linear benchmark of the field, does not beat `naive` | no | it did, by 11%, though not yesterday's price |
| `cap_gbm` can tell which hours clear at the cap | yes | a Brier skill score of 0.254 over the base rate (p < 0.001) |
| The ranges hold what they claim | yes | 51.9% of the prices for 50%, 89.7% for 90% |
| Averaging the ranges beats the trees' ranges | yes | a pinball loss of 460.5 against 468.7 (p < 0.001) |

- The caps mattered less because they changed. On the 78 days of the year when each hour of the
  day had its own cap, a third of the hours cleared at it, and knowing it took 3.3% off the
  average's error. On the other 287 one cap of 15,000 covered every hour, and prices rarely
  reached it.
- The hardest hour is the first of the day: a miss of 2,451 on average at 00:00, 1,399 in the
  others. It began to jump when the night cap went from 5,600 to 15,000.
- The order of the models held from one year to the next (rank correlation 0.98), so the validation
  year had picked the right one.
- No model was changed after the year was scored. A first attempt had crashed on its ninth day,
  before any score, on [a bug in how LEAR was fitted](ARCHITECTURE.md#lear); the fix changed no
  other model.

The price ranges on the same year. "Held" is the share of prices inside the range; the Winkler
score charges a 90% range its width plus 20 times any miss; widths, Winkler scores and pinball
losses are in UAH/MWh; and p is the Diebold-Mariano p-value for beating the naive range on the
pinball loss.

| family | 50% held | 50% width | 90% held | 90% width | Winkler 90% | pinball | p | 90% held, validation year |
|---|---|---|---|---|---|---|---|---|
| naive | 47.8% | 2,144 | 85.3% | 8,466 | 14,010 | 663.4 | | 85.1% |
| gbm | 35.1% | 1,719 | 73.2% | 4,392 | 9,598 | 487.6 | < 0.001 | 77.9% |
| gbm+cap | 41.3% | 1,715 | 76.6% | 4,395 | 9,439 | 483.2 | < 0.001 | 81.6% |
| gbm+cap+cqr | 50.9% | 2,052 | 89.1% | 5,700 | 8,288 | 468.7 | < 0.001 | 89.9% |
| mlp | 50.6% | 2,249 | 90.3% | 7,121 | 8,974 | 479.6 | < 0.001 | 92.4% |
| mlp+cap | 53.1% | 2,216 | 90.7% | 6,740 | 8,634 | 474.3 | < 0.001 | 92.8% |
| mlp+cap+cqr | 53.0% | 2,227 | 91.3% | 6,829 | 8,633 | 474.4 | < 0.001 | 92.2% |
| gbm+mlp | 43.6% | 1,984 | 86.7% | 5,756 | 8,294 | 464.6 | < 0.001 | 90.4% |
| gbm+mlp+cap | 48.2% | 1,970 | 87.2% | 5,631 | 8,191 | 462.4 | < 0.001 | 90.9% |
| gbm+mlp+cqr | 50.4% | 2,109 | 89.3% | 5,941 | **8,014** | **459.3** | < 0.001 | 90.1% |
| **gbm+mlp+cap+cqr** | 51.9% | 2,093 | 89.7% | 5,959 | 8,053 | 460.5 | < 0.001 | 91.9% |

- The trees' ranges alone are too narrow, holding 73% of the prices where 90% was meant. The
  network's hold what they claim but are wide. The mean of the two, calibrated, holds what it claims
  with a 90% range 16% narrower than the network's and 30% narrower than the naive one.
- Nothing beats it beyond chance. Without the cap rule the same ranges did a little better this year
  (459.3 against 460.5, p = 0.13).

How the models were chosen, on the validation year:

- LEAR stumbles over hours that clear at the cap, where its least-squares fit aims between "at the
  cap" and "well below" and misses both. The trees and the networks aim at the median instead.
- Forecasting the change from the day before, not the price, lets `gbm` follow a raised cap: in
  August 2025, when the evening cap went from 9,000 to 15,000, it scored an rMAE of 0.788 and
  `gbm_level` 0.880.
- A small network that forecasts one hour at a time does as well as the trees. Reading the day in
  order adds nothing, and the benchmark's shape, the whole day at once, does worse.
- The mean of two forecasts gains only in hours where one misses above the price and the other
  below. The trees and the network do so in 12% of the hours, the two tree models in 8%, and
  averaging those two did not pay.

[ARCHITECTURE.md](ARCHITECTURE.md#what-the-validation-year-showed) has the details of both years.
The same data pack gives the same numbers on another machine, except for the networks, which
another kind of processor trains slightly differently.

## Notebooks

`notebooks/` holds the analysis of both years, saved with its outputs so it reads on GitHub. To run
it on your own data, after `uv run uapf backtest --models all`, and the same with `--period test` for
the second notebook:

```bash
uv run --group notebooks jupyter lab notebooks/   # open and explore
make notebooks                                    # or run every notebook again in place
```

The `notebooks` dependency group (JupyterLab) is only installed by those commands.
The charts and tables are figures computed from the data, not the data itself.

## The data folder

```
data/
  raw/          downloads exactly as the sources sent them
  processed/    prices, weather, rates and hourly tables (Parquet), and weather_rejected:
                values no weather can have, emptied at build and listed by `uapf check`
  manifest.json SHA-256, size, time and request of every file
  packs/        archives made by `uapf pack`
  backtests/    one folder per `uapf backtest` run, and the ledger of runs on the test year
  forecasts/    one folder per `uapf forecast`: the hours as CSV and the forecast's record
  reports/      one folder per `uapf report`: report.md, report.html and the charts
  .lock         held by the command that is changing the data; another one waits for it
```

Every file is written to a temporary name and renamed into place, and `uapf check` compares each
file with its manifest entry, so a file cut short by a power failure is reported rather than read.

## Development

```bash
make check    # ruff format and lint, mypy --strict, pytest with branch coverage
```

It passes with PyTorch and without: without it, the tests that train a network are skipped. The
pipeline runs both, and there a missing PyTorch fails the job that should have it.

pytest loads only the plugins named in `pyproject.toml`, so a ROS 2 workspace sourced in the same
shell, which puts its own pytest plugins on `PYTHONPATH`, does not change the run.

The tests run against recorded answers in the sources' own formats (ENTSO-E XML, Open-Meteo and
NBU JSON); nothing in the test suite touches the network. See [ARCHITECTURE.md](ARCHITECTURE.md)
for the modules, the data flow and the timing rules.

## Licence

MIT for the code. The data belongs to its sources and is not redistributed here.
