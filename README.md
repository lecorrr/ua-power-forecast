# ua-power-forecast

Forecasting tomorrow's 24 hourly prices on Ukraine's day-ahead electricity market (РДН), using
only what is known when the auction closes at 12:00 Kyiv time the day before.

Over the validation year, December 2024 to November 2025, the best forecast misses the price by
791 UAH/MWh on average, 16% less than the naive benchmark of the field, and its 90% price ranges
held 92% of the prices. [The client report](docs/client-report/report.md) says it in plain
English and [the notebook](notebooks/01-validation-year.ipynb) has the analysis. The test year that
follows is still closed.

The project is built in seven parts:

| Part | What | Status |
|---|---|---|
| 1 | Data: prices, weather, euro rate, calendar, price caps; checks; packing | done in 0.1.0 |
| 2 | Exploration notebooks | the validation year, `notebooks/01-validation-year.ipynb` |
| 3 | Backtesting with a noon cutoff, naive baselines, significance tests | done, run on the validation year |
| 4 | LEAR and gradient boosting, SHAP, a classifier for hours at the cap | done, run on the validation year |
| 5 | PyTorch: a benchmark-style network and a sequence model | done, run on the validation year |
| 6 | Price ranges with measured coverage, an ensemble | done: the mean of the trees and a network, calibrated |
| 7 | Forecast command, experiment records, client report | done |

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
uv run uapf fetch weather
uv run uapf fetch rates
uv run uapf fetch prices      # asks for the ENTSO-E token without showing it
uv run uapf build
uv run uapf check
uv run uapf pack              # data/packs/uapf-data-<time>.tar.gz to share the processed tables
uv run uapf backtest --models all   # every model over the validation year, scored and saved
uv run uapf runs              # the saved runs, newest first
uv run uapf forecast          # the next delivery day: forecast, ranges and chance of the cap
uv run uapf forecasts         # the forecasts made before their auctions, and how they did
uv run uapf report            # the client report from the newest validation run
```

PyTorch is optional. Without `--extra neural`, run `uapf backtest` without `--models all`, which
leaves the networks out, and `uapf forecast --trees-only`; only the client report needs a run with
the networks.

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
uv run uapf backtest                                  # validation year, all but the networks
uv run uapf backtest --models all                     # with the networks: over 4 core-hours
uv run uapf backtest --since 2025-03-01 --until 2025-03-31 --models naive,naive_d7
uv run uapf backtest --period test                    # recorded in the test ledger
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
takes about half a gigabyte of memory. When `gbm` and `mlp` both run, the mean of their forecasts
is scored as well, as `gbm+mlp`.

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
uv run uapf fetch prices && uv run uapf fetch weather && uv run uapf fetch rates
uv run uapf build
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

## The client report

`uapf report` writes a report for a client from the newest saved run of the chosen models: how
close the forecast gets against a simple benchmark, how often the ranges hold, how it does in
hours at the price cap, a sample week and the method's limits, in plain English. It comes as
Markdown with PNG charts and as one HTML file with the charts inside, to send or print. Every
number is computed from the run, and every sentence that reads something into a number is
written only when the run bears it out, so the same command reports on the test year once it is
opened. [The report on the validation year](docs/client-report/report.md) is the example.

## Results so far

The validation year, 1 December 2024 to 30 November 2025, 8,760 hours; the test year has not been
opened. MAE and RMSE are in UAH/MWh, rMAE is MAE relative to `naive`, and p is the
Diebold-Mariano p-value for beating it. The same data pack gives the same numbers on another
machine, except for the networks, which another kind of processor trains slightly differently.

| model | MAE | RMSE | sMAPE | rMAE | p |
|---|---|---|---|---|---|
| naive | 939.1 | 1,516.7 | 30.8% | 1.000 | |
| naive_d1 | 922.8 | 1,503.0 | 28.9% | 0.983 | 0.248 |
| naive_d7 | 1,161.3 | 1,804.6 | 36.2% | 1.237 | 1.000 |
| lear | 951.9 | 1,370.6 | 29.5% | 1.014 | 0.701 |
| lear+cap | 909.8 | 1,341.5 | 28.9% | 0.969 | 0.091 |
| gbm | 820.8 | 1,281.7 | 27.6% | 0.874 | < 0.001 |
| gbm+cap | 809.9 | 1,282.0 | 27.1% | 0.862 | < 0.001 |
| gbm_level | 834.2 | 1,276.6 | 27.5% | 0.888 | < 0.001 |
| gbm_level+cap | 819.7 | 1,274.9 | 27.1% | 0.873 | < 0.001 |
| dnn | 866.4 | 1,382.9 | 29.0% | 0.923 | < 0.001 |
| dnn+cap | 832.6 | 1,347.5 | 27.8% | 0.887 | < 0.001 |
| mlp | 811.3 | 1,282.8 | 27.0% | 0.864 | < 0.001 |
| mlp+cap | 802.6 | 1,276.9 | 26.6% | 0.855 | < 0.001 |
| gru | 815.0 | 1,290.2 | 27.3% | 0.868 | < 0.001 |
| gru+cap | 803.2 | 1,281.1 | 26.6% | 0.855 | < 0.001 |
| gbm+mlp | 797.8 | **1,255.7** | 26.7% | 0.850 | < 0.001 |
| **gbm+mlp+cap** | **791.1** | 1,256.4 | **26.4%** | **0.842** | < 0.001 |

13.1% of the hours cleared at the maximum cap; `cap_gbm` forecast them with a Brier skill score
of 0.209 over the base rate (p < 0.001).

- The trees beat the naive forecast by 11 to 14%; LEAR does not. It loses only in the hours that
  clear at the cap, where its least-squares fit aims between "at the cap" and "well below" and
  misses both; below the cap it beats naive.
- Cap-aware forecasts improve every model, each with p < 0.001 against its own raw version. The
  idea came from studying this year's errors, so the gain here is optimistic: the test year will
  say how much of it holds.
- Forecasting the change from the day before, not the price, paid off where it was meant to: in
  August 2025, when the evening cap went from 9,000 to 15,000, `gbm` scored 0.788 and `gbm_level`
  0.880.
- A small network that forecasts one hour at a time does as well as the trees: `mlp+cap` scored
  802.6 against 809.9 (p = 0.20). Reading the day in order adds nothing (`gru+cap` 803.2), and
  the benchmark's shape, the whole day at once, does worse (`dnn+cap` 832.6).
- Averaging the trees with the network beats both: `gbm+mlp+cap` scored 791.1, 2.3% below the trees
  (p < 0.001). The mean of two forecasts gains only in hours where one misses above the price and
  the other below. The trees and the network do so in 12% of the hours, the two tree models in
  8%, and averaging those two did not pay (808.1, p = 0.30).

The price ranges on the same year. "Held" is the share of prices inside the range; the Winkler
score charges a 90% range its width plus 20 times any miss; widths, Winkler scores and pinball
losses are in UAH/MWh; and p is the Diebold-Mariano p-value for beating the naive range on the
pinball loss. The notebook has the families calibrated without the caps as well.

| family | 50% held | 50% width | 90% held | 90% width | Winkler 90% | pinball | p |
|---|---|---|---|---|---|---|---|
| naive | 48.2% | 1,123 | 85.1% | 4,337 | 7,197 | 338.7 | |
| gbm | 37.7% | 998 | 77.9% | 2,584 | 5,181 | 269.5 | < 0.001 |
| gbm+cap | 44.1% | 989 | 81.6% | 2,542 | 4,961 | 263.9 | < 0.001 |
| gbm+cap+cqr | 51.5% | 1,134 | 89.9% | 3,030 | 4,521 | 258.1 | < 0.001 |
| mlp | 51.3% | 1,387 | 92.4% | 4,254 | 5,204 | 270.2 | < 0.001 |
| mlp+cap | 54.4% | 1,329 | 92.8% | 3,670 | 4,612 | 260.0 | < 0.001 |
| mlp+cap+cqr | 53.1% | 1,329 | 92.2% | 3,693 | 4,605 | 259.9 | < 0.001 |
| gbm+mlp | 46.4% | 1,192 | 90.4% | 3,419 | 4,609 | 257.0 | < 0.001 |
| gbm+mlp+cap | 50.9% | 1,171 | 90.9% | 3,226 | 4,395 | 252.5 | < 0.001 |
| **gbm+mlp+cap+cqr** | 52.5% | 1,207 | 91.9% | 3,299 | **4,371** | **252.0** | < 0.001 |

- The trees' ranges are too narrow, holding 78% of the prices where 90% was meant, and need
  calibrating. The network's come out close to what they claim (92%) but wider.
- The mean of the two beats both (p < 0.001 against each), before calibration and after it.
  `gbm+mlp+cap+cqr`'s 90% range is 24% narrower than the naive one, with a Winkler score 39% lower
  and a pinball loss of 252.0 against 258.1 for the calibrated trees (p < 0.001).
- The coverage holds over the year, not in every kind of hour: at the cap the 90% range held
  96.3% of the prices, below it 91.2%, and by month from 86.2% to 96.5%.
- Recalibrating the cap probabilities, which are too confident above 70%, lowered the Brier score
  by about 1% (p from 0.16 to 0.29), so they are left as they are.

[The validation-year notebook](notebooks/01-validation-year.ipynb) has the charts and the
analyses behind these, among them a week of ranges against the prices, and [ARCHITECTURE.md](ARCHITECTURE.md#what-the-validation-year-showed)
the details.

## Notebooks

`notebooks/` holds the exploration, saved with its outputs so it reads on GitHub. To run it
on your own data, after `uv run uapf backtest --models all`:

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
