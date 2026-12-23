# Architecture

## Modules

| Module | Owns | May use |
|---|---|---|
| `contracts` | Time zones, zones, weather points, variables, column layouts, the auction close | nothing |
| `errors` | `UapfError` and its subclasses | nothing |
| `periods` | Month arithmetic and the `Period` being fetched | `errors` |
| `store` | The data folder: atomic writes, one writer at a time, folders saved all or nothing, the manifest, integrity checks, packing | `errors` |
| `credentials` | The ENTSO-E token saved on the machine, for runs with nobody there to type it | nothing |
| `sources.http` | GET with timeout and bounded retry; `RetryPolicy`, `FetchOptions` | `errors` |
| `sources.entsoe` | ENTSO-E A44 documents to hourly prices | `contracts`, `periods`, `store`, `sources.http` |
| `sources.open_meteo` | Actual and archived forecast weather to long rows | same |
| `sources.nbu` | Official euro rate | same |
| `days` | Kyiv delivery days: weekends, holidays, martial law, 23- and 25-hour days | `contracts` |
| `caps` | The price cap table and its lookup | `errors` |
| `checks` | Findings about files and tables | `contracts`, `store` |
| `dataset` | The hourly table that notebooks and models start from, through a coming day if asked | `caps`, `days`, `contracts` |
| `cutoff` | What a forecast for a delivery day may know when its auction closes, and which day can be forecast now | `contracts`, `dataset`, `errors` |
| `features` | Day-by-hour matrices, with the one rule for the clock changes; the scaling of LEAR and the networks; naming a missing input | `errors` |
| `baselines` | Naive forecasts: an earlier day's prices, clock hour by clock hour | `cutoff`, `features` |
| `lear` | LEAR, the LASSO benchmark, with inputs known at the close | `cutoff`, `features` |
| `gbm` | Gradient-boosted trees (LightGBM) for all 24 hours at once, and SHAP explanations of their forecasts | `cutoff`, `features`, `errors` |
| `cap_hits` | Hours at the maximum cap: the event, a base rate, a LightGBM classifier, and cap-aware price forecasts | `cutoff`, `evaluation`, `features`, `gbm` |
| `networks` | The neural networks as models: their inputs, their target and their settings, without PyTorch | `cap_hits`, `cutoff`, `errors`, `features`, `lear`, `training` |
| `training` | The networks' layers and how they are trained; the only module that imports PyTorch | `errors` |
| `ranges` | Price ranges from five quantiles of each hour's price: the naive range, cap-aware quantiles, calibration | `baselines`, `cap_hits`, `cutoff`, `evaluation`, `features` |
| `records` | What a run was made with: the git commit, the Python, the libraries and the machine | |
| `analysis` | Finding and listing saved runs, breakdowns of them by month, hour and the cap, and SHAP summaries, for the notebooks | `cap_hits`, `cutoff`, `errors`, `evaluation`, `gbm` |
| `evaluation` | MAE, RMSE, sMAPE and rMAE on common hours; Brier score, log loss and reliability of probabilities; coverage, width, Winkler score and pinball loss of ranges; the Diebold-Mariano test | `errors` |
| `backtest` | The validation and test years, the day-by-day loop in one or more processes, the mean of several models, saved runs, the test ledger | `cutoff`, `errors`, `evaluation`, `store` |
| `models` | Every model the commands can run, by the name the command line uses | `backtest`, `baselines`, `cap_hits`, `gbm`, `lear`, `networks`, `ranges` |
| `forecast` | One delivery day with the chosen models: the inputs it needs, the forecast, its text and files | `backtest`, `cap_hits`, `cutoff`, `errors`, `features`, `models`, `ranges`, `store` |
| `track` | The live record: forecasts saved before their auction closed, against the prices that came, and whether a day has its forecast | `baselines`, `cutoff`, `models` |
| `report` | The client report from a saved run: its figures, its text, Markdown and HTML | `cap_hits`, `charts`, `contracts`, `errors`, `evaluation`, `forecast`, `models`, `store` |
| `charts` | The client report's charts as PNG files | `contracts` |
| `cli` | The `uapf` command; wires sources, store, checks and backtests | everything |

The sources never import each other. Only `cli` creates network clients, so every module below
it runs on recorded data in the tests. Models see the hourly table only through `cutoff`.

`ops/` holds the systemd service and timer that start `uapf daily`; `make schedule` installs them.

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
- **Checked against another source.** The hourly prices that
  [a supplier in Vinnytsia publishes](https://vin.enera.ua/home/article/show/273) for 16, 17 and
  21 November 2026 are the same in all 72 hours, to the kopiyka. No Ukrainian hour is missing since
  January 2023, and no price breaks the cap table.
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
- **Days in parallel.** With `--jobs`, that many processes share the days, started fresh rather
  than forked, with one thread each for the numerical libraries; the result is the same as with
  one process, and a test checks that. A model that fails stops the run there, and the error
  names the model and the day. A long run logs how far it is at every tenth of its days.
- **Every run is kept.** `data/backtests/<time>-<period>/` holds the forecasts and `run.json`
  with the version, the SHA-256 of the data manifest, the scores and the p-values. Two scores
  compare only when the data, the code and the libraries match, so the record also keeps the git
  commit, whether tracked files differed from it, and the Python, library versions, processor
  and core count, with the run's duration for choosing `--jobs`. The commit comes from `git` in
  the checkout the package runs from; an installed copy, or a machine without git, records
  none rather than a guess.

## LEAR

`lear.Lear` is the LASSO-estimated autoregressive model of Lago, Marcjasz, De Schutter and Weron
(2021), the open benchmark of day-ahead price forecasting, fitted to what Ukraine has:

- **Inputs, the same for each of the 24 regressions:** Ukrainian prices 1, 2, 3 and 7 days
  before; two-day-ahead forecasts of temperature, radiation and wind at 100 m for the day; the
  Hungarian prices of the day before; the day's maximum price cap by hour; whether the day is a
  public holiday; and six weekday dummies. That is 223 inputs.
- **Scaling:** every price and input is centred on its median, divided by its MAD and passed
  through asinh; the forecast is transformed back the same way.
- **Penalty:** chosen per hour by LARS and the AIC, with the variance of the scaled prices
  standing in for the noise variance, as in the paper's code (epftoolbox), which ran on the
  scikit-learn of its time. scikit-learn 1.0.2 changed `LassoLarsIC` to estimate the noise from
  a least-squares fit on every input instead: that needs more days than inputs, and with not
  many more (about 290 complete days for 223 inputs in December 2024, ten months into the
  forecast archive) the estimate comes out small and the AIC keeps far more inputs. On made-up
  data shaped like that, the newer estimate sometimes kept 80 inputs and the reference one never
  more than 24. On the real validation year the newer estimate scored LEAR at an rMAE of 0.986
  and the reference one at 1.013: the penalty is not what holds LEAR back (see "What the
  validation year showed").
- **Fitting:** every day, on the last 364 and the last 728 days, keeping only days with every
  input and price present, and leaving out a window with fewer than 56 such days. The forecast
  is the mean of the windows fitted.

Where it differs from the paper, and why:

- The paper's exogenous inputs were load and renewables forecasts, which Ukraine does not publish;
  weather forecasts, the neighbours' prices and the caps take their place.
- The paper averages windows of 8 and 12 weeks and of three and four years. The Ukrainian history
  is too short for the long ones, so one and two years take their place; the short ones are not
  used yet, and whether they help after a cap changes is a question for the validation year.
  Until the forecast archive has a year behind it, both windows hold the same days.
- Six weekday dummies instead of seven, and holidays instead of days off: with an intercept a
  seventh dummy repeats it, and under martial law "day off" repeats the weekend dummies.
- An input that repeats another is left out, as a constant one is. The maximum cap is the same in
  every hour of a band, so it comes in several times over. To a LASSO that changes nothing, but
  scikit-learn's LARS loses its way on exact repeats: its path can end early, leave the LASSO's
  solutions, or crash when two of them reach zero at the same step
  ([scikit-learn issue 9603](https://github.com/scikit-learn/scikit-learn/issues/9603)). Without
  them its fits agree with coordinate descent at the same penalty to 12 decimals. Before this was
  found, it had bent LEAR's forecasts on 104 days of the validation year, by up to 1,199 UAH/MWh in
  an hour; over the year its MAE moved only from 951.9 to 951.5. LARS does warn when it drops a
  repeated input, but that warning had been silenced here as harmless. It no longer is.
- LARS warns when its path nears a perfect fit. That happens far beyond the penalty the AIC picks:
  it kept at most 24 inputs in the comparison above, and the warnings start past 120. That message
  is silenced; every other warning still shows, the one about collinear inputs among them.
- An input missing on the forecast day takes its median over the window; a day that no window
  can be fitted for gets no forecast, and the scores then leave its hours out for every model.

## Gradient boosting

`gbm.Gbm` fits one LightGBM model to all 24 hours: each row is one clock hour of one day.

- **Inputs, 15 per row:** the hour, the weekday and whether the day is a public holiday;
  Ukrainian prices at the same hour 1, 2, 3 and 7 days before; the mean, lowest and highest
  price of the day before; two-day-ahead forecasts of temperature, radiation and wind at 100 m
  for the hour; the Hungarian price at the same hour the day before; and the hour's maximum price
  cap. Trees need no scaling, and LightGBM takes a missing input as it is.
- **Target:** the change from the price at the same hour the day before (`gbm`), or the price
  itself (`gbm_level`). Trees cannot forecast beyond the values they were trained on, and the
  regulator raises the caps that Ukrainian prices sit at: the evening cap went from 9,000 to
  15,000 UAH/MWh on 1 August 2025. After such a raise a model of the price keeps forecasting near
  the old cap until days at the new level fill its window, while a model of the change follows
  from the second day. On made-up prices that jump 2.2 times, the change target's error was a
  third of the level target's, and a test keeps it under half; on ordinary days the two scored
  alike. On the real validation year, in August 2025, `gbm` scored 0.788 and `gbm_level` 0.880.
- **Fitting:** every day, on the last 364 days, with the L1 loss (the median: prices jump, and
  MAE is the main score; `loss="l2"` aims at the mean instead, for comparison); 400 rounds at a
  learning rate of 0.05, 31 leaves, at least 50 rows in a leaf, 80% of the rows and of the
  inputs for each tree. These are common starting values, not yet tuned on the validation
  year. With fewer than 56 days to learn from (eight weeks, the shortest LEAR window in the
  paper) a day gets no forecast, and the change target gives none for hours whose price the day
  before is missing.
- **The same forecast every time:** one thread, a fixed seed and LightGBM's deterministic mode;
  the backtest's processes, not threads, use the cores. A test checks that two processes fit the
  same model.
- **Explanations:** `Gbm.explain` splits each hour's forecast into the price it starts from (the
  day before, for the change target), the model's average output and one SHAP value per input,
  computed by LightGBM's own TreeSHAP. They add up to the forecast exactly, and a test checks it.

## Hours at the cap

`cap_hits` gives each hour of the delivery day a probability of clearing at the maximum cap,
which Ukrainian evening peaks often do.

- **The event:** a price within 1 UAH/MWh of its hour's maximum cap, or above it. Prices are
  published to the kopiyka, so one at the cap equals it.
- **`cap_base_rate`:** for each clock hour, the share of the last 28 days on which it cleared at
  the cap, counted as (hits + 0.5) / (days + 1), a Jeffreys prior: never 0 or 1, so a surprise
  costs a finite log loss.
- **`cap_gbm`:** a LightGBM classifier on the inputs of `gbm` and four about the cap: whether the
  same hour was at the cap the day before and a week before, judged by the caps of those days;
  the share of the day before's hours at the cap; and how far the price the day before was below
  the hour's cap. Refitted daily on 364 days, with 200 rounds at 0.05 and at least 100 rows in a
  leaf, more cautious than the price model: with the price model's settings its log loss on
  made-up data was worse than the base rate's, because boosted trees push probabilities towards
  0 and 1. When every hour of the window is on one side of the cap there is nothing to learn, and
  each clock hour gets its smoothed share of the window instead.
- **Scores:** the Brier score, the log loss (probabilities kept 1e-6 from 0 and 1 for this score
  alone), the Brier skill score against the base rate, and the Diebold-Mariano test with each day
  counted by its mean Brier score. Each run record keeps a reliability table in tenths of
  probability. On the validation year the probabilities were too high above 0.7, but a daily
  logistic recalibration did not lower the Brier score by enough to count, so they are used as
  they come (see what the validation year showed). On made-up data with most weekday evenings at the cap, `cap_gbm` had a Brier
  skill of 0.24 over four weeks and a lower log loss than the base rate.
- The saved forecasts keep each hour's maximum cap, so the event can be worked out again from
  them.

## Cap-aware forecasts

`cap_hits.cap_aware` adds, for each fitted price model, a version that respects the caps:

- each forecast is kept between the hour's minimum and maximum cap, since a price outside them
  cannot clear; on the validation year the trees had forecast 332 (`gbm`) and 422 (`gbm_level`)
  hours above the cap;
- where `cap_gbm` gives the hour at least even odds of clearing at the maximum cap, the forecast
  is the cap. The cap is then the median of what can happen, and the median is the forecast
  with the lowest expected absolute error; one half is where that starts, not a tuned value.

It works on backtest results after the fact, with nothing refitted, and the scores count the
cap-aware versions like any other model (`lear+cap`, `gbm+cap`, `mlp+cap` and so on).

## Neural networks

`networks` has three, trained with PyTorch. PyTorch is an optional extra (`uv sync --extra
neural`), because PyPI's build for Linux brings CUDA along, about 3 GB in all. Only `training`
imports it; everything else works without it, and the pipeline runs every check both ways.

- **`dnn`** has the shape of the benchmark network of Lago et al. (2021): LEAR's 223 inputs go in
  at once, through layers of 256 and 128 units, and the day's 24 prices come out.
- **`mlp`** forecasts one hour at a time, through two layers of 64 units. One network serves all 24
  hours, so every day teaches it 24 times. Its 28 inputs are those of `cap_gbm`, with the hour as
  a place on the clock (the sine and cosine of its angle, and of twice its angle, so that 23:00
  and 00:00 are neighbours) and the weekday as seven flags.
- **`gru`** puts a recurrent layer before that: a GRU with 48 units each way reads the hours of the
  day in order, forwards and backwards, so each hour is forecast with the others in view.
- **Target:** the change from the price at the same hour the day before, as for `gbm`, divided by
  its typical size (the scaled MAD of the changes) and passed through asinh. asinh keeps the
  order of values, so training on the absolute error still aims at the median of the price.
- **Inputs:** scaled as LEAR's are, by the median, the MAD and asinh; in `mlp` and `gru`
  everything in UAH shares one scale, so that a price can be compared with its cap. A missing
  input counts as its median, and an hour whose price the day before is missing gets no forecast.
- **Training:** every day, on all the days before it, up to three years, where the trees use one.
  AdamW on the absolute error, with a learning rate that rises and falls once; 30 passes over the
  days for `mlp`, 15 for `gru` and 40 for `dnn`, 10% dropout. The forecast is the mean of three
  networks that start from different weights.
- **Bound:** a network forecasts no change beyond the largest it learned from, in either direction.
  Trees cannot; a network can, when ordinary inputs combine in a way it has not seen, and
  undoing the asinh then turns a little too far into a lot. Without the bound, `dnn` forecast
  111,285 UAH/MWh for an hour of 27 October 2025, the Monday after the clocks went back, whose
  cap was 15,000.
- **The same forecast every time, on one processor:** one thread, and seeds that leave the
  caller's random numbers alone; a test checks that two processes train the same networks.
  PyTorch picks its kernels to suit the processor, so another kind gives slightly different
  networks: with this one held to the instructions of an older generation, `mlp`'s forecasts moved
  by 2.8 UAH/MWh an hour on average over 61 days of the validation year, and by 72 at most, and
  its MAE by 0.2.
- **Size:** `mlp` has 6,081 weights, `gru` 28,513 and `dnn` 93,336. Networks this small are trained
  on the processor, spread over the backtest's processes like every other model; a GPU is
  neither needed nor used. Each process takes about half a gigabyte of memory.
- **What the settings are worth.** Each line is one `mlp` over the whole validation year, scored by
  MAE after the cap rule, alone and averaged with `gbm`, where `gbm+cap` alone scored 809.9. They
  were measured on a prototype without the bound and with two of the four inputs about the cap.

  | one network | alone | averaged with `gbm` |
  |---|---|---|
  | as shipped, from three different starting weights | 803.6 to 805.5 | 791.2 to 791.6 |
  | the mean of those three | 802.0 | 790.6 |
  | 60 passes instead of 30 | 802.3 | 789.6 |
  | 15 passes | 814.7 | 798.6 |
  | no dropout | 811.8 | 794.1 |
  | one year of history instead of three | 808.6 | 796.9 |
  | no inputs about the cap | 814.7 | 798.0 |

  More passes change no more than another start does, so 30 are enough. Every row of the last
  column beats `gbm+cap` with p below 0.01: the gain from averaging does not hang on the settings.

**The average.** When a run has both `gbm` and `mlp`, `backtest.averaged` adds the mean of their
forecasts, `gbm+mlp`, as one more price model, made cap-aware like the others. The mean of two
forecasts beats them only in the hours where one misses above the price and the other below,
and by the smaller of the two misses. What an average is worth therefore depends on how
differently two models go wrong, and not only on how good each one is.

## Price ranges

`ranges` forecasts five quantiles of each hour's price, 5%, 25%, 50%, 75% and 95%. The 25% and
75% quantiles make a 50% range, the 5% and 95% a 90% range. A family is chosen by its name and its
forecasts are saved one per quantile (`gbm_q05` to `gbm_q95`), whether a model gives one of them
or all five at once.

- **`naive_range`:** the naive forecast plus the quantiles of its errors in the same clock hour
  over the last 56 days; with fewer than 28 errors there is no range. It is the range to beat, as
  `naive` is the forecast to beat.
- **`gbm_range`:** the trees of `gbm`, fitted once per quantile with the quantile (pinball) loss.
  Fitted apart, the quantiles can cross: on the validation year they were out of order in 1,543
  hours. Every step below sorts them.
- **`mlp_range`:** the network of `mlp`, trained on the five quantiles at once with the pinball
  loss averaged over them, which takes no longer than training it on the median. For the median
  alone twice that loss is the absolute error, so one training function serves both.
- **`gbm+mlp`:** when both of these run, the mean of the two, quantile by quantile, is a family of
  its own.
- **Cap-aware quantiles (`+cap`):** kept within the hour's caps, and the τ quantile is set to the
  maximum cap where `cap_gbm` gives the cap a probability of at least 1 − τ: no price clears
  above the cap, so the τ quantile of what can happen is then the cap itself. For the median
  that is the even odds of the cap-aware forecasts above.
- **Calibration (`+cqr`):** conformalized quantile regression (Romano, Patterson and Candès,
  2019). An hour's miss for a range is how far the price fell outside it, negative when inside:
  the larger of low − price and price − high. Each day, a range is widened at both ends by the
  quantile of the misses over the 28 days before, at the level coverage × (1 + 1/n) for n hours,
  taking the next value up; a negative quantile narrows it. The median is left alone, and the
  quantiles are kept within the caps and sorted again. Only earlier days count, whose prices
  were known at the close, and a day with fewer than 14 of them gets no calibrated range, so the
  backtest also forecasts the 28 days before the run's first day. Those forecasts only
  calibrate: they are neither scored nor saved. Four and eight weeks did about equally well on
  the validation year; the shorter window follows a change, such as a raised cap, sooner.
- **Scores:** for each range, the share of prices it held and its mean width; its Winkler score,
  the width plus 2/α times any miss, α being one minus the coverage; and the pinball loss
  averaged over the five quantiles, with the Diebold-Mariano test on it, each day counted by its
  mean. A price on the edge of a range is inside it, which matters at the cap, where a price and
  a quantile are often both exactly the cap.
- **What calibration does not promise:** it holds the coverage over time, not in each kind of
  hour. On the validation year the calibrated 90% range held 96.7% of the prices that cleared at
  the cap and 88.9% of the others, and 85.7% to 95.7% month by month. The guarantee behind the
  method assumes the misses of different days are exchangeable, which prices are not; the
  rolling window is the practical answer, and the test year the real check.

## Forecasting a coming day

`uapf forecast` runs the chosen models for one delivery day, by default the day after the last
Ukrainian price:

- **The table through the day.** The command builds the hourly table again from the processed
  tables, through the day to forecast, so that the day has rows before its prices exist; the
  stored table stays history only. Rebuilt without that extension, it equals the stored table.
- **What it refuses.** Without the Ukrainian prices of the day before, a two-day-ahead forecast
  for each weather variable or the day's maximum cap, it stops and names each gap with the
  command that fills it. Other gaps, such as a missing neighbour price, are left to the models,
  as the backtest leaves them. When only some hours lack a weather forecast, as they could in the
  night before the auction, the forecast is made, names those hours and keeps them in its record;
  `uapf check` reports any empty hour among the last 48 of the weather the models read, which its
  rule for the whole series (1% empty) would pass over.
- **The chosen models.** The mean of the trees' and the network's quantiles, cap-aware and
  calibrated (`gbm+mlp+cap+cqr`), and the cap classifier. The forecast is the median of those
  ranges rather than `gbm+mlp+cap`: on the validation year the two scored the same (an MAE of
  791.5 against 791.1), but `gbm+mlp+cap` fell outside the 50% range in 0.4% of the hours, and a
  client cannot use a forecast that its own range contradicts. `--trees-only` forecasts with the
  trees alone (`gbm+cap+cqr`), which need no PyTorch.
- **The same steps as the backtest.** The models also forecast the 28 days before the day,
  each from what was known at its own close, and the calibration uses their misses. On the same
  machine a replayed past day therefore gives exactly the backtest's numbers, and a test checks
  that to the last digit.
- **The test year.** A forecast learns from every earlier day, the test year included, as a
  model in service would. It shows no score for those days, so it is not a use of the test year
  and does not go into the ledger.
- **The live record.** `uapf forecasts` scores the forecasts made before their auction closed, once
  the prices are in, next to the naive forecast; a day forecast more than once counts by the last
  of them. Replays are left out: the backtest scores past days, and scoring replays here would be
  a way to look at the test year that its ledger does not see.
- **What it keeps.** `data/forecasts/<time>-<day>/` holds `forecast.csv`, prices rounded to the
  kopiyka, and `forecast.json`, the record: the day and its close, whether the forecast was made
  after the close, the last price day, the days it calibrated on, every model's settings, the
  data manifest's hash, the code and the machine, and how long it took.

## The morning run

`uapf daily` brings the data up to date and forecasts tomorrow, by the same commands one would
type; a systemd timer starts it (`ops/`). It exists for the live record, which is only worth as
much as it is complete.

- **It can be started at any time, any number of times.** Until its auction closes, tomorrow is
  forecast once: a run that finds that forecast ends at once, so a try that failed, because the
  network, a source or the power was gone, is made good by the next one. A forecast that had to do
  without some hours of weather, or came from other models, does not count, and is made again.
  After the close a run only brings the data up to date, and every run that did something ends
  with the live record.
- **Why from 06:10.** By then everything a forecast may use is out: today's prices since yesterday
  afternoon, and the last weather forecast, two days ahead for 23:00 tomorrow, by 05:00 at the
  latest. Waiting gains nothing. In rehearsals on the real tables, cut to what these rules have out
  by 06:10, the runs for seven days, the new year and both clock changes among them, gave to the
  kopiyka the numbers that the backtest, or a later replay, has for those days.
- **Why every half hour.** ENTSO-E is slow or down now and then, and a computer at home is off now
  and then. Once the forecast is there, a try takes a few seconds. When the computer was off or
  asleep at the time of a try, systemd makes up for it with one run as soon as it can
  (`Persistent=true`).
- **Failures show.** A step that fails ends the run with its reason, nothing is forecast from data
  that `uapf check` calls wrong, and from 11:00, when few tries are left, a failure is also a
  notice on the desktop.
- **It stays out of the way.** Two processes, about 2 GB for a few minutes, a low priority, and a
  limit of 4 GB without swap, at which the system stops the run and nothing else.
- **One writer at a time.** `fetch`, `build` and `daily` hold a lock on the data folder, since each
  write reads the manifest and saves it again. Typed while the timer's run is under way, they wait
  for it.
- **Why at home and not in the pipeline.** The run needs the ENTSO-E token and keeps the raw data,
  which may not be passed on; in a public repository both would sit one mistake away from
  everyone. The token is a file that only its owner can read, not encrypted, outside the checkout
  and the data folder, so that no commit or data pack can carry it along. The price is that a
  computer that stays off all morning leaves a day without a forecast.

## The client report

`uapf report` turns the newest saved run of the chosen models into a report a client can read
without the rest of this document:

- **What it reports on.** The forecast is what `uapf forecast` gives, the median of the
  calibrated ranges, and the benchmark is `naive`, described in words: the same hour a day
  earlier, or a week earlier for Mondays and weekends. A run qualifies when it scored `naive`,
  `cap_gbm` and the chosen ranges (`gbm+mlp+cap+cqr`).
- **Numbers computed, sentences earned.** Every figure comes from the run when the report is
  written. A sentence that reads something into the figures appears only when they bear it out:
  "as often as they claim" only when both ranges are within 2 points of 50% and 90%, "the gain
  comes from fewer large misses" only when large misses fell by clearly more than typical ones,
  the months the benchmark won by name. The caveat that the models were chosen on the year
  shown appears for the validation year and gives way, on the test year, to one saying the year
  was held back.
- **Two forms of one text.** The report is a list of blocks (headings, paragraphs, bullets,
  tables, charts) rendered twice: as Markdown with PNG files, which reads well on GitHub, and as
  one HTML page with the charts inside, which can be sent or printed as it is.
- **Charts.** `charts` draws them with matplotlib's object interface, so nothing depends on a
  global backend, in the notebooks' style, and saves them without a version stamp, so the
  example in `docs/client-report` changes only when its figures do. `make report-example`
  writes that example again from the newest run of the test year.

## What the validation year showed

On real prices, December 2024 to November 2025, with every model in one run (the tables are in
`notebooks/01-validation-year.ipynb`):

- **LEAR loses only at the cap.** In the 87% of hours that cleared below the maximum cap its MAE
  was 978 against naive's 1,026; in the 13% at the cap, 779 against 361. In evening hours that
  ended at the cap it forecast 9,175 on average against an actual 10,182. The naive forecast
  repeats yesterday's cap and is often exactly right, while LEAR aims at the average of what can
  happen; when an hour clears either at the cap or well below it, that average is far from both.
  Its worst hours were 15:00 to 21:00 (rMAE 1.07 to 1.22), when prices often stop at a cap:
  16:00 did a third of the time, under the day band's 5,600.
- **The loss explains most of it.** The same trees fitted with the L2 loss, aiming at the mean
  instead of the median, scored an rMAE of 0.930 instead of 0.874, with the same RMSE (1,284.6
  against 1,281.7) and an MAE at the cap a third higher (575 against 432). LEAR's linear fit in
  the asinh scale adds to it.
- **The penalty does not.** LEAR scored 0.986 with scikit-learn's newer noise estimate and 1.013
  with the reference one, and neither beats naive (p = 0.29 and 0.70).
- **Cap-aware forecasts help every model**: `lear+cap` 0.968, `gbm+cap` 0.862, `gbm_level+cap`
  0.873, each better than its raw model with p < 0.001, and `gbm+cap` against `gbm_level+cap`
  with p = 0.079. They came from studying this year's errors, so the test year is their honest
  measure.
- **The change target did its job.** In August 2025, when the evening cap rose from 9,000 to
  15,000, `gbm` scored 0.788 and `gbm_level` 0.880; over the year, in the hours from 19:00 to
  21:00 where that cap applies, `gbm` scored 0.86 to 0.93 and `gbm_level` 0.94 to 1.09.
- **In October 2025 LEAR and the trees did worse than naive** (`gbm` 1.069, LEAR 1.188), and
  `gbm+mlp+cap` no better (1.010); November had the most hours at the cap (31%), and LEAR its worst
  month (1.243).
- **Reproducible:** the run gives the same numbers to the last digit on two machines from the same
  data pack, except for the networks, which depend a little on the processor.
- **The trees' ranges need calibrating, and the cap helps them too.** The quantile trees beat the
  naive range on the pinball loss by a fifth (269.5 against 338.7) with ranges that were too narrow:
  the 90% range held 77.9% of the prices, and misses fell over it 10.4% of the time where 5% was
  meant. Cap-aware quantiles brought that to 6.9%, and calibration brought the 90% range to 89.9%
  and the 50% range to 51.5%. `gbm+cap+cqr` is 30% narrower than the naive range at 90%, with a
  Winkler score 37% lower, and each step beats the one before with p < 0.001. The misses left are
  lopsided, 6.7% under the range and 3.4% over, since no price clears above the cap.
- **Recalibrating the cap probabilities did not pay.** A logistic fit on the log odds, refitted
  daily on the 28, 56 or 112 days before, lowered the Brier score by about 1% (p from 0.16 to
  0.29).
- **Neither did averaging the two tree models.** The mean of `gbm+cap` and `gbm_level+cap` scored an
  MAE of 808.1 against 809.9 (p = 0.30); with `lear+cap` the mean scored 814.6 and the median 810.9.
  The averages lowered the RMSE (1,234 for the mean of all three, against 1,282), but the forecasts
  aim at the median, and the two tree models make similar mistakes.
- **A network for every hour does as well as the trees, in its own way.** `mlp+cap` scored 802.6
  against 809.9 (p = 0.20). Below the cap the two are level (880 against 879); at the cap the
  network misses by 290 on average, the trees by 351. `gru+cap`, which reads the whole day in order,
  scored 803.2: no gain. `dnn+cap`, the whole day in and 24 prices out, scored 832.6, better than
  LEAR on the same inputs (p < 0.001) and worse than the trees (p = 0.02).
- **Averaging the trees with the network pays.** `gbm+mlp+cap` scored 791.1, better than the trees
  (p < 0.001) and than the network (p = 0.004), and beat the trees in 10 months of 12. The mean of
  two forecasts gains, in the hours they miss on opposite sides of the price, the smaller of the two
  misses. The two tree models do so in 7.8% of the hours, worth 6.7 UAH/MWh over the year; `gbm+cap`
  and `mlp+cap` in 12.1%, worth 14.6. LEAR does so most, 16.6% and 33.1, but it is so much weaker
  that its mean with the trees is worse than the trees alone.
- **The average gives the best ranges too, and barely needs calibrating.** The network's 90% range
  held 92.4% of the prices as it came, where the trees' held 77.9%, but it is wide. Their mean,
  cap-aware, held 90.9%; calibration made that 91.9% and lowered the pinball loss only from 252.5 to
  252.0 (p = 0.004). Against the calibrated trees, `gbm+mlp+cap+cqr` scored 252.0 to 258.1 (p <
  0.001), and 4,371 to 4,521 on the Winkler score.
- **What moves `gbm`:** over every seventh day of the year, yesterday's price moved its forecasts
  about twice as far as any other input, then solar radiation, the weekday and last week's
  price; the caps and holidays moved them least (mean absolute SHAP values).

`notebooks/01-validation-year.ipynb` holds all of this: the breakdowns by month, hour and the
cap, the L2 experiment, the August raise, the reliability of the cap probabilities and the
recalibration test, the SHAP summary, the networks, the averages and the price ranges, computed
with `analysis` from the saved run.

## The rules for the test year

Written on 23 December 2026, before any model was scored on these days, 1 December 2025 to
30 November 2026.

- **Everything is frozen.** The models, their settings, the chosen forecast and the scores are the
  ones the validation year ended with. A bug that the run brings to light is fixed and reported
  with the numbers before and after.
- **One run, every model:** `uapf backtest --period test --models all`. Each of them is reported,
  whatever it scores.
- **The result** is the MAE of the forecast that `uapf forecast` makes, the median of
  `gbm+mlp+cap+cqr`, against `naive`, with its rMAE and Diebold-Mariano p-value. On the
  validation year it was 791.5 against 939.1, an rMAE of 0.843.
- **What the validation year claimed,** and this year confirms or does not (at p < 0.05):
  1. The average (`gbm+mlp+cap`) beats both the trees and the network on their own.
  2. Knowing the caps improves every fitted model.
  3. LEAR does not beat the naive forecast.
  4. `cap_gbm` beats the base rate at forecasting which hours clear at the cap.
  5. The calibrated ranges hold what they claim, to within 3 points: 47% to 53% of the prices in
     the 50% range and 87% to 93% in the 90% range.
  6. The averaged ranges beat the trees' ranges on the pinball loss.
- **Nothing is chosen here.** If another model scores best, the daily forecast stays as it is: a
  change would need new days to prove itself, and `uapf forecasts` collects them.
- **The first attempt stopped before any score.** On 9 December 2025, its ninth day, LEAR's
  solver crashed on inputs that repeat each other. The fix, described under LEAR, changes LEAR's
  forecasts of the validation year as well, and nothing else; both years were run again with it.
- **Known beforehand to differ.** The maximum cap was 15,000 at every hour from 18 January to
  31 March and again from 1 May, where the validation year had a lower one outside the evening;
  November 2026 has no minimum cap; and ENTSO-E has no neighbour prices for 20 November 2026.

## What the test year showed

The run of 23 December 2026, by the rules above; the tables and charts are in
[the test-year notebook](notebooks/02-test-year.ipynb).

- **The result.** The daily forecast missed by 1,443.2 UAH/MWh on average against 1,849.6 for
  `naive`: an rMAE of 0.780, p < 0.001, where the validation year had 0.843. Prices were 24% higher
  than the year before and moved far more from day to day, so everything missed by more. The
  week-old prices in `naive` suffered most: `naive_d1`, which repeats yesterday's price every day,
  scored 1,596.7, and the daily forecast beat that by 9.6% (p < 0.001).
- **The claims.** Four hold. (1) The average beats the trees (p = 0.001) and the network
  (p = 0.042). (4) `cap_gbm` beats the base rate, with a Brier skill score of 0.254. (5) The 50%
  range held 51.9% of the prices and the 90% range 89.7%. (6) The averaged ranges beat the trees',
  460.5 against 468.7 (p < 0.001).
- **(2) holds in part.** Knowing the caps improved `lear`, `gbm`, `gbm_level` and `dnn` (p < 0.01).
  For `mlp`, `gru` and the average of the trees and `mlp` the gain is within chance (p = 0.45, 0.22
  and 0.17). On the 78 days with a cap for each hour of the day, a third of the hours cleared at
  it, and the rule took 3.3% off the average's MAE; on the 287 days with one cap of 15,000 only
  4.0% did, and it added 0.3%.
- **(3) does not hold.** LEAR beat `naive` by 11.1%, and by 13.7% knowing the caps (p < 0.001 both).
  It did not beat yesterday's price: `lear+cap` scored 1,597.0.
- **The order of the models held** (rank correlation 0.98 with the validation year), so the
  validation year had picked the right one.
- **The hardest hour is the first.** At 00:00 the daily forecast missed by 2,451 on average, in the
  other hours by 1,399. Under the night cap of 5,600 that price had no room to move; under the cap
  of 15,000 it jumps, some days up to the cap, while 01:00 stays low.
- **What it does not change.** On this year the calibrated ranges without the cap rule scored a
  little better (459.3 against 460.5, p = 0.13). By the rules nothing is chosen here, so the daily
  forecast stays as it is, and both that and the first hour are questions for new days.

## Open questions

- What tells apart the days on which the price at 00:00 jumps, since the night cap went from 5,600
  to 15,000. It is the forecast's worst hour: the inputs it has do not tell those days apart.
- Whether the cap rule should step aside on days when one cap covers every hour.
- How the forecast does live. `uapf forecasts` keeps the count; both ideas above need its days, or a
  new held-back year, to be judged.
