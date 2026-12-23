# Changelog

## 1.1.0 - 2026-12-23

The forecast can make itself every morning, so that the live record grows day by day.

- `uapf daily` brings the data up to date and forecasts tomorrow, unless that forecast is there
  already or the auction has closed. It can be started any number of times. `make daily` runs it by
  hand.
- `make schedule` has systemd start it every half hour of the morning until the forecast is there,
  with a limit on its memory and a notice on the desktop when the forecast is still missing after
  11:00; `make unschedule` takes the timer away. The units are in `ops/`.
- `uapf token` tries the ENTSO-E token and saves it, readable only by its owner, so that no command
  asks for it again.
- `uapf forecast` starts four processes at most unless `--jobs` says otherwise. It used to start one
  per core, which comes to about 15 GB of memory on a machine with 24.
- Commands that change the data wait for each other.
- A token that ENTSO-E refuses is named as the reason, with what to do about it.
- `make data` fetches the prices first: they need the token and come from the source that fails
  most often.
- ARCHITECTURE.md says that scikit-learn did warn of the repeated inputs that bent LEAR's fits, and
  that the warning had been silenced here.

## 1.0.0 - 2026-12-23

The forecasting half of the project: the models, the price ranges, the daily forecast and the
client report. The models were chosen on one year and scored once on the next, which had been
kept closed. There the daily forecast missed the price by 22% less than the naive benchmark and
by 10% less than repeating yesterday's price, and its 90% ranges held 89.7% of the prices.

- `cutoff.information_at` gives each forecast only what was published by its auction close and
  refuses columns without a publication rule; a test replaces everything published later with
  nonsense and checks that nothing a model sees changes.
- Naive baselines `naive`, `naive_d1` and `naive_d7`, matched by clock hour across clock changes.
- MAE, RMSE, sMAPE and rMAE on the hours every model covers, and the one-sided multivariate
  Diebold-Mariano test.
- `uapf backtest` over the validation or test year or chosen days; each run is saved with the
  SHA-256 of the data manifest, and every run that touches the test year goes into a ledger.
- LEAR, the LASSO benchmark of Lago et al. (2021): 24 hourly regressions on prices, weather
  forecasts, Hungarian prices, caps and the calendar, refitted daily on one- and two-year windows;
  the differences from the paper are listed in ARCHITECTURE.md.
- `features.daily_matrix`, one clock-change rule for the baselines and LEAR.
- `uapf backtest --jobs` splits the days across processes, one per core by default.
- Gradient-boosted trees (LightGBM), one model for all 24 hours, refitted daily on 364 days:
  `gbm` forecasts the change from the price the day before, so it can follow a raised cap;
  `gbm_level` forecasts the price itself, for comparison.
- `Gbm.explain`: each hour's forecast split into its starting price, the model's average
  output and one TreeSHAP value per input, adding up to the forecast exactly.
- Hours at the maximum cap as probabilities: `cap_base_rate`, the smoothed share of the last
  28 days at the cap, and `cap_gbm`, a LightGBM classifier on the price model's inputs and four
  about the cap. Scored by the Brier score, log loss, the Brier skill score, a Diebold-Mariano
  test on the Brier score and a reliability table; `uapf backtest` prints them in a table of
  their own and runs the base rate with any cap model.
- Saved backtest forecasts keep each hour's maximum cap.
- An ENTSO-E request that gets no answer within 60 s, or loses its connection, is retried with
  growing waits like an outage. `uapf fetch prices` used to stop with a traceback the first time
  the server was that slow; after four tries it now stops with a message naming the zone and
  month, and running it again resumes where it stopped.
- ENTSO-E answers 527 and 599, which entsoe-py itself retries, are retried here too once it
  gives up.
- LEAR chooses its penalty as the paper's code did: the AIC with the variance of the scaled
  prices as the noise variance, which scikit-learn used before 1.0.2. Its newer estimate, from a
  least-squares fit on every input, needs more days than inputs and kept far more inputs with
  the ten months of forecasts the archive had in December 2024; the first validation run scored
  LEAR at an rMAE of 0.976 with it. A window now needs 56 complete days, as the trees do
  (`features.MIN_DAYS`).
- Cap-aware price forecasts: with `cap_gbm`, LEAR and the trees are also scored as `<model>+cap`,
  kept within the hour's caps and set to the maximum cap where the classifier gives at least
  even odds. Saved forecasts keep each hour's minimum cap too.
- The README has the validation year's results and ARCHITECTURE.md what they showed.
- `notebooks/01-validation-year.ipynb`: prices and caps, the models by month and hour, why
  LEAR loses at the cap, the L2 experiment, the August raise, the reliability of the cap
  probabilities and a SHAP summary, run on the real validation year and saved with its outputs.
  `make notebooks` runs it again; its tools are in the optional `notebooks` group.
- `analysis`: breakdowns of saved runs and SHAP summaries; `Gbm(loss="l2")` for the mean.
- Part 6, price ranges. A range family forecasts five quantiles of each hour's price, which make
  a 50% and a 90% range: `naive_range`, the naive forecast plus the quantiles of its own recent
  errors, and `gbm_range`, the trees fitted once per quantile (`Gbm(loss="quantile")`). With
  `cap_gbm` they are also made cap-aware, and every fitted family is also calibrated by
  conformalized quantile regression on the 28 days before each day (`+cqr`,
  `--calibration-days`); the fitted families forecast those days before the first as well, so
  the first day is calibrated too. `uapf backtest` scores the ranges in a table of their own:
  coverage, width, the Winkler score, the pinball loss and a Diebold-Mariano test on it.
- `find_run` also finds runs by the range families they scored.
- The notebook has two more sections, on the price ranges and on averaging the point forecasts,
  and tries recalibrating the cap probabilities; neither averaging the two tree models nor
  recalibration paid, and both are left out of the models.
- Part 7 begins. Each run record also keeps the git commit it ran from, whether tracked files
  differed from it, the Python, library versions, processor and core count, and the run's
  duration; `uapf runs` lists the saved runs, newest first, with the best point model and range
  family of each.
- `uapf forecast` forecasts the next delivery day, or replays a past one, with the chosen models:
  each hour's forecast (the median of the calibrated ranges), its 50% and 90% ranges and the
  chance of the maximum cap. It names any missing input with the command that fetches it, and
  saves the hours as CSV with a record. `build_dataset` can run the table through a day whose
  prices are not known yet.
- The model registry moved to `models` and saving a folder all or nothing to `store`, for the
  backtest and the forecast to share.
- `uapf report` writes the client report from the newest saved run of the chosen models, as
  Markdown with PNG charts and as one HTML page, in plain English; every number is computed from
  the run and every sentence that interprets one appears only when the run bears it out.
  `docs/client-report` holds the report on the validation year, written by `make
  report-example`. matplotlib moved from the notebooks group to the main dependencies.
- `uapf check` names every missing stretch of hours, not only the first three hours, so a second
  missing day shows. `uapf forecast`, asked for a day whose weather forecasts are not out yet,
  says on which day they come. The package builds without a warning on uv up to 0.14.
- Part 5: three neural networks trained with PyTorch, an optional extra (`uv sync --extra
  neural`). `dnn` has the shape of the field's benchmark network, `mlp` forecasts one hour at a
  time with one network for all the hours, and `gru` adds a recurrent layer over the day.
  `uapf backtest --models all` runs them with the rest; without PyTorch the run stops before it
  starts and says how to install it. The pipeline checks the project with PyTorch and without.
- When `gbm` and `mlp` both run, the mean of their forecasts is scored too, as `gbm+mlp`.
- `mlp_range` gives price ranges from the network, trained on the five quantiles at once, and with
  `gbm_range` the mean of the two families is scored as well, cap-aware and calibrated.
- `uapf forecast` and `uapf report` use that mean, and the forecast names what it is made from;
  `uapf forecast --trees-only` does without PyTorch. The report said that inputs were taken at
  12:00 the day before the auction; the auction itself closes then, the day before delivery.
- On the validation year the mean of the trees and the network scored an MAE of 791.1, against
  809.9 for the trees and 802.6 for the network, and its calibrated ranges a pinball loss of 252.0
  against 258.1. The notebook has new sections on the networks and on why averaging these two pays.
- A run record lists the optional libraries that are installed.
- LEAR leaves out an input that repeats another. The maximum cap is the same in every hour of a
  band, and scikit-learn's LARS can end its path early, leave the LASSO's solutions or crash on
  exact repeats; the first run on the test year crashed on its ninth day, before any score. It had
  also bent LEAR's forecasts on 104 days of the validation year, though its MAE there moved only
  from 951.9 to 951.5. No other model uses it.
- A backtest stops at the day a model fails and names both. It used to report the failure only
  after every other process had finished its share of the days. A long run logs its progress.
- `uapf forecasts` keeps the live record: the forecasts made before their auctions closed, and
  once the prices are in, their error next to the naive forecast's and how often their ranges
  held.
- `uapf forecast` names the hours of the day that lack a weather forecast and keeps them in its
  record, and `uapf check` reports any empty hour at the end of the weather that the models read.
  Both had passed over a few missing hours.
- The test year is scored. The rules and the claims to check were committed before the run, and
  `notebooks/02-test-year.ipynb` answers them. The two notebooks share their style in
  `notebooks/style.py`.
- The client report also compares the forecast with repeating yesterday's price, when that did
  better than the benchmark. The example in `docs/client-report` is now on the test year.

## 0.1.0 - 2026-12-17

- Data layer: ENTSO-E day-ahead prices for Ukraine (UA_IPS) and HU, PL, SK, RO; Open-Meteo actual
  weather and archived one- and two-day forecasts at six points; NBU euro rate; Kyiv calendar with
  martial-law holidays and 23- and 25-hour days; NEURC price caps with cited sources.
- `uapf fetch`, `build`, `check` and `pack`; incremental downloads that keep settled months.
- A data folder written atomically, with a SHA-256 manifest that `uapf check` verifies.
- Checks for duplicates, gaps, incomplete hours, currency changes, rate gaps and jumps, and
  prices outside known caps. Empty weather values are reported with the gaps they form, once for
  all locations that share them.
- Impossible weather values are emptied at build and kept in `weather_rejected` for the check to
  list, so one glitch in the source does not fail `uapf check`.
- pytest loads only its named plugins, so the suite also runs in a shell with ROS 2 sourced.
- Price caps from January 2023 by hour of the day, from nine NEURC decisions, dated by delivery
  day.
- Weather series start at their first value, so the months before Open-Meteo's forecast archive
  begins are not reported as gaps.
- Ctrl+C prints one line and exits with 130; ending the token prompt without a token is explained.
- CI with ruff, mypy --strict and pytest with branch coverage.
