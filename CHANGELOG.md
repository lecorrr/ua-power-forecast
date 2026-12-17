# Changelog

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
