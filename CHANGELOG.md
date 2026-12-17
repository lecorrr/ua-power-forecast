# Changelog

## 0.1.0 - 2026-12-17

- Data layer: ENTSO-E day-ahead prices for Ukraine (UA_IPS) and HU, PL, SK, RO; Open-Meteo actual
  weather and archived one- and two-day forecasts at six points; NBU euro rate; Kyiv calendar with
  martial-law holidays and 23- and 25-hour days; NEURC price caps with cited sources.
- `uapf fetch`, `build`, `check` and `pack`; incremental downloads that keep settled months.
- A data folder written atomically, with a SHA-256 manifest that `uapf check` verifies.
- Checks for duplicates, gaps, incomplete hours, currency changes, impossible weather values,
  rate gaps and jumps, and prices outside known caps.
- CI with ruff, mypy --strict and pytest with branch coverage.
