"""The shared vocabulary: time zones, market zones, weather points and frame columns.

Every timestamp is stored in UTC. Kyiv time is derived where the market needs it: the
day-ahead auction trades Kyiv delivery days, which have 23 or 25 hours at the clock changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date
from zoneinfo import ZoneInfo

KYIV = ZoneInfo("Europe/Kyiv")
UTC_ZONE = UTC

# ENTSO-E area names as entsoe-py knows them. UA_IPS is the bidding zone covering most of
# Ukraine; the neighbours are the EU markets Ukraine trades with.
TARGET_ZONE = "UA_IPS"
NEIGHBOUR_ZONES: tuple[str, ...] = ("HU", "PL", "SK", "RO")
PRICE_ZONES: tuple[str, ...] = (TARGET_ZONE, *NEIGHBOUR_ZONES)

# The day-ahead auction for delivery day D closes at 12:00 Kyiv time on D-1. Anything a
# forecast uses must have been published before this moment.
AUCTION_CLOSE_HOUR_KYIV = 12


@dataclass(frozen=True)
class Location:
    """A weather point; together the points cover demand centres and solar and wind regions."""

    name: str
    latitude: float
    longitude: float


LOCATIONS: tuple[Location, ...] = (
    Location("kyiv", 50.45, 30.52),
    Location("lviv", 49.84, 24.03),
    Location("kharkiv", 49.99, 36.23),
    Location("dnipro", 48.46, 35.05),
    Location("odesa", 46.48, 30.72),
    Location("mykolaiv", 46.97, 31.99),
)

# Open-Meteo variable names; units are fixed by the request (Celsius, %, W/m2, m/s).
WEATHER_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "cloud_cover",
    "shortwave_radiation",
    "wind_speed_100m",
)
# The values each variable can physically take, in the units above. Anything outside is a glitch
# in the source: the build empties it and keeps the original aside for `uapf check` to report.
WEATHER_LIMITS: dict[str, tuple[float, float]] = {
    "temperature_2m": (-50.0, 55.0),
    "cloud_cover": (0.0, 100.0),
    "shortwave_radiation": (0.0, 1500.0),
    "wind_speed_100m": (0.0, 75.0),
}
# Open-Meteo's reanalysis reaches up to about five days ago; a week keeps clear of its edge.
# The fetch stops that early, and a forecast may only use actual weather that old.
ACTUAL_WEATHER_DELAY_DAYS = 7
# Forecast lead times in days, from Open-Meteo's archive of previous model runs.
FORECAST_LEAD_DAYS: tuple[int, ...] = (1, 2)

ACTUAL = "actual"


def forecast_kind(lead_days: int) -> str:
    return f"forecast_d{lead_days}"


# Where each history starts by default. Open-Meteo keeps previous model runs from January 2024.
PRICE_HISTORY_START = date(2023, 1, 1)
WEATHER_FORECAST_START = date(2024, 1, 1)
RATE_HISTORY_START = date(2023, 1, 1)

# Long-format columns written by the sources and read by checks and the dataset builder.
PRICE_COLUMNS = ("zone", "hour_utc", "price", "currency", "points", "expected_points")
WEATHER_COLUMNS = ("location", "time_utc", "variable", "kind", "value")
RATE_COLUMNS = ("date", "eur_uah")
