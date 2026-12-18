from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from helpers import fixture_bytes, synthetic_tables

from ua_power_forecast.caps import load_caps
from ua_power_forecast.dataset import build_dataset
from ua_power_forecast.errors import SourceError
from ua_power_forecast.sources import entsoe, nbu, open_meteo

UA = entsoe.to_hourly("UA_IPS", entsoe.parse_day_ahead(fixture_bytes("entsoe/ua_ips_dst_uah.xml")))
HU = entsoe.to_hourly("HU", entsoe.parse_day_ahead(fixture_bytes("entsoe/hu_15min_a03.xml")))
RATES = nbu.parse_rates(fixture_bytes("nbu/eur_2026.json"))
WEATHER = pd.concat(
    [
        open_meteo.parse_hourly(fixture_bytes("open_meteo/actual.json"), "kyiv"),
        open_meteo.parse_hourly(fixture_bytes("open_meteo/actual.json"), "odesa").assign(
            value=lambda f: f["value"].fillna(2.0) + 2
        ),
        open_meteo.parse_hourly(fixture_bytes("open_meteo/forecast.json"), "kyiv"),
    ],
    ignore_index=True,
)


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    return build_dataset(pd.concat([UA, HU], ignore_index=True), WEATHER, RATES, load_caps())


def test_one_row_per_hour_of_the_23_hour_kyiv_day(dataset: pd.DataFrame) -> None:
    assert len(dataset) == 23
    assert set(dataset["local_date"]) == {date(2026, 3, 29)}
    assert dataset["hour_index"].tolist() == list(range(23))
    # 03:00 does not exist on the morning the clocks go forward.
    assert 3 not in set(dataset["local_hour"])
    assert dataset["hours_in_day"].unique().tolist() == [23]


def test_prices_in_hryvnias_and_euros_use_the_rate_in_force(dataset: pd.DataFrame) -> None:
    first = dataset.iloc[0]

    # Sunday 29 March has no rate of its own; the rate for Saturday 28 March applies.
    assert first["eur_uah"] == 49.7234
    assert first["price_uah"] == 3100.0
    assert first["price_eur"] == pytest.approx(3100.0 / 49.7234)


def test_neighbours_weather_and_calendar_are_joined_by_hour(dataset: pd.DataFrame) -> None:
    by_hour = dataset.set_index("hour_utc")

    assert by_hour.loc[pd.Timestamp("2026-03-28T23:00Z"), "price_eur_hu"] == 103.0
    assert by_hour["price_eur_hu"].notna().sum() == 2
    # Mean of Kyiv (3.1) and Odesa (5.1) at 22:00 UTC; Odesa alone where Kyiv is empty.
    assert by_hour.loc[
        pd.Timestamp("2026-03-28T22:00Z"), "temperature_2m__actual"
    ] == pytest.approx(4.1)
    assert by_hour.loc[
        pd.Timestamp("2026-03-29T00:00Z"), "temperature_2m__actual"
    ] == pytest.approx(4.0)
    assert "temperature_2m__forecast_d2" in dataset.columns
    assert dataset["is_weekend"].all()
    assert dataset["is_day_off"].all()
    # Resolution No. 70: one maximum for all hours from 18 January to 31 March 2026.
    assert (dataset["cap_max_uah"] == 15000.0).all()
    assert (dataset["cap_min_uah"] == 10.0).all()


def test_missing_hours_become_rows_without_a_price() -> None:
    gappy = UA.drop(index=[5, 6])

    dataset = build_dataset(gappy, pd.DataFrame(), RATES, load_caps())

    assert len(dataset) == 23
    assert dataset["price_uah"].isna().sum() == 2


def test_target_prices_in_euros_are_converted_to_hryvnias() -> None:
    euros = UA.assign(currency="EUR", price=100.0)

    dataset = build_dataset(euros, pd.DataFrame(), RATES, [])

    assert dataset["price_uah"].iloc[0] == pytest.approx(4972.34)
    assert dataset["price_eur"].iloc[0] == 100.0


def test_unknown_currency_or_missing_rates_leave_the_price_empty() -> None:
    dataset = build_dataset(UA.assign(currency="XYZ"), pd.DataFrame(), pd.DataFrame(), [])

    assert dataset["price_uah"].isna().all()
    assert dataset["eur_uah"].isna().all()


def test_a_neighbour_outside_euros_is_refused() -> None:
    with pytest.raises(SourceError, match="expected in EUR"):
        build_dataset(pd.concat([UA, HU.assign(currency="HUF")]), pd.DataFrame(), RATES, [])


def test_no_target_prices_gives_an_empty_table() -> None:
    assert build_dataset(HU, WEATHER, RATES, []).empty


def test_the_autumn_day_has_two_three_oclock_hours() -> None:
    hours = pd.date_range("2026-10-24T21:00Z", periods=25, freq="h")
    autumn = pd.DataFrame(
        {
            "zone": "UA_IPS",
            "hour_utc": hours,
            "price": np.arange(25.0),
            "currency": "UAH",
            "points": 1,
            "expected_points": 1,
        }
    )

    dataset = build_dataset(autumn, pd.DataFrame(), RATES, [])

    assert dataset["hour_index"].tolist() == list(range(25))
    assert (dataset["local_hour"] == 3).sum() == 2
    assert dataset["hours_in_day"].unique().tolist() == [25]


def test_a_coming_day_gets_its_rows_before_its_prices_are_known() -> None:
    sunday = date(2025, 3, 30)  # the spring clock change: 23 hours
    prices, weather, rates = synthetic_tables(
        date(2025, 3, 1), sunday - timedelta(days=1), weather_through=sunday
    )
    plain = build_dataset(prices, weather, rates, load_caps())

    extended = build_dataset(prices, weather, rates, load_caps(), through=sunday)

    coming = extended.loc[extended["local_date"] == sunday]
    assert len(coming) == 23
    assert coming["price_uah"].isna().all()
    assert coming["cap_max_uah"].notna().all()
    assert coming["temperature_2m__forecast_d2"].notna().all()
    assert coming["is_weekend"].all()
    pd.testing.assert_frame_equal(extended.iloc[: len(plain)], plain)


def test_a_day_already_priced_does_not_change_the_table() -> None:
    tables = synthetic_tables(date(2025, 3, 1), date(2025, 3, 10))

    pd.testing.assert_frame_equal(
        build_dataset(*tables, load_caps(), through=date(2025, 3, 5)),
        build_dataset(*tables, load_caps()),
    )
