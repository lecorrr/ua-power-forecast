from __future__ import annotations

import json
import tarfile
import threading

import pandas as pd
import pytest

from ua_power_forecast.errors import StoreError
from ua_power_forecast.store import DataStore


def test_raw_round_trip_records_hash_and_params(store: DataStore) -> None:
    path = store.write_raw("entsoe/UA_IPS/2026-03.xml", b"<doc/>", "entsoe", {"zone": "UA_IPS"})

    assert path.read_bytes() == b"<doc/>"
    assert store.read_raw("entsoe/UA_IPS/2026-03.xml") == b"<doc/>"
    record = store.records()["raw/entsoe/UA_IPS/2026-03.xml"]
    assert record.size_bytes == 6
    assert record.params == {"zone": "UA_IPS"}
    assert record.written_at == "2026-03-30T09:00:00+00:00"
    assert store.has_raw("entsoe/UA_IPS/2026-03.xml")


def test_raw_keys_lists_one_folder_in_order(store: DataStore) -> None:
    for key in ("entsoe/HU/2026-02.xml", "entsoe/UA_IPS/2026-02.xml", "entsoe/UA_IPS/2026-01.xml"):
        store.write_raw(key, b"x", "entsoe", {})

    assert store.raw_keys("entsoe/UA_IPS") == [
        "entsoe/UA_IPS/2026-01.xml",
        "entsoe/UA_IPS/2026-02.xml",
    ]


def test_a_second_writer_waits_until_the_first_is_done(
    store: DataStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    waiting = threading.Event()
    monkeypatch.setattr("ua_power_forecast.store.log.info", lambda *_: waiting.set())
    order: list[str] = []

    def second() -> None:
        with DataStore(store.root).lock():
            order.append("second")

    thread = threading.Thread(target=second)
    with store.lock():
        thread.start()
        assert waiting.wait(timeout=30)
        order.append("first")
    thread.join(timeout=30)

    assert order == ["first", "second"]


def test_a_writer_that_fails_leaves_the_folder_to_the_next(
    store: DataStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    waited: list[str] = []
    monkeypatch.setattr("ua_power_forecast.store.log.info", waited.append)

    with pytest.raises(StoreError, match="empty download"), store.lock():
        store.write_raw("entsoe/UA_IPS/2026-03.xml", b"", "entsoe", {})
    with store.lock():
        pass

    assert waited == []


def test_empty_download_is_refused(store: DataStore) -> None:
    with pytest.raises(StoreError, match="empty download"):
        store.write_raw("entsoe/UA_IPS/2026-03.xml", b"", "entsoe", {})


@pytest.mark.parametrize(
    "key", ["../escape.xml", "/abs.xml", "a/../b.xml", "a b.xml", "", "a//b.xml", "./a.xml"]
)
def test_keys_outside_the_folder_are_refused(store: DataStore, key: str) -> None:
    with pytest.raises(StoreError, match="not a valid data key"):
        store.write_raw(key, b"x", "test", {})


def test_a_truncated_file_is_caught_on_read_and_by_verify(store: DataStore) -> None:
    path = store.write_raw("nbu/eur/2026.json", b"[1, 2, 3]", "nbu", {})
    path.write_bytes(b"[1, 2")  # what a power cut mid-write would leave without the atomic rename

    with pytest.raises(StoreError, match="does not match its manifest entry"):
        store.read_raw("nbu/eur/2026.json")
    (problem,) = store.verify()
    assert problem.startswith(
        "raw/nbu/eur/2026.json does not match its manifest entry (5 bytes, expected 9)"
    )


def test_a_file_missing_from_disk_or_manifest_is_reported(store: DataStore) -> None:
    path = store.write_raw("nbu/eur/2026.json", b"[]", "nbu", {})
    path.unlink()

    with pytest.raises(StoreError, match="missing on disk"):
        store.read_raw("nbu/eur/2026.json")
    with pytest.raises(StoreError, match="not in the manifest"):
        store.read_raw("nbu/eur/2025.json")


def test_an_unreadable_manifest_is_an_error(store: DataStore) -> None:
    store.root.mkdir(parents=True)
    store.manifest_path.write_text("{not json")

    with pytest.raises(StoreError, match="not a readable manifest"):
        store.records()


def test_tables_round_trip(store: DataStore) -> None:
    frame = pd.DataFrame(
        {
            "hour_utc": pd.date_range("2026-03-29", periods=3, freq="h", tz="UTC"),
            "price": [1.0, 2.0, 3.0],
        }
    )

    store.write_table("prices", frame)

    assert store.has_table("prices")
    pd.testing.assert_frame_equal(store.read_table("prices"), frame)
    assert store.records()["processed/prices.parquet"].params == {"rows": "3"}


def test_pack_holds_manifest_and_tables_and_raw_only_when_asked(store: DataStore) -> None:
    store.write_raw("nbu/eur/2026.json", b"[]", "nbu", {})
    store.write_table("rates", pd.DataFrame({"eur_uah": [49.7]}))

    plain = store.pack()
    with tarfile.open(plain) as archive:
        assert sorted(archive.getnames()) == ["manifest.json", "processed/rates.parquet"]
        manifest = json.loads(archive.extractfile("manifest.json").read())  # type: ignore[union-attr]
    assert plain.name == "uapf-data-20260330-0900.tar.gz"
    assert "raw/nbu/eur/2026.json" in manifest["files"]

    with tarfile.open(store.pack(with_raw=True)) as archive:
        assert "raw/nbu/eur/2026.json" in archive.getnames()


def test_pack_refuses_a_folder_with_damaged_files(store: DataStore) -> None:
    store.write_raw("nbu/eur/2026.json", b"[]", "nbu", {}).write_bytes(b"")

    with pytest.raises(StoreError, match="run `uapf check`"):
        store.pack()
