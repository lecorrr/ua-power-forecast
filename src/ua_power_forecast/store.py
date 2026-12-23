"""The data folder: raw downloads, processed tables and a manifest of what each file holds.

Raw files are kept exactly as the source sent them, so processing can be redone and checked
without downloading again. Every write goes to a temporary file first and is renamed into place,
and the manifest records each file's SHA-256, so a file cut short by a power failure is caught
by `uapf check` instead of being read as data. Commands that write take turns: `lock` makes the
second one wait.
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import logging
import os
import re
import shutil
import tarfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ua_power_forecast.errors import StoreError

log = logging.getLogger(__name__)

MANIFEST_VERSION = 1
_KEY_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*$")


@dataclass(frozen=True)
class FileRecord:
    sha256: str
    size_bytes: int
    written_at: str
    source: str
    params: dict[str, str]


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def save_folder(folder: Path, write: Callable[[Path], None]) -> Path:
    """Create `folder` holding what `write` puts in it, all of it or nothing: `write` fills a
    partial folder, which takes the final name only once it is done."""
    if folder.exists():
        raise StoreError(f"{folder} already exists")
    partial = folder.with_name(f"{folder.name}.partial")
    shutil.rmtree(partial, ignore_errors=True)  # left by an interrupted save
    partial.mkdir(parents=True)
    write(partial)
    partial.replace(folder)
    return folder


def _check_key(key: str) -> str:
    if not _KEY_PATTERN.match(key) or any(part in {".", ".."} for part in key.split("/")):
        raise StoreError(f"not a valid data key: {key!r}")
    return key


class DataStore:
    """Raw files under raw/, tables under processed/, and manifest.json describing both."""

    def __init__(self, root: Path, clock: Callable[[], datetime] = lambda: datetime.now(UTC)):
        self.root = root
        self.raw_dir = root / "raw"
        self.processed_dir = root / "processed"
        self.packs_dir = root / "packs"
        self.manifest_path = root / "manifest.json"
        self._clock = clock

    # -- taking turns -------------------------------------------------------------------

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Held by a command for as long as it writes. Each write reads the manifest, adds its file
        and saves it, so two commands at once, such as the morning run and `make data` typed by
        hand, would lose each other's entries: the second waits here until the first is done, and
        however that ends, the system lets go of the lock."""
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / ".lock").open("w") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                log.info("another uapf command is writing to this folder; waiting for it")
                fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    # -- manifest -----------------------------------------------------------------------

    def records(self) -> dict[str, FileRecord]:
        if not self.manifest_path.exists():
            return {}
        try:
            document = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            files = document["files"]
            return {path: FileRecord(**record) for path, record in files.items()}
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise StoreError(f"{self.manifest_path} is not a readable manifest: {error}") from error

    def _record(
        self, relative: str, content: bytes, source: str, params: Mapping[str, str]
    ) -> None:
        records = self.records()
        records[relative] = FileRecord(
            sha256=_sha256(content),
            size_bytes=len(content),
            written_at=self._clock().isoformat(timespec="seconds"),
            source=source,
            params=dict(params),
        )
        document = {
            "version": MANIFEST_VERSION,
            "files": {path: asdict(record) for path, record in sorted(records.items())},
        }
        _atomic_write(self.manifest_path, (json.dumps(document, indent=1) + "\n").encode("utf-8"))

    def _read_checked(self, relative: str) -> bytes:
        path = self.root / relative
        record = self.records().get(relative)
        if record is None:
            raise StoreError(f"{relative} is not in the manifest; fetch or build it first")
        if not path.exists():
            raise StoreError(f"{relative} is in the manifest but missing on disk")
        content = path.read_bytes()
        if len(content) != record.size_bytes or _sha256(content) != record.sha256:
            raise StoreError(
                f"{relative} does not match its manifest entry "
                f"({len(content)} bytes, expected {record.size_bytes}); fetch or build it again"
            )
        return content

    # -- raw downloads --------------------------------------------------------------------

    def has_raw(self, key: str) -> bool:
        return f"raw/{_check_key(key)}" in self.records()

    def write_raw(self, key: str, content: bytes, source: str, params: Mapping[str, str]) -> Path:
        relative = f"raw/{_check_key(key)}"
        if not content:
            raise StoreError(f"refusing to store an empty download as {relative}")
        path = self.root / relative
        _atomic_write(path, content)
        self._record(relative, content, source, params)
        return path

    def read_raw(self, key: str) -> bytes:
        return self._read_checked(f"raw/{_check_key(key)}")

    def raw_keys(self, prefix: str) -> list[str]:
        start = f"raw/{_check_key(prefix)}/"
        return sorted(
            path.removeprefix("raw/") for path in self.records() if path.startswith(start)
        )

    # -- processed tables -----------------------------------------------------------------

    def write_table(self, name: str, frame: pd.DataFrame, source: str = "uapf build") -> Path:
        relative = f"processed/{_check_key(name)}.parquet"
        buffer = io.BytesIO()
        frame.to_parquet(buffer, index=False)
        content = buffer.getvalue()
        _atomic_write(self.root / relative, content)
        self._record(relative, content, source, {"rows": str(len(frame))})
        return self.root / relative

    def read_table(self, name: str) -> pd.DataFrame:
        content = self._read_checked(f"processed/{_check_key(name)}.parquet")
        return pd.read_parquet(io.BytesIO(content))

    def has_table(self, name: str) -> bool:
        return f"processed/{_check_key(name)}.parquet" in self.records()

    # -- integrity --------------------------------------------------------------------------

    def verify(self) -> list[str]:
        """Every problem with the files the manifest lists, as readable lines; empty when sound."""
        problems: list[str] = []
        for relative in self.records():
            try:
                self._read_checked(relative)
            except StoreError as error:
                problems.append(str(error))
        return problems

    # -- packing ----------------------------------------------------------------------------

    def pack(self, with_raw: bool = False) -> Path:
        """A .tar.gz of the manifest and processed tables (and raw files) to attach or archive."""
        problems = self.verify()
        if problems:
            raise StoreError(
                "the data folder has problems; run `uapf check`:\n" + "\n".join(problems)
            )
        prefixes = ("processed/", "raw/") if with_raw else ("processed/",)
        relatives = ["manifest.json", *(r for r in self.records() if r.startswith(prefixes))]
        self.packs_dir.mkdir(parents=True, exist_ok=True)
        target = self.packs_dir / f"uapf-data-{self._clock():%Y%m%d-%H%M}.tar.gz"
        temporary = target.with_name(target.name + ".tmp")
        with tarfile.open(temporary, "w:gz") as archive:
            for relative in relatives:
                archive.add(self.root / relative, arcname=relative)
        temporary.replace(target)
        return target
