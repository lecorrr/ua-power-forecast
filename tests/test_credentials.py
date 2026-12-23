"""The saved ENTSO-E token: who can read it, and where it is."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from ua_power_forecast.credentials import save_token, saved_token, token_file


def test_only_its_owner_can_read_a_saved_token(tmp_path: Path) -> None:
    path = tmp_path / "uapf" / "entsoe-token"
    path.parent.mkdir()
    leftover = path.with_name("entsoe-token.tmp")  # of an interrupted save, open to everyone
    leftover.write_text("half a tok")
    leftover.chmod(0o644)
    umask = os.umask(0)
    try:
        for token in ("first", "second"):
            save_token(token, path)

            assert saved_token(path) == token
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
            assert [file.name for file in path.parent.iterdir()] == ["entsoe-token"]
    finally:
        os.umask(umask)


def test_without_a_saved_token_there_is_none(tmp_path: Path) -> None:
    assert saved_token(tmp_path / "uapf" / "entsoe-token") == ""


def test_the_token_is_kept_with_the_users_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", "")
    assert token_file() == tmp_path / "home" / ".config" / "uapf" / "entsoe-token"

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "settings"))
    assert token_file() == tmp_path / "settings" / "uapf" / "entsoe-token"
