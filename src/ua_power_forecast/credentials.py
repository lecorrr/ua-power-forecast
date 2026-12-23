"""The ENTSO-E token saved on this machine, for runs with nobody there to type it.

It is kept outside the checkout and the data folder, so that no commit and no data pack can carry
it along, in a file that only its owner can read. It is not encrypted: whoever can read the
owner's files can read it, as with the tokens that command-line tools such as gh keep.
"""

from __future__ import annotations

import os
from pathlib import Path


def token_file() -> Path:
    """Where the token is kept: ~/.config/uapf/entsoe-token, or under $XDG_CONFIG_HOME if set."""
    config = os.environ.get("XDG_CONFIG_HOME", "")
    return (Path(config) if config else Path.home() / ".config") / "uapf" / "entsoe-token"


def save_token(token: str, path: Path) -> None:
    """Write the token for the owner's eyes only, in place of the one saved before."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.unlink(missing_ok=True)  # one left behind would keep the permissions it had
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(token + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def saved_token(path: Path) -> str:
    """The saved token, or nothing when none was saved."""
    try:
        return path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""
