"""What a saved run was made with: the code's commit, the libraries and the machine.

Two scores can only be compared when they came from the same data, code and libraries. The run
record already holds the data manifest's hash; `provenance` adds the rest. The machine and the
duration say how long a run takes where, which is what decides `--jobs`.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

PACKAGE = "ua-power-forecast"
# The checkout the package runs from, when it was installed from one (uv installs it editable).
ROOT = Path(__file__).resolve().parents[2]
GIT_TIMEOUT_S = 10
CPU_INFO = Path("/proc/cpuinfo")


def _git(root: Path, *args: str) -> str | None:
    """What git prints for `args` in `root`, or None when git is missing or refuses."""
    git = shutil.which("git")
    if git is None:
        return None
    try:
        done = subprocess.run(  # noqa: S603 (a fixed git command, no shell)
            [git, "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def code_version(root: Path = ROOT) -> dict[str, object]:
    """The commit the code ran from, and whether tracked files differed from it. Both are None
    when `root` is not the top of a git checkout, as for an installed wheel, or git is missing."""
    top = _git(root, "rev-parse", "--show-toplevel")
    if top is None or Path(top).resolve() != root.resolve():
        return {"git_commit": None, "git_dirty": None}
    changes = _git(root, "status", "--porcelain", "--untracked-files=no")
    return {
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_dirty": None if changes is None else changes != "",
    }


def library_versions(package: str = PACKAGE) -> dict[str, str]:
    """The installed version of every library `package` depends on, by name; an optional one,
    such as PyTorch, only when it is installed."""
    versions = {}
    for requirement in importlib.metadata.requires(package) or []:
        name = re.split(r"[^A-Za-z0-9._-]", requirement, maxsplit=1)[0]
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            versions[name] = importlib.metadata.version(name)
    return dict(sorted(versions.items()))


def _cpu_model(cpu_info: Path = CPU_INFO) -> str | None:
    """The processor's name from /proc/cpuinfo on Linux; None elsewhere."""
    try:
        text = cpu_info.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return platform.processor() or None
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "model name" and value.strip():
            return value.strip()
    return platform.processor() or None


def environment() -> dict[str, object]:
    """The interpreter, the machine and the libraries a run used."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": _cpu_model(),
        "cpus": os.process_cpu_count(),
        "libraries": library_versions(),
    }


def provenance() -> dict[str, object]:
    """Everything a run record needs to say what produced it, besides the data."""
    return {"code": code_version(), "environment": environment()}
