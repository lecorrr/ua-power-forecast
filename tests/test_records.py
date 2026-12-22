from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import NoReturn

import numpy as np
import pandas as pd
import pytest

from ua_power_forecast import records


@pytest.fixture
def git() -> str:
    path = shutil.which("git")
    if path is None:
        if os.environ.get("CI"):
            pytest.fail("git is missing in the pipeline")
        pytest.skip("git is not installed")
    return path


def run_git(git: str, root: Path, *args: str) -> str:
    """Run git in `root` without the user's own settings, such as commit signing."""
    quiet = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    done = subprocess.run(  # noqa: S603 (a fixed git command, no shell)
        [git, "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
        capture_output=True,
        text=True,
        check=True,
        env=quiet,
    )
    return done.stdout.strip()


@pytest.fixture
def checkout(git: str, tmp_path: Path) -> Path:
    root = tmp_path / "checkout"
    root.mkdir()
    run_git(git, root, "init", "-q")
    (root / "model.py").write_text("WINDOW = 364\n")
    run_git(git, root, "add", "model.py")
    run_git(git, root, "commit", "-q", "-m", "first")
    return root


def test_a_checkout_records_its_commit_and_whether_tracked_files_changed(
    git: str, checkout: Path
) -> None:
    commit = run_git(git, checkout, "rev-parse", "HEAD")
    assert records.code_version(checkout) == {"git_commit": commit, "git_dirty": False}

    (checkout / "notes.txt").write_text("untracked files are not the code\n")
    assert records.code_version(checkout)["git_dirty"] is False

    (checkout / "model.py").write_text("WINDOW = 182\n")
    assert records.code_version(checkout) == {"git_commit": commit, "git_dirty": True}


def test_outside_the_top_of_a_checkout_nothing_is_claimed(checkout: Path, tmp_path: Path) -> None:
    (checkout / "src").mkdir()
    (tmp_path / "plain").mkdir()

    for root in (checkout / "src", tmp_path / "plain"):
        assert records.code_version(root) == {"git_commit": None, "git_dirty": None}


def test_without_git_nothing_is_claimed(checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda _: None)

    assert records.code_version(checkout) == {"git_commit": None, "git_dirty": None}


def test_the_libraries_are_the_installed_versions_of_the_dependencies() -> None:
    versions = records.library_versions()

    assert versions["pandas"] == pd.__version__
    assert {"lightgbm", "numpy", "scikit-learn"} <= set(versions)
    assert list(versions) == sorted(versions)


def test_the_cpu_is_named_from_cpuinfo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nmodel name\t: AMD Ryzen 9 7900X 12-Core Processor\n")
    monkeypatch.setattr("platform.processor", lambda: "")

    assert records._cpu_model(cpuinfo) == "AMD Ryzen 9 7900X 12-Core Processor"
    assert records._cpu_model(tmp_path / "missing") is None


def test_the_environment_names_the_interpreter_machine_and_libraries() -> None:
    environment = records.environment()

    assert environment["python"] == platform.python_version()
    assert environment["cpus"] == os.process_cpu_count()
    assert environment["libraries"] == records.library_versions()


def test_a_git_that_hangs_or_fails_to_start_claims_nothing(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def hang(*_: object, **__: object) -> NoReturn:
        raise subprocess.TimeoutExpired("git", records.GIT_TIMEOUT_S)

    monkeypatch.setattr("subprocess.run", hang)

    assert records.code_version(checkout) == {"git_commit": None, "git_dirty": None}


def test_an_optional_library_is_listed_when_it_is_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requirements = [
        "numpy>=2.3",
        "pytest>=9.2; extra == 'installed'",
        "no-such-library>=1; extra == 'absent'",
    ]
    monkeypatch.setattr("importlib.metadata.requires", lambda _: requirements)

    assert records.library_versions() == {"numpy": np.__version__, "pytest": pytest.__version__}


def test_a_cpuinfo_without_a_model_name_falls_back_to_the_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nBogoMIPS\t: 48.00\n")
    monkeypatch.setattr("platform.processor", lambda: "aarch64")

    assert records._cpu_model(cpuinfo) == "aarch64"


def test_the_provenance_holds_the_code_and_the_environment() -> None:
    provenance = records.provenance()

    assert set(provenance) == {"code", "environment"}
    code = provenance["code"]
    assert isinstance(code, dict)
    assert set(code) == {"git_commit", "git_dirty"}
