"""The test setup itself: the suite must run the same on a machine with ROS 2 sourced."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _site_with_broken_plugin(site: Path) -> None:
    """A stand-in for /opt/ros/<distro>/lib/python3.x/site-packages: a package that registers a
    pytest plugin which cannot be imported in this environment."""
    package = site / "launch_testing"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("import osrf_pycommon\n")
    metadata = site / "launch_testing-1.0.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: launch_testing\nVersion: 1.0.0\n"
    )
    (metadata / "entry_points.txt").write_text("[pytest11]\nlaunch_testing = launch_testing\n")


def test_pytest_plugins_found_on_pythonpath_are_not_loaded(tmp_path: Path) -> None:
    site = tmp_path / "site-packages"
    _site_with_broken_plugin(site)
    sample = tmp_path / "test_sample.py"
    sample.write_text("def test_sample() -> None:\n    assert True\n")
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-c",
        str(PROJECT_ROOT / "pyproject.toml"),
        "--rootdir",
        str(PROJECT_ROOT),
        "-p",
        "no:cacheprovider",
        "-q",
        str(sample),
    ]
    result = subprocess.run(  # noqa: S603 (this environment's own pytest, fixed arguments)
        command,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(site)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
