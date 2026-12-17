"""Day-ahead electricity price forecasting for Ukraine."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ua-power-forecast")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0"
