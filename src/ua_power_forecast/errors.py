"""One base exception for the package, so callers can catch everything it raises on purpose."""


class UapfError(Exception):
    """Base class for errors this package raises deliberately."""


class ConfigError(UapfError):
    """A setting, argument or config file is missing or invalid."""


class SourceError(UapfError):
    """A data source answered with an error or with something this code cannot read."""


class StoreError(UapfError):
    """A stored file is missing, truncated or does not match its manifest entry, or a save
    would overwrite one."""


class DatasetError(UapfError):
    """The hourly table lacks the hours asked for, or has a column no rule covers."""


class ForecastError(UapfError):
    """A forecast cannot be made: an input it needs is not in the data."""


class BacktestError(UapfError):
    """A backtest cannot run as asked, or a model returned something that is not a forecast."""
