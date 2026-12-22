"""Every model the commands can run, by the name the command line uses.

Price models forecast each hour's price; cap models, the probability that it clears at the
maximum cap; range families, five quantiles of it. `uapf backtest` scores them all and
`uapf forecast` runs the chosen ones, so both take them from here.
"""

from __future__ import annotations

from ua_power_forecast.backtest import Forecaster
from ua_power_forecast.baselines import BASELINES
from ua_power_forecast.cap_hits import CapBaseRate, CapGbm
from ua_power_forecast.gbm import Gbm
from ua_power_forecast.lear import Lear
from ua_power_forecast.networks import DayNetwork, HourNetwork, Plan, RangeNetwork
from ua_power_forecast.ranges import QUANTILES, NaiveQuantile, quantile_name

NETWORKS: dict[str, Forecaster] = {
    "dnn": DayNetwork(),
    "mlp": HourNetwork(),
    "gru": HourNetwork(name="gru", recurrent=48, hidden=(48,), plan=Plan(passes=15)),
}
FORECASTERS: dict[str, Forecaster] = {
    **BASELINES,
    "lear": Lear(),
    "gbm": Gbm(),
    "gbm_level": Gbm(name="gbm_level", target="level"),
    **NETWORKS,
}
# A run with all of these also scores the mean of their forecasts, as one more price model.
AVERAGED = ("gbm", "mlp")
# Probabilities that an hour clears at the maximum cap, scored apart from the price forecasts.
CAP_BASELINE = "cap_base_rate"
CAP_CLASSIFIER = "cap_gbm"  # whose probabilities make the fitted price models cap-aware
CAP_FORECASTERS: dict[str, Forecaster] = {CAP_BASELINE: CapBaseRate(), CAP_CLASSIFIER: CapGbm()}
# Ranges of prices from five quantiles of each hour's price, scored apart as well. A family is
# chosen by its name; its models give the quantiles, one each or all of them at once.
RANGE_BASELINE = "naive_range"
RANGE_FAMILIES: dict[str, tuple[str, list[Forecaster]]] = {
    RANGE_BASELINE: ("naive", [NaiveQuantile(quantile_name("naive", q), q) for q in QUANTILES]),
    "gbm_range": (
        "gbm",
        [Gbm(name=quantile_name("gbm", q), loss="quantile", quantile=q) for q in QUANTILES],
    ),
    "mlp_range": ("mlp", [RangeNetwork()]),
}
# A run with both of these also scores the ranges from the mean of their quantiles.
AVERAGED_RANGES = ("gbm_range", "mlp_range")
MODEL_NAMES = (*FORECASTERS, *CAP_FORECASTERS, *RANGE_FAMILIES)
# These need PyTorch, which is optional, and take longer than all the others together, so a
# backtest runs them only when it is asked to.
NEURAL = (*NETWORKS, "mlp_range")
DEFAULT_MODELS = tuple(name for name in MODEL_NAMES if name not in NEURAL)
