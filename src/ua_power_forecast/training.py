"""The networks themselves and how they are trained: the only module that imports PyTorch.

PyTorch is an optional extra (`neural`), so `networks` loads this module when a network is first
used and everything else works without it.

Every network is trained the same way: on the pinball loss of the quantiles it aims at, which
for the median alone is the absolute error, with AdamW under a learning rate that rises and
falls once, for a fixed number of passes over the training days. The forecast is
the mean of a few networks that start from different weights: hour by hour they disagree, and
their mean is a little closer to the prices than any one of them.

A forecast depends only on its data, its plan and the processor: one thread trains it, on random
numbers that come from the plan's seed and leave the caller's alone. Another kind of processor
moves it by a hryvnia or two an hour, because PyTorch picks its kernels to suit.

No network forecasts beyond the targets it learned from. Trees cannot; a network can, when its
inputs combine in a way it has not seen, and undoing the asinh of the targets then turns a
little too far into a lot: without this, `dnn` forecast 111,285 UAH/MWh for an hour of the
validation year whose cap was 15,000.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

from ua_power_forecast.errors import ForecastError

if TYPE_CHECKING:
    from ua_power_forecast.networks import Plan

MAX_GRADIENT = 1.0
WARM_UP = 0.1  # the share of the steps in which the learning rate rises


def feed_forward(inputs: int, hidden: Sequence[int], outputs: int, dropout: float) -> nn.Sequential:
    """Layers of ReLU units from the last axis of the input to `outputs` values, flattened to
    one row per day: 24 outputs for a day's inputs, or one for each of its hours' inputs."""
    layers: list[nn.Module] = []
    width = inputs
    for size in hidden:
        layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
        width = size
    return nn.Sequential(*layers, nn.Linear(width, outputs), nn.Flatten(1))


class HourReader(nn.Module):
    """Reads the hours of a day in order, forwards and backwards, and then forecasts each from
    what it read and from the hour's own inputs."""

    def __init__(
        self, inputs: int, size: int, hidden: Sequence[int], outputs: int, dropout: float
    ) -> None:
        super().__init__()
        self.reader = nn.GRU(inputs, size, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.decide = feed_forward(2 * size + inputs, hidden, outputs, dropout)

    def forward(self, hours: torch.Tensor) -> torch.Tensor:
        read, _ = self.reader(hours)
        forecast: torch.Tensor = self.decide(torch.cat([self.dropout(read), hours], dim=2))
        return forecast


def _train(network: nn.Module, inputs: torch.Tensor, targets: torch.Tensor, plan: Plan) -> None:
    quantiles = torch.tensor(plan.quantiles)
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=plan.learning_rate, weight_decay=plan.weight_decay
    )
    steps = plan.passes * math.ceil(len(inputs) / plan.days_per_step)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, plan.learning_rate, total_steps=steps, pct_start=WARM_UP
    )
    network.train()
    for _ in range(plan.passes):
        for days in torch.split(torch.randperm(len(inputs)), plan.days_per_step):
            optimizer.zero_grad()
            forecast = network(inputs[days]).reshape(*targets[days].shape, len(quantiles))
            miss = targets[days][..., None] - forecast
            # Twice the pinball loss, so that for the median it is the absolute error.
            error: torch.Tensor = 2 * torch.maximum(quantiles * miss, (quantiles - 1) * miss)
            error.mean().backward()
            nn.utils.clip_grad_norm_(network.parameters(), MAX_GRADIENT)
            optimizer.step()
            schedule.step()
    network.eval()


def fit_and_forecast(
    build: Callable[[], nn.Module],
    inputs: np.ndarray,
    targets: np.ndarray,
    today: np.ndarray,
    plan: Plan,
) -> np.ndarray:
    """What networks from `build` forecast from `today`, trained on `inputs` and `targets`, both
    with one row per day: a row per target and a column per quantile of the plan. A network's
    outputs are the quantiles of the first target, then those of the second, and so on."""
    # Checked here because nothing would say so later: the gradient of |NaN| is 0 in PyTorch, so
    # a network learns nothing from such a target and still gives a forecast.
    if not all(np.isfinite(values).all() for values in (inputs, targets, today)):
        raise ForecastError("a network cannot learn from missing or infinite values")
    x = torch.as_tensor(inputs, dtype=torch.float32)
    y = torch.as_tensor(targets, dtype=torch.float32)
    day = torch.as_tensor(today, dtype=torch.float32)[None]
    outputs = []
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # more only slow networks this small down, and change the digits
    try:
        with torch.random.fork_rng(devices=[]):
            for number in range(plan.networks):
                torch.manual_seed(plan.seed + number)
                network = build()
                _train(network, x, y, plan)
                with torch.no_grad():
                    output = network(day)[0]
                if not torch.isfinite(output).all():
                    raise ForecastError("a network's training diverged: it forecasts no number")
                outputs.append(output.clamp(y.min(), y.max()).numpy().astype(float))
    finally:
        torch.set_num_threads(threads)
    return np.asarray(np.mean(outputs, axis=0), dtype=float).reshape(-1, len(plan.quantiles))
