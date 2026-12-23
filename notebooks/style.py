"""The look of the notebooks' charts and tables: ink, grid, and one colour per model.

Import it and the charts take the style. A model keeps its colour in every chart; baselines and
the alternatives that a model is compared with are gray.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from IPython.display import HTML, display
from matplotlib.axes import Axes
from matplotlib.ticker import StrMethodFormatter
from pandas.io.formats.style import Styler

INK, INK_2, GRID, BASE, REST = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
COLOR = {
    "lear": "#257de0",
    "gbm": "#f47230",
    "gbm+cap": "#00b894",
    "cap_gbm": "#f2a600",
    "mlp+cap": "#6a4ce2",
    "gbm+mlp+cap": "#ec4647",
    "gbm+mlp+cap+cqr": "#ec4647",
    "price": "#257de0",
    "price band": "#cce3fd",
}
RAMP = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
THOUSANDS = StrMethodFormatter("{x:,.0f}")
plt.rcParams.update(
    {
        "figure.figsize": (8, 3.6),
        "figure.dpi": 110,
        "font.size": 10,
        "axes.edgecolor": BASE,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": BASE,
        "ytick.color": BASE,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "lines.linewidth": 2,
        "legend.frameon": False,
        "legend.labelcolor": INK_2,
    }
)


def show(table: Styler, name: str) -> None:
    """A styled table with a fixed id, so the saved notebook changes only when its numbers do."""
    display(HTML(table.set_uuid(name).to_html()))


def label_end(ax: Axes, x: object, y: float, text: str) -> None:
    """Name a line at its right end, in text ink."""
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", color=INK_2)
