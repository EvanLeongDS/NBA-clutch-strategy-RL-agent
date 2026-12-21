"""Shared chart colors (one validated categorical order, one-hue sequential ramps)."""

from __future__ import annotations

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # categorical slots 1-4, fixed order
BLUE_LIGHT = "#cce3fd"                                   # interval bands
NEUTRAL = "#efefef"                                      # "nothing happens" cells
TEXT, TEXT_2 = "#191919", "#666666"
SEQ_BLUE = ["#f7fbff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
SEQ_ORANGE = ["#fff7f2", "#fdd9c4", "#f9a77c", "#f47230", "#c2531c", "#8a3510"]


def cmap(steps: list[str], name: str):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, steps)


def apply(plt) -> None:
    plt.rcParams.update({
        "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#dddddd",
        "lines.linewidth": 2, "lines.markersize": 4, "font.size": 9, "axes.titlesize": 10,
    })
