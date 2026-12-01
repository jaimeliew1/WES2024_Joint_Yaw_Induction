"""
Graphical abstract figure: power gain for two-turbine case

This plot is Figure 4a from the manuscript, with the legend
moved to the side and two lines removed for clarity.

Kirby Heck
2026
"""

import polars as pl
import matplotlib.pyplot as plt

from WES2024.R1 import figuresettings as fs
from WES2024.R1.forpaper.plot_two_turbine_BEM_wdir_fine import load, METHODS

METHODS = ["NoControl", "ThrustControl", "YawModControl", "YawKOmegaControl", "JointControl"]
METHODS = METHODS[::-1]


def plot(df):
    fig, ax = plt.subplots(figsize=(2.5, 1.25))

    col, label = "dP_pct", r"$\Delta$ Farm power (\%)"
    lines = []
    for m in METHODS:
        d = df.filter(pl.col("method") == m).sort("wdir")
        (line,) = ax.plot(
            d["wdir"],
            d[col],
            color=fs.CONTROLLER_COLORS[m],
            ls=fs.CONTROLLER_LINESTYLES[m],
            label=fs.controller_labels[m],
        )
        lines.append(line)
    ax.set_ylabel(label)
    ax.set_xlabel("Wind direction (deg)")
    ax.set_xlim(df["wdir"].min(), df["wdir"].max())

    # fig.tight_layout(rect=(0, 0, 1, 0.92))
    # plt.subplots_adjust(right=0.75)
    fig.legend(handles=lines, loc="center left", bbox_to_anchor=(0.95, 0.5), frameon=False)
    fs.save()


if __name__ == "__main__":
    plot(load("varvortex"))
