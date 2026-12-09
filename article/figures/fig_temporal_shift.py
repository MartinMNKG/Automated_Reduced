"""Species profiles with imposed temporal shifts and pointwise RE / ABS (fig:D_shift)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as c

plt.rcParams.update({"font.size": 16})

ref, fwd, bwd = c.temporal_shift()
t = ref["common_grid"].values

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, sp in zip(axes.flatten(), ["Y_NH3", "Y_H2O", "Y_HNO", "Y_OH"]):
    y = ref[sp].values
    ax.plot(t, y, color="black", lw=2.5)
    ax.plot(t, fwd[sp], color="green", lw=2.5)
    ax.plot(t, bwd[sp], color="red", lw=2.5)
    ax.set_xlim(0.026, 0.033)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel(c.tex(sp))
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    ax.grid(alpha=0.4)

    axe = ax.twinx()
    for shifted, color in ((fwd, "limegreen"), (bwd, "orangered")):
        diff = np.abs(y - shifted[sp].values)
        axe.plot(t, diff / np.maximum(np.abs(y), 1e-12), color=color, ls="--", lw=2.5)
        axe.plot(t, diff, color=color, ls=":", lw=3)
    axe.set_yscale("log")
    axe.set_ylim(1e-11, 1e8)
    axe.set_ylabel("EEM")

handles = [
    Line2D([], [], color="black", lw=2.5, label="Detailed"),
    Line2D([], [], color="green", lw=2.5, label="Forward"),
    Line2D([], [], color="red", lw=2.5, label="Backward"),
    Line2D([], [], color="limegreen", ls="--", lw=2.5, label="RE(Forward)"),
    Line2D([], [], color="orangered", ls="--", lw=2.5, label="RE(Backward)"),
    Line2D([], [], color="limegreen", ls=":", lw=3, label="ABS(Forward)"),
    Line2D([], [], color="orangered", ls=":", lw=3, label="ABS(Backward)"),
]
fig.tight_layout(h_pad=2, w_pad=3, rect=[0, 0, 1, 0.9])
fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
c.savefig(fig, "fig_temporal_shift.png")
