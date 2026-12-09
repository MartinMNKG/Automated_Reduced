"""Error of each species relative to H2O, forward shift (fig:ABS_RMSE_REA)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as c

plt.rcParams.update({"font.size": 16})

ref, fwd, _ = c.temporal_shift()
metrics = {"ABS": "ABS", "RMSE": "RMSE", "RE_A": r"RE$_A$"}
rows = ["Y_NH3", "Y_OH", "Y_HNO"]

# Green at 1, red beyond a factor 2, saturated at a factor 10 (log scale)
cmap = mcolors.LinearSegmentedColormap.from_list(
    "balance",
    [(0.0, "#e8092e"), (0.35, "#cf4a4a"), (0.45, "#5ac85a"), (0.5, "#009a2e"),
     (0.55, "#5ac85a"), (0.65, "#cf4a4a"), (1.0, "#e8092e")])
norm = mcolors.LogNorm(vmin=0.1, vmax=10)

fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
for ax, (m, title) in zip(axes, metrics.items()):
    table = pd.DataFrame(index=rows, columns=list(c.TRANSFORMS), dtype=float)
    for tr in c.TRANSFORMS:
        e = c.eem(m, ref, fwd, c.SHIFT_SPECIES, tr)[c.SHIFT_SPECIES].iloc[0]
        table[tr] = e[rows] / e["Y_H2O"]
    sns.heatmap(table, ax=ax, cmap=cmap, norm=norm, cbar=False, annot=True, fmt=".1f",
                annot_kws={"rotation": 45, "fontweight": "bold", "color": "white"})
    ax.set_title(title)
    ax.set_yticklabels([c.tex(s) for s in rows], rotation=90, va="center")
    ax.tick_params(axis="x", rotation=90)

cax = fig.add_axes([0.93, 0.15, 0.015, 0.7])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
cb.set_ticks([0.1, 0.5, 1, 2, 10])
cb.set_ticklabels(["/10", "/2", "1", "x2", "x10"])
cb.set_label(r"$\frac{EEM(Y_i)}{EEM(Y_{H_2O})}$", size=22)
fig.subplots_adjust(left=0.05, right=0.9, wspace=0.05)
c.savefig(fig, "fig_species_balance.png")
