"""Per-species error distribution over the 9 reactors, initial vs optimised mechanism,
each measured with its own objective (fig:boxplot_optim)."""
import colorsys
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mc
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as c

plt.rcParams.update({"font.size": 16})


def lighten(color, amount=0.7):
    h, l, s = colorsys.rgb_to_hls(*mc.to_rgb(color))
    return colorsys.hls_to_rgb(h, 1 - amount * (1 - l), s)


D = c.load_database("Detailed")
start = {"A": c.load_database("MechA"), "B": c.load_database("MechB")}
palette = {"ABS": ["#e41a1c", "#377eb8"], "OS": ["#4daf4a", "#ff7f00"], "RE": ["#984ea3", "#f781bf"]}
ylims = {"ABS": (1e-1, 1e3), "OS": (1e-9, 1), "RE": (1, 1e7)}

fig, axes = plt.subplots(2, 3, figsize=(22, 14))
for row, mech in enumerate(("A", "B")):
    for col, obj in enumerate(("ABS", "OS", "RE")):
        ax = axes[row, col]
        metric, do_log, norm = c.OBJECTIVES[obj]
        optim = c.load_ga(f"{obj}_{mech}", "Processing_Optimized.csv.gz")
        label = f"{c.OBJ_LABELS[obj]}({mech})"
        long = []
        for source, data in ((mech, start[mech]), (label, optim)):
            err = metric(D, data, c.SPECIES, True, do_log, norm)[c.SPECIES]
            tmp = err.melt(var_name="Species", value_name="Err")
            tmp["Source"] = source
            long.append(tmp)
        colors = palette[obj] if mech == "A" else [lighten(x) for x in palette[obj]]
        sns.boxplot(data=pd.concat(long), x="Species", y="Err", hue="Source", palette=colors,
                    showfliers=False, ax=ax)
        ax.set_yscale("log")
        ax.set_ylim(*ylims[obj])
        ax.set_title(f"Mech {label}")
        ax.set_ylabel(c.OBJ_LABELS[obj])
        ax.tick_params(axis="x", rotation=45)

fig.tight_layout()
c.savefig(fig, "fig_GA_boxplot.png")
