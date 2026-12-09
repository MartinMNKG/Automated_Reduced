"""Normalised fitness and contribution of each species to the objective along the GA,
for Mech A and Mech B (fig:Proportion_AB, panels a and b)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as c

D = c.load_database("Detailed")
files = {"ABS": "fitness_abs_species.csv.gz", "OS": "fitness_mse_species.csv.gz", "RE": "fitness_re_species.csv.gz"}

for mech, start_name in (("A", "MechA"), ("B", "MechB")):
    start = c.load_database(start_name)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, obj in zip(axes, ("ABS", "OS", "RE")):
        run = f"{obj}_{mech}"
        metric, do_log, norm = c.OBJECTIVES[obj]
        init = metric(D, start, c.SPECIES, True, do_log, norm)[c.SPECIES].sum()   # generation 0
        per_gen = c.load_ga(run, files[obj]).set_index("gen")[c.SPECIES]
        per_gen = pd.concat([init.to_frame(0).T, per_gen])
        fitness = per_gen.sum(axis=1)

        label = f"{c.OBJ_LABELS[obj]}({mech})"
        ax.plot(fitness.index, fitness / fitness.iloc[0], color="black", label=f"fit {label}")
        ax.set_yscale("log")
        ax.set_ylabel("Normalized fitness")
        ax.set_title(label)
        ax.legend(loc="upper right", fontsize=8)

        axb = ax.twinx()
        share = per_gen.div(fitness, axis=0) * 100
        for sp in c.SPECIES:
            axb.plot(share.index, share[sp], ls="--", alpha=0.7, label=sp)
        axb.set_ylabel("Species contribution (%)")

    handles, labels = axb.get_legend_handles_labels()
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.15)
    fig.legend(handles, labels, loc="lower center", ncol=len(c.SPECIES), bbox_to_anchor=(0.5, -0.1),
               fontsize=14, title="Species")
    c.savefig(fig, f"fig_GA_species_contribution_{mech}.png")
