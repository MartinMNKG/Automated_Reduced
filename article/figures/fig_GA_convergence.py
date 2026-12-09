"""Normalised fitness of the best mechanism of each generation, for the 6 GA runs
(fig:fitness_convergence). Solid line: objective of the run, dashed: other metrics a posteriori."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as c

D = c.load_database("Detailed")
start = {"A": c.load_database("MechA"), "B": c.load_database("MechB")}
columns = {"ABS": "ABS", "RE": "RE", "OS": "MSE"}
colors = {"ABS": "red", "RE": "blue", "OS": "green"}

fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharey=True)
for ax, run in zip(axes.flatten(), c.GA_RUNS):
    obj, mech = run.split("_")
    hist = c.load_ga(run, "fitness_total.csv.gz")
    for key, (metric, do_log, norm) in c.OBJECTIVES.items():
        ref = metric(D, start[mech], c.SPECIES, False, do_log, norm)   # initial mechanism
        own = key == obj
        ax.plot(hist["gen"], hist[columns[key]] / ref, color=colors[key], label=c.OBJ_LABELS[key],
                ls="-" if own else "--", lw=2 if own else 1.5)
    ax.set_yscale("log")
    ax.set_title(f"Mech : {c.OBJ_LABELS[obj]}({mech})")
    ax.grid(True)
    ax.legend()

fig.tight_layout()
c.savefig(fig, "fig_GA_convergence.png")
