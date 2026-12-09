"""Reference and forward-shifted profiles under each transformation (fig:Six_Profiles)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as c

plt.rcParams.update({"font.size": 16})

ref, fwd, _ = c.temporal_shift()
t = ref["common_grid"].values
species = c.SHIFT_SPECIES
colors = {"Y_H2O": "blue", "Y_NH3": "green", "Y_OH": "red", "Y_HNO": "orange"}
markers = {"Y_H2O": "o", "Y_NH3": "v", "Y_OH": "s", "Y_HNO": "*"}
panels = [("(a) log", "Log"), ("(b) std", "Std"), ("(c) std(log)", "Log+Std"),
          ("(d) Raw", "Raw"), ("(e) std (NH3)", "Std"), ("(f) mm", "Mm")]

fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for ax, (title, tr) in zip(axes.flatten(), panels):
    r, f = c.transform(ref, fwd, species, *c.TRANSFORMS[tr])
    shown = ["Y_NH3"] if "NH3" in title else species
    for sp in shown:
        ax.plot(t, r[sp], color="black", lw=2, marker=markers[sp], markevery=20, ms=6)
        ax.plot(t, f[sp], color=colors[sp], ls="--", lw=1.5)
    if "NH3" in title:
        y = r["Y_NH3"].values
        ax.fill_between(t, 0, y, where=y >= 0, color="tab:blue", alpha=0.3)
        ax.fill_between(t, 0, y, where=y < 0, color="tab:orange", alpha=0.3)
    ax.set_xlim(0.025, 0.035)
    ax.set_title(title)
    ax.set_xlabel("Time [s]")

handles = [Line2D([], [], color="black", lw=2, label="Detailed")]
handles += [Line2D([], [], color=colors[sp], ls="--", lw=2, label=sp) for sp in species]
handles += [Patch(color="none", label=""),
            Patch(color="blue", alpha=0.3, label="Positive"),
            Patch(color="orange", alpha=0.3, label="Negative")]
fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=20)
fig.tight_layout()
c.savefig(fig, "fig_transformed_profiles.png")
