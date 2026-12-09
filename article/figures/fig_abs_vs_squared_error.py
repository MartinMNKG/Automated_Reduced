"""Pointwise absolute and squared errors on log + min-max profiles (fig:abs_abs2)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as c

plt.rcParams.update({"font.size": 14})

ref, fwd, _ = c.temporal_shift()
r, f = c.transform(ref, fwd, c.SHIFT_SPECIES, *c.TRANSFORMS["Log+Mm"])
t = ref["common_grid"].values

fig, axes = plt.subplots(2, 1, figsize=(5.5, 7), sharex=True)
for ax, sp, name, color, mk in ((axes[0], "Y_H2O", r"H$_2$O", "blue", "^"),
                                (axes[1], "Y_NH3", r"NH$_3$", "green", "o")):
    ax.plot(t, r[sp], color="black", lw=2, marker=mk, markevery=40, ms=8, label=f"{name} detailed")
    ax.plot(t, f[sp], color=color, ls="--", lw=2.5, marker=mk, markevery=40, ms=8, label=f"{name} forward")
    ax.set_ylabel(c.tex(sp), fontsize=18)
    ax.legend(loc="center left", fontsize=11)

    err = np.abs(r[sp].values - f[sp].values)
    axe = ax.twinx()
    axe.plot(t, err, color="red", ls="--", marker="o", markevery=10, ms=5, label="$ABS$")
    axe.plot(t, err ** 2, color="orange", ls=":", lw=2, marker="s", markevery=10, ms=5, label="$ABS^2$")
    axe.set_ylabel("Error")
    axe.legend(loc="center right", fontsize=11)

axes[1].set_xlim(0.028, 0.032)
axes[1].set_xlabel("Time [s]", fontsize=18)
fig.tight_layout()
c.savefig(fig, "fig_abs_vs_squared_error.png")
