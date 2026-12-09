"""Ratio of ratios (Err_A/Err_B)_ABS / (Err_A/Err_B)_REA for each reactor (fig:Ratio_of_Ratio)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as c

plt.rcParams.update({"font.size": 16})

ratio = {}
for metric in ("ABS", "RE_A"):
    err = c.mech_errors(metric, "Log+Mm")
    ratio[metric] = err["MechA"][c.AVSB_ORDER] / err["MechB"][c.AVSB_ORDER]
table = ratio["ABS"] / ratio["RE_A"]
table.index = [f"{T:.0f} / {phi:.1f}" for T, phi in table.index]

fig, ax = plt.subplots(figsize=(14, 10))
sns.heatmap(table, ax=ax, cmap=sns.diverging_palette(20, 200, as_cmap=True), center=1, vmin=0, vmax=2,
            annot=True, fmt=".2f",
            cbar_kws={"label": r"$\frac{(Err_A/Err_B)_{\widehat{ABS}^{mm}}}{(Err_A/Err_B)_{\widehat{RE_A}^{mm}}}$"})
ax.set_xlabel("Species")
ax.set_ylabel(r"$T_{init}$ / $\Phi_{init}$")
ax.tick_params(axis="y", rotation=0)
ax.tick_params(axis="x", rotation=90)
c.savefig(fig, "fig_AvsB_consistency.png")
c.save_table(table, "fig_AvsB_consistency.csv")
