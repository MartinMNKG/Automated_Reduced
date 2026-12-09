"""EEM(A)/EEM(B) summed over the 9 reactors (fig:AvsB_Heatmap)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as c

plt.rcParams.update({"font.size": 16})

rows = {r"$\widehat{ABS}^{mm}$": "ABS", r"$\widehat{RE_A}^{mm}$": "RE_A"}
table = pd.DataFrame(index=list(rows), columns=c.AVSB_ORDER, dtype=float)
for label, metric in rows.items():
    err = c.mech_errors(metric, "Log+Mm")
    table.loc[label] = err["MechA"][c.AVSB_ORDER].sum() / err["MechB"][c.AVSB_ORDER].sum()

fig, ax = plt.subplots(figsize=(17, 4))
sns.heatmap(table, ax=ax, cmap=sns.diverging_palette(20, 200, as_cmap=True), center=1, vmin=0, vmax=2,
            annot=True, fmt=".2f", linewidths=1, cbar_kws={"label": r"$EEM(A)/EEM(B)$"})
ax.set_xticklabels([c.tex(s) for s in c.AVSB_ORDER], rotation=0, fontsize=20)
ax.set_yticklabels(list(rows), rotation=0, fontsize=24)
c.savefig(fig, "fig_AvsB_ratio.png")
c.save_table(table, "fig_AvsB_ratio.csv")
