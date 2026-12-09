"""Backward-to-forward error ratio for each metric and transformation (fig:species_errors)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as c

plt.rcParams.update({"font.size": 16})

ref, fwd, bwd = c.temporal_shift()
metrics = ["RE", "ABS", "RMSE", "RE_A", "RATIO"]
labels = {"Raw": "Raw", "Log": "log", "Std": "std", "Log+Std": "std(log)", "Mm": "mm", "Log+Mm": "mm(log)"}

ratio = {}   # (transform, metric) -> Series over species
for tr in c.TRANSFORMS:
    for m in metrics:
        e_f = c.eem(m, ref, fwd, c.SHIFT_SPECIES, tr)
        e_b = c.eem(m, ref, bwd, c.SHIFT_SPECIES, tr)
        ratio[tr, m] = e_b[c.SHIFT_SPECIES].iloc[0] / e_f[c.SHIFT_SPECIES].iloc[0]

n = len(c.TRANSFORMS)
width = 0.14
offsets = (np.arange(n) - (n - 1) / 2) * width
x = np.arange(len(metrics))

fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
for ax, sp in zip(axes.flatten(), ["Y_NH3", "Y_H2O", "Y_HNO", "Y_OH"]):
    for k, tr in enumerate(c.TRANSFORMS):
        vals = [ratio[tr, m][sp] for m in metrics]
        ax.bar(x + offsets[k], vals, width, alpha=0.85, label=labels[tr])
    ax.set_title(c.tex(sp))
    ax.set_ylim(0, 2)
    ax.grid(axis="y", ls="--", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=45, fontsize=20)
for ax in axes[:, 0]:
    ax.set_ylabel(r"$EEM(Bwd)/EEM(Fwd)$")

handles, lab = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, lab, loc="upper center", ncol=n, frameon=False, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout()
c.savefig(fig, "fig_backward_forward_ratio.png")
