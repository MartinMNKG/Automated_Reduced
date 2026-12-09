"""Transformed N2O (phi = 0.8) and H2 (T = 1200 K) profiles of Ref, A and B, with the
corresponding error tables (fig:N2O_profiles, tab:N2O_Phi0.8, fig:H2_T1200, tab:Err_H2_T1200)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as c

plt.rcParams.update({"font.size": 16})
STYLES = ["-", "--", ":"]

D = c.load_database("Detailed")
data = {"Detailed": D, "MechA": c.load_database("MechA"), "MechB": c.load_database("MechB")}
# log + min-max fitted on the detailed mechanism over the 9 reactors
transformed = {m: c.transform(D, df, c.SPECIES, *c.TRANSFORMS["Log+Mm"])[1] for m, df in data.items()}
errors = {metric: c.mech_errors(metric, "Log+Mm") for metric in ("ABS", "RE_A")}


def profiles(species, cases, legend, title, name, logx, figsize):
    fig, ax = plt.subplots(figsize=figsize)
    for (T, phi), ls in zip(cases, STYLES):
        for m in ("Detailed", "MechA", "MechB"):
            d = c.case(transformed[m], T, phi)
            ax.plot(d["common_grid"], d[species], color=c.COLORS[m], ls=ls, lw=3)
    handles = [Line2D([], [], color=c.COLORS[m], lw=2.5, label=c.LABELS[m]) for m in c.COLORS]
    handles += [Line2D([], [], color="black", ls=ls, lw=2.5, label=lab) for ls, lab in zip(STYLES, legend)]
    ax.legend(handles=handles, ncol=1 if logx else 2, loc="best" if logx else "upper right",
              fontsize=None if logx else 13,
              bbox_to_anchor=None if logx else (0.88, 0.88))
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel("Time [s]")
    ax.set_title(title)
    c.savefig(fig, name)


def table(species, cases, columns, name):
    rows = {}
    for metric, label in (("ABS", r"ABS^mm"), ("RE_A", r"RE_A^mm")):
        for m, mech in (("MechA", "A"), ("MechB", "B")):
            rows[f"{label}({mech})"] = [errors[metric][m].loc[(T, phi), species] for T, phi in cases]
    c.save_table(pd.DataFrame(rows, index=columns).T, name)


# N2O at phi = 0.8 for the three temperatures
cases = [(T, 0.8) for T in c.TEMPERATURE]
profiles("Y_N2O", cases, [f"T={T}K" for T in c.TEMPERATURE], r"$N_2O$ at $\Phi$=0.8",
         "fig_N2O_profiles.png", logx=True, figsize=(7, 5))
table("Y_N2O", cases, [f"T={T}K" for T in c.TEMPERATURE], "table_N2O_phi0.8.csv")

# H2 at 1200 K for the three equivalence ratios
cases = [(1200, phi) for phi in c.PHI]
profiles("Y_H2", cases, [f"ER={phi}" for phi in c.PHI], r"$H_2$ at T=1200 K",
         "fig_H2_profiles.png", logx=False, figsize=(8, 5))
table("Y_H2", cases, [f"phi={phi}" for phi in c.PHI], "table_H2_T1200.csv")
