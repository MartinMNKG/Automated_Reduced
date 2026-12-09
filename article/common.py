"""Shared settings and helpers for the article scripts.

Kotlarczik et al., "On the role of error metrics in the assessment of chemical
kinetic mechanisms", Combustion and Flame (2026).
"""
import os
import sys

import numpy as np
import pandas as pd

ARTICLE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(ARTICLE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from Fitness.EEM import ABS, RE, RMSE, RE_A, RATIO, _preprocess_data  # noqa: E402
from Fitness.OPTISMOKE import OPTISMOKE  # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA = os.path.join(ARTICLE, "data")
DATABASE = os.path.join(DATA, "database")   # 0D database of Sec. 3-4
GA_DATA = os.path.join(DATA, "GA")          # summaries of the 6 GA runs of Sec. 5
OUTPUT = os.path.join(ARTICLE, "output")    # figures and tables

# ---------------------------------------------------------------------------
# Chemistry and cases
# ---------------------------------------------------------------------------
MECHANISMS = {                        # files in data/ at the repository root
    "Detailed": "detailed.yaml",      # C3MechV3.3
    "MechA": "reduced.yaml",          # Grassi et al., DRGEP skeletal
    "MechB": "STEC_B.yaml",           # Mech A optimised on laminar flame speeds
}
FUEL1, FUEL2 = "NH3", "H2"
OXIDIZER = "O2:0.21, N2:0.78, AR : 0.01"
PRESSURE = [1]
TEMPERATURE = [1000, 1200, 1400]
PHI = [0.8, 1.0, 1.2]
MIXTURE = [0.85]                      # 85 % NH3 / 15 % H2 (volume)
TMAX, DT, LENGTH = 0.1, 1e-6, 1000

# Target species of the optimisation (Sec. 5)
SPECIES = ['Y_NH3', 'Y_H2', 'Y_O2', 'Y_H2O', 'Y_NO', 'Y_NO2', 'Y_N2O', 'Y_NNH', 'Y_HNO', 'Y_N2']

# Temporal shift study (Sec. 4.1)
SHIFT_SPECIES = ["Y_H2O", "Y_NH3", "Y_OH", "Y_HNO"]
SHIFT_CASE = dict(T=1000, phi=0.8)
SHIFT_EPS = 5e-4                      # s
SHIFT_SKIP = 50                       # first points of the profile left out

# GA runs: <fitness>_<start mechanism>
GA_RUNS = ["ABS_A", "RE_A", "OS_A", "ABS_B", "RE_B", "OS_B"]

# ---------------------------------------------------------------------------
# Transformations: label -> (do_log, norm_type)
# ---------------------------------------------------------------------------
TRANSFORMS = {
    "Raw": (False, None),
    "Log": (True, None),
    "Std": (False, "standard"),
    "Log+Std": (True, "standard"),
    "Mm": (False, "minmax"),
    "Log+Mm": (True, "minmax"),
}
METRICS = {"RE": RE, "ABS": ABS, "RMSE": RMSE, "RE_A": RE_A, "RATIO": RATIO}

# Objective of each GA run, as used during the optimisation
OBJECTIVES = {
    "ABS": (ABS, True, "minmax"),     # log + min-max absolute error
    "RE": (RE, False, None),          # relative error
    "OS": (OPTISMOKE, False, None),   # OptiSMOKE++ error, called MSE in the paper
}
OBJ_LABELS = {"ABS": r"$\widehat{ABS}^{mm}$", "RE": "RE", "OS": "MSE"}

# Diverging palette of the A vs B figures: sns.diverging_palette(20, 200)
COLORS = {"Detailed": "black", "MechA": "#c3553a", "MechB": "#3f8387"}
LABELS = {"Detailed": "Ref", "MechA": "A", "MechB": "B"}
# Species order of the A vs B figures
AVSB_ORDER = ['Y_N2', 'Y_H2O', 'Y_O2', 'Y_NH3', 'Y_NO', 'Y_H2', 'Y_N2O', 'Y_HNO', 'Y_NO2', 'Y_NNH']


def tex(sp):
    """'Y_NH3' -> '$Y_{NH_3}$'."""
    name = sp[2:]
    body = "".join(f"_{c}" if c.isdigit() else c for c in name)
    return rf"$Y_{{{body}}}$"


def savefig(fig, name):
    os.makedirs(OUTPUT, exist_ok=True)
    path = os.path.join(OUTPUT, name)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"saved {os.path.relpath(path, ROOT)}")


def save_table(df, name):
    os.makedirs(OUTPUT, exist_ok=True)
    path = os.path.join(OUTPUT, name)
    df.to_csv(path, float_format="%.2e")
    print(df.to_string(float_format=lambda v: f"{v:.2e}"))
    print(f"saved {os.path.relpath(path, ROOT)}")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_database(name):
    """name in {'Detailed', 'MechA', 'MechB'}: processed 0D profiles of the 9 reactors."""
    return pd.read_csv(os.path.join(DATABASE, f"Processing_{name}.csv.gz"), index_col=0)


def load_ga(run, name):
    """Summary file of a GA run (see 03_evaluate_GA.py)."""
    path = os.path.join(GA_DATA, run, name)
    return pd.read_csv(path, index_col=0) if name.startswith("Processing") else pd.read_csv(path)


def case(df, T, phi):
    return df[(df["T_Init"] == T) & (df["Phi_Init"] == phi)].sort_values("common_grid")


def transform(ref, other, species, do_log, norm_type):
    """Apply a transformation fitted on the reference only (Sec. 2.2)."""
    return _preprocess_data(ref, other, species, do_log, norm_type)


def temporal_shift():
    """Reference profiles at 1000 K, phi = 0.8 and their forward / backward shifts of 5e-4 s."""
    ref = case(load_database("Detailed"), SHIFT_CASE["T"], SHIFT_CASE["phi"])
    ref = ref[SHIFT_SPECIES + ["common_grid", "T_Init", "Phi_Init"]].iloc[SHIFT_SKIP:].reset_index(drop=True)
    t = ref["common_grid"].values
    n = int(round(SHIFT_EPS / (t[1] - t[0])))
    fwd, bwd = ref.copy(), ref.copy()
    for sp in SHIFT_SPECIES:
        y = ref[sp].values
        fwd[sp] = np.concatenate([y[n:], np.full(n, y[-1])])    # ignition earlier
        bwd[sp] = np.concatenate([np.full(n, y[0]), y[:-n]])    # ignition later
    return ref, fwd, bwd


def mech_errors(metric, transform_name, species=SPECIES):
    """Per-case errors of Mech A and Mech B against the detailed mechanism."""
    D = load_database("Detailed")
    return {m: eem(metric, D, load_database(m), species, transform_name).set_index(["T_Init", "Phi_Init"]).sort_index()
            for m in ("MechA", "MechB")}


def eem(metric, ref, other, species, transform_name):
    """Per-case, per-species error table for a metric and a transformation."""
    do_log, norm_type = TRANSFORMS[transform_name]
    return METRICS[metric](ref, other, species, True, do_log, norm_type)
