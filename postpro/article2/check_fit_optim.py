import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import os

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src')))
from Fitness.EEM import RE, ABS
from Fitness.OPTISMOKE import OPTISMOKE

def format_title(folder):
    if "ABS" in folder:
        base = r"$\widehat{ABS}^{mm}$"
    elif "RE" in folder:
        base = "RE"
    elif "OS" in folder:
        base = "MSE"
    else:
        base = folder

    if folder.endswith("_A"):
        mech = "A"
    elif folder.endswith("_B"):
        mech = "B"
    else:
        mech = ""

    return f"Mech : {base}({mech})"
    

# ============================================================
# PATHS
# ============================================================
base_root = "/ifpengpfs/scratch/ifpen/kotlarcm/OPTIM/ARTICLE2"
folders = ["ABS_A", "RE_A","OS_A", "ABS_B", "RE_B", "OS_B"]

species_cols = ['Y_NH3', 'Y_H2', 'Y_O2', 'Y_H2O',
                'Y_NO', 'Y_NO2', 'Y_N2O', 'Y_NNH', 'Y_HNO', 'Y_N2']

# ============================================================
# FIGURE (2 x 3)
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharey=True)
axes = axes.flatten()

# ============================================================
# LOOP OVER FOLDERS
# ============================================================
for i, folder in enumerate(folders):

    base_path = os.path.join(base_root, folder)

    csv_path = os.path.join(base_path, "hist_full_2", "fitness_total.csv")
    det_path = os.path.join(base_path, "Processing_Detailed.csv")
    start_path = os.path.join(base_path, "Processing_Start.csv")

    df = pd.read_csv(csv_path)
    det = pd.read_csv(det_path)
    start = pd.read_csv(start_path)

    Err_ABS = ABS(det, start, species_cols, False, True, "minmax")
    Err_RE  = RE(det, start, species_cols, False, False, None)
    Err_OS  = OPTISMOKE(det, start, species_cols, False, False, None)

    ax = axes[i]

    # ============================================================
    # STYLE RULE
    # ============================================================
    is_ABS = "ABS" in folder
    is_RE  = "RE" in folder
    is_OS  = "OS" in folder
    print(i)
    print(is_OS)

    # ============================================================
    # PLOTS
    # ============================================================
    ax.plot(
        df["gen"],
        df["ABS"] / Err_ABS,
        label=r"$\widehat{ABS}^{mm}$",
        color="red",
        linestyle="-" if is_ABS else "--",
        linewidth=2 if is_ABS else 1.5
    )

    ax.plot(
        df["gen"],
        df["RE"] / Err_RE,
        label="RE",
        color="blue",
        linestyle="-" if is_RE else "--",
        linewidth=2 if is_RE else 1.5
    )

    ax.plot(
        df["gen"],
        df["OPTISMOKE"] / Err_OS,
        label="MSE",
        color="green",
        linestyle="-" if is_OS else "--",
        linewidth=2 if is_OS else 1.5
    )
    ax.set_yscale("log")
    ax.set_title(format_title(folder))
    ax.grid(True)
    ax.legend()

# ============================================================
# REMOVE UNUSED AXES (if any)
# ============================================================
for j in range(len(folders), len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.savefig("ALL_FOLDERS_2x3_ABS_RE_OS.png")
plt.close()