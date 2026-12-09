import pandas as pd 
import numpy as np
import seaborn as sns
import os 
import re
import matplotlib
matplotlib.use("Agg")  # Backend pour génération sans GUI
matplotlib.rcParams.update({"font.size":12})
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from matplotlib.lines import Line2D
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.table import Table
import matplotlib as mpl
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src')))
from Fitness.EEM import ABS,RMSE,RE_A,_preprocess_data


# --- Chargement des fichiers ---
REF = pd.read_csv("Processing_Detailed.csv")
RED_A = pd.read_csv("Processing_Reduced.csv")
RED_B = pd.read_csv("Processing_OptimB.csv")


input_fitness = ['Y_NH3', 'Y_H2', 'Y_O2', 'Y_H2O', 'Y_NO', 'Y_NO2', 'Y_N2O',  'Y_NNH', 'Y_HNO']

transformations = {
    # "Normal":    {"do_log": None,"norm_type" : None},
    "log":       {"do_log": True, "norm_type": None},
    "std":       {"do_log": None, "norm_type": "standard"},
    "mm":        {"do_log": None, "norm_type": "minmax"},
    "log_std":   {"do_log": True,  "norm_type": "standard"},
    "log_mm":    {"do_log": True,  "norm_type": "minmax"},
}
metrics = {"ABS": ABS, "RMSE": RMSE, "RE_A": RE_A}

for t_name, params in transformations.items():
    do_log = params["do_log"]
    norm_type = params["norm_type"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for ax, (m_name, m_fun) in zip(axes, metrics.items()):
        A = m_fun(REF.copy(), RED_A.copy(), input_fitness, True, do_log, norm_type)
        B = m_fun(REF.copy(), RED_B.copy(), input_fitness, True, do_log, norm_type)

        # Format long
        A_long = A.melt(id_vars=["Phi_Init", "T_Init"], var_name="Species", value_name="Error_A")
        B_long = B.melt(id_vars=["Phi_Init", "T_Init"], var_name="Species", value_name="Error_B")
        df = pd.merge(A_long, B_long, on=["Phi_Init", "T_Init", "Species"])

        ax.scatter(df["Error_A"], df["Error_B"], alpha=0.6)
        ax.plot([df["Error_A"].min(), df["Error_A"].max()],
                [df["Error_A"].min(), df["Error_A"].max()],
                "r--", label="y=x")
        ax.set_title(f"{m_name} - {t_name}")
        ax.set_xlabel("EEM(A)")
        ax.set_ylabel("EEM(B)")
        ax.legend()

    plt.tight_layout()
    plt.savefig(f"Scatter/scatter_REDA_vs_REDB_{t_name}.png", dpi=300)
    plt.close()