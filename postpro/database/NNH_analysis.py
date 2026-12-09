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
from Fitness.EEM import RE,ABS,RMSE,RE_A,_preprocess_data


# --- Chargement des fichiers ---
REF = pd.read_csv("Processing_Detailed.csv")
RED_A = pd.read_csv("Processing_Reduced.csv")
RED_B = pd.read_csv("Processing_OptimB.csv")

input_fitness = ['Y_NH3', 'Y_H2', 'Y_O2', 'Y_H2O', 'Y_NO', 'Y_NO2', 'Y_N2O',  'Y_NNH', 'Y_HNO']

sp = "Y_NNH"
os.makedirs(sp,exist_ok=True)


Err_A_log = ABS(REF.copy(), RED_A.copy(), input_fitness,flag_output=True,do_log=True,norm_type=None)
Err_B_log = ABS(REF.copy(), RED_B.copy(), input_fitness,flag_output=True,do_log=True,norm_type=None)

Err_A_mm = ABS(REF.copy(), RED_A.copy(), input_fitness,flag_output=True,do_log=False,norm_type="minmax")
Err_B_mm = ABS(REF.copy(), RED_B.copy(), input_fitness,flag_output=True,do_log=False,norm_type="minmax")

Err_A_log_mm = ABS(REF.copy(), RED_A.copy(), input_fitness,flag_output=True,do_log=True,norm_type="minmax")
Err_B_log_mm = ABS(REF.copy(), RED_B.copy(), input_fitness,flag_output=True,do_log=True,norm_type="minmax")



def plot_heatmap(df, title):
    pivot = df.pivot_table(values=sp, index="Phi_Init", columns="T_Init")
    plt.figure(figsize=(6,4))
    sns.heatmap(pivot, annot=True, cmap="viridis", fmt=".1f")
    plt.title(title)
    plt.xlabel("T_Init [K]")
    plt.ylabel("Phi_Init [-]")
    plt.tight_layout()
    plt.savefig(f"{sp}/heatmap/{title}.png")
    

os.makedirs(f"{sp}/heatmap",exist_ok=True)
plot_heatmap(Err_A_log, f"A_ABS_LOG_{sp}")
plot_heatmap(Err_B_log, f"B_ABS_LOG_{sp}")
plot_heatmap(Err_A_mm, f"A_ABS_MM_{sp}")
plot_heatmap(Err_B_mm, f"B_ABS_MM_{sp}")
plot_heatmap(Err_A_log_mm, f"A_ABS_LOG_MM_{sp}")
plot_heatmap(Err_B_log_mm, f"B_ABS_LOG_MM_{sp}")


def plot_bar_global(*dfs, labels):
    means = [df["Y_NNH"].mean() for df in dfs]
    plt.figure(figsize=(6,4))
    plt.bar(labels, means, color=["skyblue","lightcoral","skyblue","lightcoral","skyblue","lightcoral"])
    plt.ylabel("Erreur moyenne sur Y_NNH")
    plt.xticks(rotation=45)
    plt.title("Comparaison globale des transformations (Y_NNH)")
    plt.tight_layout()
    plt.savefig(f"{sp}/bar/Barplot.png")

os.makedirs(f"{sp}/bar",exist_ok=True)
plot_bar_global(
    Err_A_log, Err_B_log, Err_A_mm, Err_B_mm, Err_A_log_mm, Err_B_log_mm,
    labels=["A-log", "B-log", "A-mm", "B-mm", "A-log+mm", "B-log+mm"]
)


def plot_heatmap_diff(dfA, dfB, title):
    diff = dfA.copy()
    diff["Y_NNH"] = dfA["Y_NNH"] - dfB["Y_NNH"]
    pivot = diff.pivot_table(values="Y_NNH", index="Phi_Init", columns="T_Init")
    plt.figure(figsize=(6,4))
    sns.heatmap(pivot, cmap="coolwarm", center=0, annot=True, fmt=".1f")
    plt.title(title + " (A - B)")
    plt.xlabel("T_Init [K]")
    plt.ylabel("Phi_Init [-]")
    plt.tight_layout()
    plt.savefig(f"{sp}/heatmap_diff/{title}.png")

os.makedirs(f"{sp}/heatmap_diff",exist_ok=True)
plot_heatmap_diff(Err_A_log, Err_B_log, " A_B_ABS_log")
plot_heatmap_diff(Err_A_mm, Err_B_mm, " A_B_ABS_mm")
plot_heatmap_diff(Err_A_log_mm, Err_B_log_mm, "A_B_ABS_log_mm")


def plot_species(df_ref, df_A, df_B, sp):
    """
    Trace les profils temporels de l'espèce `sp` pour chaque couple (Phi_Init, T_Init).
    1 subplot par combinaison (Phi, T).
    Couleurs : Noir=Ref, Rouge=A, Bleu=B.
    """

    Phi_values = sorted(df_ref["Phi_Init"].unique())
    T_values = sorted(df_ref["T_Init"].unique())

    # Grille : lignes = Phi, colonnes = T
    fig, axes = plt.subplots(len(Phi_values), len(T_values),
                             figsize=(4 * len(T_values), 3 * len(Phi_values)),
                             sharex=False, sharey=False)

    # Si un seul Phi ou un seul T, s’assurer que axes est 2D
    if len(Phi_values) == 1:
        axes = np.expand_dims(axes, axis=0)
    if len(T_values) == 1:
        axes = np.expand_dims(axes, axis=1)

    colors = {"Ref": "black", "A": "red", "B": "blue"}

    for i, Phi in enumerate(Phi_values):
        for j, T in enumerate(T_values):
            ax = axes[i, j]
            ref_data = df_ref[(df_ref["Phi_Init"] == Phi) & (df_ref["T_Init"] == T)]
            A_data   = df_A[(df_A["Phi_Init"] == Phi) & (df_A["T_Init"] == T)]
            B_data   = df_B[(df_B["Phi_Init"] == Phi) & (df_B["T_Init"] == T)]

            if ref_data.empty or A_data.empty or B_data.empty:
                ax.axis("off")
                continue

            ax.plot(ref_data["common_grid"], ref_data[sp], color=colors["Ref"], label="Ref")
            ax.plot(A_data["common_grid"],   A_data[sp],   color=colors["A"], label="A")
            ax.plot(B_data["common_grid"],   B_data[sp],   color=colors["B"], label="B")

            ax.set_title(f"T={T}K, Φ={Phi}", fontsize=10)
            ax.grid(True, ls=":")
            if i == len(Phi_values) - 1:
                ax.set_xlabel("Temps [s]")
            if j == 0:
                ax.set_ylabel("Fraction massique [-]")

    # Légende globale
    handles_global = [
        plt.Line2D([0], [0], color=c, lw=2, label=lbl)
        for lbl, c in colors.items()
    ]
    fig.legend(handles=handles_global, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5,0.95))

    plt.suptitle(f"Profil temporel de {sp}", fontsize=14, y=1.02)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Création du dossier et sauvegarde
    os.makedirs(f"{sp}/profile", exist_ok=True)
    plt.savefig(f"{sp}/profile/profile.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"✅ Figure enregistrée dans {sp}/profile/profile.png")

    
plot_species(REF, RED_A, RED_B, sp='Y_NNH')