import pandas as pd 
import numpy as np
import seaborn as sns
import os 
import re
import matplotlib
matplotlib.use("Agg")  # Backend pour génération sans GUI
matplotlib.rcParams.update({"font.size":18})
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from matplotlib.lines import Line2D
from scipy.spatial.distance import pdist, squareform


def RE(D,R) : 
    results = []

    # Identification des espèces (colonnes qui commencent par 'Y_')
    species_cols = [col for col in R.columns if col.startswith("Y_")]

    # Boucle sur chaque condition expérimentale
    for (phi, T) in D.groupby(["Phi_Init", "T_Init"]).groups.keys():
        # Sélection des sous-ensembles pour cette condition
        D_sub = D[(D["Phi_Init"] == phi) & (D["T_Init"] == T)].sort_values("common_grid")
        R_sub = R[(R["Phi_Init"] == phi) & (R["T_Init"] == T)].sort_values("common_grid")

        # Vérifier que les grilles temporelles correspondent
        if not np.allclose(D_sub["common_grid"].values, R_sub["common_grid"].values):
            raise ValueError(f"Grilles temporelles différentes pour Phi={phi}, T={T}")

        # Calcul RMSE espèce par espèce
        for sp in species_cols:
            diff = np.abs(D_sub[sp].values - R_sub[sp].values)
            err = diff / np.maximum(np.abs(D_sub[sp]).values,1e-12)
            results.append({"Phi_Init": phi, "T_Init": T, "Species": sp, "RE": np.sum(err)})
    df = pd.DataFrame(results)
    
    return df.pivot(index=["Phi_Init", "T_Init"], columns="Species", values="RE").reset_index()

def ABS(D,R) : 
    results = []

    # Identification des espèces (colonnes qui commencent par 'Y_')
    species_cols = [col for col in R.columns if col.startswith("Y_")]

    # Boucle sur chaque condition expérimentale
    for (phi, T) in D.groupby(["Phi_Init", "T_Init"]).groups.keys():
        # Sélection des sous-ensembles pour cette condition
        D_sub = D[(D["Phi_Init"] == phi) & (D["T_Init"] == T)].sort_values("common_grid")
        R_sub = R[(R["Phi_Init"] == phi) & (R["T_Init"] == T)].sort_values("common_grid")

        # Vérifier que les grilles temporelles correspondent
        if not np.allclose(D_sub["common_grid"].values, R_sub["common_grid"].values):
            raise ValueError(f"Grilles temporelles différentes pour Phi={phi}, T={T}")

        # Calcul RMSE espèce par espèce
        for sp in species_cols:
            err = np.abs(D_sub[sp].values - R_sub[sp].values)
           
            results.append({"Phi_Init": phi, "T_Init": T, "Species": sp, "ABS": np.sum(err)})
    df = pd.DataFrame(results)
    return df.pivot(index=["Phi_Init", "T_Init"], columns="Species", values="ABS").reset_index() 

def RMSE(D,R) : 
    results = []

    # Identification des espèces (colonnes qui commencent par 'Y_')
    species_cols = [col for col in R.columns if col.startswith("Y_")]

    # Boucle sur chaque condition expérimentale
    for (phi, T) in D.groupby(["Phi_Init", "T_Init"]).groups.keys():
        # Sélection des sous-ensembles pour cette condition
        D_sub = D[(D["Phi_Init"] == phi) & (D["T_Init"] == T)].sort_values("common_grid")
        R_sub = R[(R["Phi_Init"] == phi) & (R["T_Init"] == T)].sort_values("common_grid")

        # Vérifier que les grilles temporelles correspondent
        if not np.allclose(D_sub["common_grid"].values, R_sub["common_grid"].values):
            raise ValueError(f"Grilles temporelles différentes pour Phi={phi}, T={T}")

        # Calcul RMSE espèce par espèce
        for sp in species_cols:
            diff = D_sub[sp].values - R_sub[sp].values
            rmse = np.sqrt(np.mean(diff**2))
            results.append({"Phi_Init": phi, "T_Init": T, "Species": sp, "RMSE": rmse})
    df = pd.DataFrame(results)
    return df.pivot(index=["Phi_Init", "T_Init"], columns="Species", values="RMSE").reset_index()

def REAREA(D,R) : 
    results = []

    # Identification des espèces (colonnes qui commencent par 'Y_')
    species_cols = [col for col in R.columns if col.startswith("Y_")]

    # Boucle sur chaque condition expérimentale
    for (phi, T) in D.groupby(["Phi_Init", "T_Init"]).groups.keys():
        # Sélection des sous-ensembles pour cette condition
        D_sub = D[(D["Phi_Init"] == phi) & (D["T_Init"] == T)].sort_values("common_grid")
        R_sub = R[(R["Phi_Init"] == phi) & (R["T_Init"] == T)].sort_values("common_grid")
        t = D_sub["common_grid"].values
        # Vérifier que les grilles temporelles correspondent
        if not np.allclose(D_sub["common_grid"].values, R_sub["common_grid"].values):
            raise ValueError(f"Grilles temporelles différentes pour Phi={phi}, T={T}")

        # Calcul RMSE espèce par espèce
        for sp in species_cols:
            a_d = np.trapezoid(D_sub[sp].values, x=t)                # référence
            a_r = np.trapezoid(R_sub[sp].values, x=t)    # prédiction forward
            err = np.abs(a_d-a_r)/np.maximum(np.abs(a_d),1e-12)
            results.append({"Phi_Init": phi, "T_Init": T, "Species": sp, "REAREA": err})
    df = pd.DataFrame(results)
    return df.pivot(index=["Phi_Init", "T_Init"], columns="Species", values="REAREA").reset_index()

def IE(D,R) : 
    results = []

    # Identification des espèces (colonnes qui commencent par 'Y_')
    species_cols = [col for col in R.columns if col.startswith("Y_")]

    # Boucle sur chaque condition expérimentale
    for (phi, T) in D.groupby(["Phi_Init", "T_Init"]).groups.keys():
        # Sélection des sous-ensembles pour cette condition
        D_sub = D[(D["Phi_Init"] == phi) & (D["T_Init"] == T)].sort_values("common_grid")
        R_sub = R[(R["Phi_Init"] == phi) & (R["T_Init"] == T)].sort_values("common_grid")
        t = D_sub["common_grid"].values
        # Vérifier que les grilles temporelles correspondent
        if not np.allclose(D_sub["common_grid"].values, R_sub["common_grid"].values):
            raise ValueError(f"Grilles temporelles différentes pour Phi={phi}, T={T}")

        # Calcul RMSE espèce par espèce
        for sp in species_cols:
            diff = np.abs(R_sub[sp].values - D_sub[sp].values)
            err = np.trapezoid(diff,x=t)
            results.append({"Phi_Init": phi, "T_Init": T, "Species": sp, "IE": err})
    df = pd.DataFrame(results)
    return df.pivot(index=["Phi_Init", "T_Init"], columns="Species", values="IE").reset_index()



REF = pd.read_csv("Processing_Detailed.csv")
RED = pd.read_csv("Processing_Reduced.csv")
OPTIM = pd.read_csv("Processing_OptimB.csv")

list_species = [col for col in RED.columns if col.startswith("Y_") and "AR" not in col.upper()]

REF_log = REF.copy() 
RED_log = RED.copy() 
OPTIM_log = OPTIM.copy() 

REF_log[list_species] = REF_log[list_species].apply(lambda x: np.log(np.maximum(x, 1e-12)))
RED_log[list_species] = RED_log[list_species].apply(lambda x: np.log(np.maximum(x, 1e-12)))
OPTIM_log[list_species] = OPTIM_log[list_species].apply(lambda x: np.log(np.maximum(x, 1e-12)))



def plot_compare_errors(error_dfs_A, error_dfs_B, error_names, species_cols, log):
    # --- DataFrame A ---
    data_A = {}
    for df, name in zip(error_dfs_A, error_names):
        species_sum = df[species_cols].sum(axis=0)
        data_A[name] = species_sum
    error_df_A = pd.DataFrame(data_A, index=species_cols)
    total_errors_A = error_df_A.sum(axis=0)

    # --- DataFrame B ---
    data_B = {}
    for df, name in zip(error_dfs_B, error_names):
        species_sum = df[species_cols].sum(axis=0)
        data_B[name] = species_sum
    error_df_B = pd.DataFrame(data_B, index=species_cols)
    total_errors_B = error_df_B.sum(axis=0)

    # --- Plot : uniquement la somme ---
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = plt.cm.tab10.colors[:len(error_names)]
    pos = np.arange(len(error_names))
    bar_width = 0.35

    ax.bar(pos, total_errors_A, width=bar_width, color=colors, label="Reduced A")
    ax.bar(pos + bar_width, total_errors_B, width=bar_width, color=colors, alpha=0.7,
           hatch="//", edgecolor="black", label="Reduced B")

   
    ax.set_yscale("log")

    ax.set_xticks(pos + bar_width / 2)
    ax.set_xticklabels(error_names, rotation=45, ha="right")

    ax.set_ylabel("Sum of error")
    ax.set_title("Comparison of total error")
    ax.legend()

    plt.tight_layout()
    if log:
        plt.savefig("Error_Sum_Compare_A_B_Log.png", dpi=150)
    else:
        plt.savefig("Error_Sum_Compare_A_B.png", dpi=150)

# Exemple d'utilisation

df_RE = RE(REF,RED)
df_ABS = ABS(REF,RED)
df_RMSE = RMSE(REF,RED)
df_REAREA = REAREA(REF,RED)
df_IE = IE(REF,RED)

df_RE_2 = RE(REF,OPTIM)
df_ABS_2 = ABS(REF,OPTIM)
df_RMSE_2 = RMSE(REF,OPTIM)
df_REAREA_2 = REAREA(REF,OPTIM)
df_IE_2 = IE(REF,OPTIM)


error_dfs_A = [df_RE, df_ABS, df_RMSE, df_REAREA, df_IE]      # Reduced A
error_dfs_B = [df_RE_2, df_ABS_2, df_RMSE_2, df_REAREA_2, df_IE_2]  # Reduced B
error_names = ["RE", "ABS", "RMSE", "REAREA", "IE"]
species_cols = ['Y_NH3', 'Y_H2', 'Y_O2', 'Y_H2O', 'Y_NO', 'Y_NO2', 'Y_N2O',  'Y_NNH', 'Y_HNO', 'Y_N2']

plot_compare_errors(error_dfs_A, error_dfs_B, error_names, species_cols,log = False)


df_RE = RE(REF_log,RED_log)
df_ABS = ABS(REF_log,RED_log)
df_RMSE = RMSE(REF_log,RED_log)
df_REAREA = REAREA(REF_log,RED_log)
df_IE = IE(REF_log,RED_log)

df_RE_2 = RE(REF_log,OPTIM_log)
df_ABS_2 = ABS(REF_log,OPTIM_log)
df_RMSE_2 = RMSE(REF_log,OPTIM_log)
df_REAREA_2 = REAREA(REF_log,OPTIM_log)
df_IE_2 = IE(REF_log,OPTIM_log)

error_dfs_A = [df_RE, df_ABS, df_RMSE, df_REAREA, df_IE]      # Reduced A
error_dfs_B = [df_RE_2, df_ABS_2, df_RMSE_2, df_REAREA_2, df_IE_2]  # Reduced B
error_names = ["RE", "ABS", "RMSE", "REAREA", "IE"]
species_cols = ['Y_NH3', 'Y_H2', 'Y_O2', 'Y_H2O', 'Y_NO', 'Y_NO2', 'Y_N2O',  'Y_NNH', 'Y_HNO', 'Y_N2']

plot_compare_errors(error_dfs_A, error_dfs_B, error_names, species_cols,log = True)
