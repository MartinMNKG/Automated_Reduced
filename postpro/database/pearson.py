import os
import glob
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")  # Backend pour génération sans GUI
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.colors import TwoSlopeNorm
import seaborn as sns


# ======================
# 🔹 Chargement des données
# ======================
REF = pd.read_csv("Processing_Detailed.csv")
RED_A = pd.read_csv("Processing_Reduced.csv")
RED_B = pd.read_csv("Processing_OptimB.csv")


datasets = {"Reduced_A": RED_A,
            "Reduced_B": RED_B}

# ======================
# 🔹 Sélection des espèces
# ======================
input_fitness_sp = [
    'Y_NH3', 'Y_H2', 'Y_O2', 'Y_H2O',
    'Y_NO', 'Y_NO2', 'Y_N2O', 'Y_NNH', 'Y_HNO', "Y_N2"
]

# Toutes les colonnes "Y_" sauf celles contenant "AR"
input_fitness = [
    col for col in RED_A.columns
    if col.startswith("Y_") and "AR" not in col.upper()
]
# ======================
# 🔹 Calcul des corrélations
# ======================
results_all = {}
for name, df in datasets.items():
    results = {}
    for sp in input_fitness:
        r, _ = stats.pearsonr(REF[sp].values, df[sp].values)
        results[sp] = r
    results_all[name] = results

df_corr = pd.DataFrame(results_all)

# ======================
# 🔹 Réordonner les espèces (index) : d'abord input_fitness_sp, puis le reste
# ======================
prioritaires = [sp for sp in input_fitness_sp if sp in df_corr.index]
autres = [sp for sp in df_corr.index if sp not in input_fitness_sp]
ordered_species = prioritaires + autres

df_corr_sorted = df_corr.loc[ordered_species]
df_corr_sorted.to_csv("pearson.csv")
# ======================
# 🔹 Plot heatmap
# ======================
plt.figure(figsize=(10, 6))
ax = sns.heatmap(
    df_corr_sorted,
    annot=True,
    cmap="coolwarm",
    vmin=0, vmax=1,
    cbar_kws={"label": "r (Pearson)"}
)

ylabels = df_corr_sorted.index.tolist()
weights = ["bold" if lab in input_fitness_sp else "normal" for lab in ylabels]

# Appliquer les labels et les poids
ax.set_yticklabels(ylabels, rotation=0, fontweight=None)  # fontweight sera défini ligne suivante
for ticklabel, weight in zip(ax.get_yticklabels(), weights):
    ticklabel.set_fontweight(weight)
plt.ylabel("Species", fontsize=12)
plt.xlabel("Mechanism", fontsize=12)

# Ligne de séparation entre groupes (optionnelle)
if len(prioritaires) > 0 and len(autres) > 0:
    ax.hlines(len(prioritaires), *ax.get_xlim(), linewidth=1.5)


plt.tight_layout()
plt.savefig("Pearsonr.png", dpi=300)

